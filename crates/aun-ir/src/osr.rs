//! Operator Strength Reduction (OSR) on basic induction variable multiplications
//! and constant shifts inside natural loops.

use crate::cfg::Cfg;
use crate::licm::ensure_loop_preheader;
use crate::opt::{apply_val_remap, truncate_int};
use crate::{ArithMode, BlockId, IntType, IrBinOp, IrFunction, IrInst, IrType, ValueId};
use std::collections::{BTreeSet, HashMap, HashSet};

#[derive(Clone, Copy)]
struct BasicIv {
    phi_dst: ValueId,
    ty: IntType,
    step: i64,
}

#[derive(Clone, Copy)]
enum SrKind {
    Mul(i64),
    MulInv(ValueId),
    Shl(u8),
    /// Geometric strength reduction of `const_base << biv` (`biv` stepping by `+1` within
    /// `0..bit_width`) to `sr_iv = base << init; sr_next = sr_iv +% sr_iv` (#970).
    ShlConstBase {
        base: i64,
        upper_excl: i64,
    },
}

struct SrCandidate {
    bb_id: BlockId,
    inst_idx: usize,
    dst: ValueId,
    biv: BasicIv,
    offset: i64,
    target_ty: IntType,
    kind: SrKind,
}

/// Replaces loop induction-variable multiplications (`iv *% k`) and constant left shifts
/// (`iv <<% shift`) with incrementally updated shadow induction variables (`sr_iv +% (step * k)`).
pub fn osr(func: &mut IrFunction) -> bool {
    osr_with_config(func, true)
}

/// Same as `osr`, optionally disabling 8-bit (`u8`/`i8`) strength reduction for targets
/// with fast hardware `MUL AB` or tight 8-bit register pressure (e.g. MCS-51).
pub fn osr_with_config(func: &mut IrFunction, enable_u8: bool) -> bool {
    if func.blocks.is_empty() {
        return false;
    }

    let mut any_changed = false;
    let mut processed_headers: HashSet<BlockId> = HashSet::new();

    loop {
        let cfg = Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };

        // Collect single-latch natural loops.
        let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
        for lp in cfg.natural_loops() {
            let entry = by_header
                .entry(lp.header)
                .or_insert_with(|| (Vec::new(), BTreeSet::new()));
            entry.0.push(lp.latch);
            entry.1.extend(&lp.body);
        }
        let mut loops: Vec<(BlockId, BlockId, BTreeSet<BlockId>)> = by_header
            .into_iter()
            .filter_map(|(h, (latches, body))| {
                (h != entry_id && latches.len() == 1 && !processed_headers.contains(&h))
                    .then_some((h, latches[0], body))
            })
            .collect();
        loops.sort_by_key(|(h, _, body)| (body.len(), *h));

        let Some((header, latch, body)) = loops.into_iter().next() else {
            break;
        };
        processed_headers.insert(header);

        let bb_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();

        // Collect constant integers, definitions inside `body`, and loop BinOps.
        let mut const_ints: HashMap<ValueId, (IntType, i64)> = HashMap::new();
        let mut loop_binops: HashMap<ValueId, (IrBinOp, ArithMode, IntType, ValueId, ValueId)> =
            HashMap::new();
        let mut def_in_body: HashSet<ValueId> = HashSet::new();
        for bb in &func.blocks {
            let in_loop = body.contains(&bb.id);
            for inst in &bb.insts {
                if in_loop && let Some(d) = inst.dst() {
                    def_in_body.insert(d);
                }
                match inst {
                    IrInst::ConstInt {
                        dst,
                        ty: IrType::Int(it),
                        val,
                    } => {
                        const_ints.insert(*dst, (*it, truncate_int(*val, *it)));
                    }
                    IrInst::BinOp {
                        dst,
                        op,
                        mode,
                        ty: IrType::Int(it),
                        lhs,
                        rhs,
                        ..
                    } if in_loop => {
                        loop_binops.insert(*dst, (*op, *mode, *it, *lhs, *rhs));
                    }
                    _ => {}
                }
            }
        }

        // Identify Basic Induction Variables (BIVs) at `header`.
        let mut bivs: HashMap<ValueId, BasicIv> = HashMap::new();
        for inst in &func.blocks[bb_map[&header]].insts {
            let IrInst::Phi {
                dst: iv,
                ty: IrType::Int(it),
                incoming,
            } = inst
            else {
                if !matches!(inst, IrInst::Phi { .. }) {
                    break;
                }
                continue;
            };
            let Some(&(_, next_iv)) = incoming.iter().find(|&&(p, _)| p == latch) else {
                continue;
            };
            if incoming
                .iter()
                .any(|&(p, _)| p != latch && body.contains(&p))
            {
                continue;
            }
            let Some(&(op, mode, it2, lhs, rhs)) = loop_binops.get(&next_iv) else {
                continue;
            };
            if it2 != *it || !matches!(mode, ArithMode::Wrapping | ArithMode::Checked) {
                continue;
            }
            let step = match op {
                IrBinOp::Add => {
                    if lhs == *iv {
                        const_ints
                            .get(&rhs)
                            .and_then(|&(cit, c)| (cit == *it).then_some(c))
                    } else if rhs == *iv {
                        const_ints
                            .get(&lhs)
                            .and_then(|&(cit, c)| (cit == *it).then_some(c))
                    } else {
                        None
                    }
                }
                IrBinOp::Sub => {
                    if lhs == *iv {
                        const_ints
                            .get(&rhs)
                            .and_then(|&(cit, c)| (cit == *it).then_some(c.wrapping_neg()))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(step) = step
                && truncate_int(step, *it) != 0
            {
                bivs.insert(
                    *iv,
                    BasicIv {
                        phi_dst: *iv,
                        ty: *it,
                        step,
                    },
                );
            }
        }
        if bivs.is_empty() {
            continue;
        }

        // Build linear derived IVs inside `body`: `biv`, `biv + c`, `biv - c`, and
        // same-width signed/unsigned casts of linear IVs (e.g. `(n +% 1u32) as i32`).
        let mut linear_ivs: HashMap<ValueId, (BasicIv, i64, IntType)> = bivs
            .iter()
            .map(|(&v, &biv)| (v, (biv, 0, biv.ty)))
            .collect();
        for &bb_id in cfg.rpo() {
            if !body.contains(&bb_id) {
                continue;
            }
            for inst in &func.blocks[bb_map[&bb_id]].insts {
                match inst {
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping | ArithMode::Checked,
                        ty: IrType::Int(it),
                        lhs,
                        rhs,
                        ..
                    } => {
                        if let Some(&(biv, off, lit)) = linear_ivs.get(lhs)
                            && lit == *it
                            && let Some(&(cit, c)) = const_ints.get(rhs)
                            && cit == *it
                        {
                            linear_ivs
                                .insert(*dst, (biv, truncate_int(off.wrapping_add(c), *it), *it));
                        } else if let Some(&(biv, off, lit)) = linear_ivs.get(rhs)
                            && lit == *it
                            && let Some(&(cit, c)) = const_ints.get(lhs)
                            && cit == *it
                        {
                            linear_ivs
                                .insert(*dst, (biv, truncate_int(off.wrapping_add(c), *it), *it));
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Sub,
                        mode: ArithMode::Wrapping | ArithMode::Checked,
                        ty: IrType::Int(it),
                        lhs,
                        rhs,
                        ..
                    } => {
                        if let Some(&(biv, off, lit)) = linear_ivs.get(lhs)
                            && lit == *it
                            && let Some(&(cit, c)) = const_ints.get(rhs)
                            && cit == *it
                        {
                            linear_ivs
                                .insert(*dst, (biv, truncate_int(off.wrapping_sub(c), *it), *it));
                        }
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty: IrType::Int(ft),
                        to_ty: IrType::Int(tt),
                    } if ft.bit_width() == tt.bit_width() => {
                        if let Some(&(biv, off, lit)) = linear_ivs.get(val)
                            && lit == *ft
                        {
                            linear_ivs.insert(*dst, (biv, truncate_int(off, *tt), *tt));
                        }
                    }
                    _ => {}
                }
            }
        }

        // Scan `body` for strength-reducible `iv *% k`, `iv <<% shift`, or `inv *% (iv +% c)`.
        let mut candidates: Vec<SrCandidate> = Vec::new();
        for &bb_id in cfg.rpo() {
            if !body.contains(&bb_id) {
                continue;
            }
            let bb = &func.blocks[bb_map[&bb_id]];
            let executes_every_iter = cfg.dominates(bb_id, latch);
            for (inst_idx, inst) in bb.insts.iter().enumerate() {
                let IrInst::BinOp {
                    dst,
                    op,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(it),
                    lhs,
                    rhs,
                    ..
                } = inst
                else {
                    continue;
                };
                if !enable_u8 && matches!(it, IntType::U8 | IntType::I8) {
                    continue;
                }
                match op {
                    IrBinOp::Mul => {
                        if let Some(&biv) = bivs.get(lhs)
                            && biv.ty == *it
                            && let Some(&(cit, k)) = const_ints.get(rhs)
                            && cit == *it
                            && k != 0
                            && k != 1
                        {
                            candidates.push(SrCandidate {
                                bb_id,
                                inst_idx,
                                dst: *dst,
                                biv,
                                offset: 0,
                                target_ty: *it,
                                kind: SrKind::Mul(k),
                            });
                        } else if let Some(&biv) = bivs.get(rhs)
                            && biv.ty == *it
                            && let Some(&(cit, k)) = const_ints.get(lhs)
                            && cit == *it
                            && k != 0
                            && k != 1
                        {
                            candidates.push(SrCandidate {
                                bb_id,
                                inst_idx,
                                dst: *dst,
                                biv,
                                offset: 0,
                                target_ty: *it,
                                kind: SrKind::Mul(k),
                            });
                        } else if executes_every_iter {
                            if let Some(&(biv, offset, lit)) = linear_ivs.get(lhs)
                                && lit == *it
                                && !def_in_body.contains(rhs)
                                && !const_ints.contains_key(rhs)
                            {
                                candidates.push(SrCandidate {
                                    bb_id,
                                    inst_idx,
                                    dst: *dst,
                                    biv,
                                    offset,
                                    target_ty: *it,
                                    kind: SrKind::MulInv(*rhs),
                                });
                            } else if let Some(&(biv, offset, lit)) = linear_ivs.get(rhs)
                                && lit == *it
                                && !def_in_body.contains(lhs)
                                && !const_ints.contains_key(lhs)
                            {
                                candidates.push(SrCandidate {
                                    bb_id,
                                    inst_idx,
                                    dst: *dst,
                                    biv,
                                    offset,
                                    target_ty: *it,
                                    kind: SrKind::MulInv(*lhs),
                                });
                            }
                        }
                    }
                    IrBinOp::Shl => {
                        if let Some(&biv) = bivs.get(lhs)
                            && biv.ty == *it
                            && let Some(&(cit, shift)) = const_ints.get(rhs)
                            && cit == *it
                            && shift > 0
                            && shift < it.bit_width() as i64
                        {
                            candidates.push(SrCandidate {
                                bb_id,
                                inst_idx,
                                dst: *dst,
                                biv,
                                offset: 0,
                                target_ty: *it,
                                kind: SrKind::Shl(shift as u8),
                            });
                        } else if bb_id != header
                            && let Some(&biv) = bivs.get(rhs)
                            && biv.ty == *it
                            && biv.step == 1
                            && let Some(&(cit, base)) = const_ints.get(lhs)
                            && cit == *it
                            && base != 0
                            && let Some(upper_excl) =
                                header_biv_upper_excl(func, header, &body, biv.phi_dst, &const_ints)
                            && upper_excl > 0
                            && upper_excl <= it.bit_width() as i64
                        {
                            candidates.push(SrCandidate {
                                bb_id,
                                inst_idx,
                                dst: *dst,
                                biv,
                                offset: 0,
                                target_ty: *it,
                                kind: SrKind::ShlConstBase { base, upper_excl },
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        if candidates.is_empty() {
            continue;
        }

        let Some(pre_id) = ensure_loop_preheader(func, &cfg, header, &body) else {
            continue;
        };

        let bb_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();

        // Lookup each BIV's initial value from the collapsed `(pre_id, init_val)` edge.
        let mut biv_inits: HashMap<ValueId, ValueId> = HashMap::new();
        for inst in &func.blocks[bb_map[&header]].insts {
            let IrInst::Phi { dst, incoming, .. } = inst else {
                if !matches!(inst, IrInst::Phi { .. }) {
                    break;
                }
                continue;
            };
            if bivs.contains_key(dst)
                && let Some(&(_, init_val)) = incoming.iter().find(|&&(p, _)| p == pre_id)
            {
                biv_inits.insert(*dst, init_val);
            }
        }

        let mut remap: HashMap<ValueId, ValueId> = HashMap::new();
        let mut drop_set: HashSet<(BlockId, usize)> = HashSet::new();
        let mut pre_insts: Vec<IrInst> = Vec::new();
        let mut header_phis: Vec<IrInst> = Vec::new();
        let mut latch_insts: Vec<IrInst> = Vec::new();

        for cand in candidates {
            let Some(&init_val) = biv_inits.get(&cand.biv.phi_dst) else {
                continue;
            };
            let ty = IrType::Int(cand.target_ty);

            let (sr_init, sr_step_opt) = match cand.kind {
                SrKind::Mul(_) | SrKind::Shl(_) => {
                    let k = match cand.kind {
                        SrKind::Mul(k) => k,
                        SrKind::Shl(shift) => 1i64 << shift,
                        SrKind::MulInv(_) | SrKind::ShlConstBase { .. } => unreachable!(),
                    };
                    let sr_init = func.next_val;
                    func.next_val += 1;
                    if let Some(&(cit, init_c)) = const_ints.get(&init_val)
                        && cit == cand.biv.ty
                    {
                        let v = truncate_int((init_c as i128 * k as i128) as i64, cand.biv.ty);
                        pre_insts.push(IrInst::ConstInt {
                            dst: sr_init,
                            ty: ty.clone(),
                            val: v,
                        });
                    } else {
                        let k_val = func.next_val;
                        func.next_val += 1;
                        match cand.kind {
                            SrKind::Mul(factor) => {
                                pre_insts.push(IrInst::ConstInt {
                                    dst: k_val,
                                    ty: ty.clone(),
                                    val: factor,
                                });
                                pre_insts.push(IrInst::BinOp {
                                    dst: sr_init,
                                    op: IrBinOp::Mul,
                                    mode: ArithMode::Wrapping,
                                    ty: ty.clone(),
                                    lhs: init_val,
                                    rhs: k_val,
                                    site_id: 0,
                                });
                            }
                            SrKind::Shl(shift) => {
                                pre_insts.push(IrInst::ConstInt {
                                    dst: k_val,
                                    ty: ty.clone(),
                                    val: shift as i64,
                                });
                                pre_insts.push(IrInst::BinOp {
                                    dst: sr_init,
                                    op: IrBinOp::Shl,
                                    mode: ArithMode::Wrapping,
                                    ty: ty.clone(),
                                    lhs: init_val,
                                    rhs: k_val,
                                    site_id: 0,
                                });
                            }
                            SrKind::MulInv(_) | SrKind::ShlConstBase { .. } => unreachable!(),
                        }
                    }
                    let sr_step = func.next_val;
                    func.next_val += 1;
                    let step_val =
                        truncate_int((cand.biv.step as i128 * k as i128) as i64, cand.biv.ty);
                    latch_insts.push(IrInst::ConstInt {
                        dst: sr_step,
                        ty: ty.clone(),
                        val: step_val,
                    });
                    (sr_init, Some(sr_step))
                }
                SrKind::ShlConstBase { base, upper_excl } => {
                    let Some(&(cit, init_c)) = const_ints.get(&init_val) else {
                        continue;
                    };
                    if cit != cand.biv.ty
                        || init_c < 0
                        || init_c >= upper_excl
                        || init_c >= cand.target_ty.bit_width() as i64
                        // Let VRP fold `1 << x` (`x ∈ [0, 1]`) to `x +% 1` without a shadow IV.
                        || (base == 1 && init_c == 0 && upper_excl <= 2)
                    {
                        continue;
                    }
                    let sr_init = func.next_val;
                    func.next_val += 1;
                    let init_v = truncate_int(
                        ((base as u64).wrapping_shl(init_c as u32)) as i64,
                        cand.target_ty,
                    );
                    pre_insts.push(IrInst::ConstInt {
                        dst: sr_init,
                        ty: ty.clone(),
                        val: init_v,
                    });
                    (sr_init, None)
                }
                SrKind::MulInv(inv) => {
                    // Initial value: `((init_val +% offset) as target_ty) *% inv`.
                    let sr_init = if let Some(&(cit, init_c)) = const_ints.get(&init_val)
                        && cit == cand.biv.ty
                    {
                        let eff_c = truncate_int(init_c.wrapping_add(cand.offset), cand.target_ty);
                        if eff_c == 0 {
                            let z = func.next_val;
                            func.next_val += 1;
                            pre_insts.push(IrInst::ConstInt {
                                dst: z,
                                ty: ty.clone(),
                                val: 0,
                            });
                            z
                        } else if eff_c == 1 {
                            inv
                        } else {
                            let c_val = func.next_val;
                            let prod = c_val + 1;
                            func.next_val += 2;
                            pre_insts.push(IrInst::ConstInt {
                                dst: c_val,
                                ty: ty.clone(),
                                val: eff_c,
                            });
                            pre_insts.push(IrInst::BinOp {
                                dst: prod,
                                op: IrBinOp::Mul,
                                mode: ArithMode::Wrapping,
                                ty: ty.clone(),
                                lhs: inv,
                                rhs: c_val,
                                site_id: 0,
                            });
                            prod
                        }
                    } else {
                        let mut base_init = init_val;
                        if cand.biv.ty != cand.target_ty {
                            let c = func.next_val;
                            func.next_val += 1;
                            pre_insts.push(IrInst::Cast {
                                dst: c,
                                val: base_init,
                                from_ty: IrType::Int(cand.biv.ty),
                                to_ty: ty.clone(),
                            });
                            base_init = c;
                        }
                        if cand.offset != 0 {
                            let off_v = func.next_val;
                            let sum = off_v + 1;
                            func.next_val += 2;
                            pre_insts.push(IrInst::ConstInt {
                                dst: off_v,
                                ty: ty.clone(),
                                val: cand.offset,
                            });
                            pre_insts.push(IrInst::BinOp {
                                dst: sum,
                                op: IrBinOp::Add,
                                mode: ArithMode::Wrapping,
                                ty: ty.clone(),
                                lhs: base_init,
                                rhs: off_v,
                                site_id: 0,
                            });
                            base_init = sum;
                        }
                        let prod = func.next_val;
                        func.next_val += 1;
                        pre_insts.push(IrInst::BinOp {
                            dst: prod,
                            op: IrBinOp::Mul,
                            mode: ArithMode::Wrapping,
                            ty: ty.clone(),
                            lhs: inv,
                            rhs: base_init,
                            site_id: 0,
                        });
                        prod
                    };

                    // Step: `(step as target_ty) *% inv` (hoisted in preheader).
                    let step_t = truncate_int(cand.biv.step, cand.target_ty);
                    let sr_step = if step_t == 1 {
                        inv
                    } else {
                        let s_val = func.next_val;
                        let prod = s_val + 1;
                        func.next_val += 2;
                        pre_insts.push(IrInst::ConstInt {
                            dst: s_val,
                            ty: ty.clone(),
                            val: step_t,
                        });
                        pre_insts.push(IrInst::BinOp {
                            dst: prod,
                            op: IrBinOp::Mul,
                            mode: ArithMode::Wrapping,
                            ty: ty.clone(),
                            lhs: inv,
                            rhs: s_val,
                            site_id: 0,
                        });
                        prod
                    };
                    (sr_init, Some(sr_step))
                }
            };

            let sr_iv = func.next_val;
            func.next_val += 1;
            let sr_next = func.next_val;
            func.next_val += 1;

            header_phis.push(IrInst::Phi {
                dst: sr_iv,
                ty: ty.clone(),
                incoming: vec![(pre_id, sr_init), (latch, sr_next)],
            });

            latch_insts.push(IrInst::BinOp {
                dst: sr_next,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty,
                lhs: sr_iv,
                rhs: sr_step_opt.unwrap_or(sr_iv),
                site_id: 0,
            });

            remap.insert(cand.dst, sr_iv);
            drop_set.insert((cand.bb_id, cand.inst_idx));
        }

        if remap.is_empty() {
            continue;
        }

        func.blocks[bb_map[&pre_id]].insts.extend(pre_insts);
        func.blocks[bb_map[&header]].insts.splice(0..0, header_phis);
        func.blocks[bb_map[&latch]].insts.extend(latch_insts);

        for bb in &mut func.blocks {
            let bb_id = bb.id;
            let mut idx = 0usize;
            bb.insts.retain(|_| {
                let keep = !drop_set.contains(&(bb_id, idx));
                idx += 1;
                keep
            });
        }
        apply_val_remap(func, &remap);
        any_changed = true;
    }

    any_changed
}

/// If the loop `header`'s exit branch proves an exclusive constant upper bound on `phi_dst`
/// (`phi_dst < bound`, `phi_dst <= bound - 1`, or `phi_dst != bound`), returns `Some(bound)`.
fn header_biv_upper_excl(
    func: &IrFunction,
    header: BlockId,
    body: &BTreeSet<BlockId>,
    phi_dst: ValueId,
    const_ints: &HashMap<ValueId, (IntType, i64)>,
) -> Option<i64> {
    let hdr_bb = func.blocks.iter().find(|b| b.id == header)?;
    let crate::Terminator::Branch {
        cond,
        then_bb,
        else_bb,
    } = hdr_bb.term
    else {
        return None;
    };
    let enter_on_true = if body.contains(&then_bb) && !body.contains(&else_bb) {
        true
    } else if body.contains(&else_bb) && !body.contains(&then_bb) {
        false
    } else {
        return None;
    };
    for inst in &hdr_bb.insts {
        let IrInst::BinOp {
            dst, op, lhs, rhs, ..
        } = inst
        else {
            continue;
        };
        if *dst != cond {
            continue;
        }
        let (eff_op, bound) = if *lhs == phi_dst {
            (*op, const_ints.get(rhs)?.1)
        } else if *rhs == phi_dst {
            let flipped = match op {
                IrBinOp::Lt => IrBinOp::Gt,
                IrBinOp::Le => IrBinOp::Ge,
                IrBinOp::Gt => IrBinOp::Lt,
                IrBinOp::Ge => IrBinOp::Le,
                IrBinOp::Eq => IrBinOp::Eq,
                IrBinOp::Ne => IrBinOp::Ne,
                _ => return None,
            };
            (flipped, const_ints.get(lhs)?.1)
        } else {
            return None;
        };
        let cond_op = if enter_on_true {
            eff_op
        } else {
            match eff_op {
                IrBinOp::Lt => IrBinOp::Ge,
                IrBinOp::Le => IrBinOp::Gt,
                IrBinOp::Gt => IrBinOp::Le,
                IrBinOp::Ge => IrBinOp::Lt,
                IrBinOp::Eq => IrBinOp::Ne,
                IrBinOp::Ne => IrBinOp::Eq,
                _ => return None,
            }
        };
        return match cond_op {
            IrBinOp::Lt | IrBinOp::Ne => Some(bound),
            IrBinOp::Le => bound.checked_add(1),
            _ => None,
        };
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::verify_program;
    use crate::{BasicBlock, IrProgram, Terminator};

    fn verify_prog(func: IrFunction) -> IrProgram {
        IrProgram {
            functions: vec![func],
            ..Default::default()
        }
    }

    fn loop_fn(op: IrBinOp, factor: i64) -> IrProgram {
        let u8t = IrType::Int(IntType::U8);
        // bb0: init=0, limit=5, step=1, factor -> Goto(bb1)
        // bb1: iv = Phi((bb0, 0), (bb2, next_iv)), cond = iv < limit -> Branch(cond, bb2, bb3)
        // bb2: prod = iv (op) factor; next_iv = iv + step -> Goto(bb1)
        // bb3: Return(iv)
        let func = IrFunction {
            id: 0,
            name: "test".into(),
            is_pub: false,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 0,
            locals: vec![],
            ret_ty: IrType::Int(IntType::U8),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: std::collections::HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: u8t.clone(),
                            val: 0,
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: u8t.clone(),
                            val: 5,
                        },
                        IrInst::ConstInt {
                            dst: 2,
                            ty: u8t.clone(),
                            val: 1,
                        },
                        IrInst::ConstInt {
                            dst: 3,
                            ty: u8t.clone(),
                            val: factor,
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::Phi {
                            dst: 4,
                            ty: u8t.clone(),
                            incoming: vec![(0, 0), (2, 7)],
                        },
                        IrInst::BinOp {
                            dst: 5,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Checked,
                            ty: u8t.clone(),
                            lhs: 4,
                            rhs: 1,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 5,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::BinOp {
                            dst: 6,
                            op,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 4,
                            rhs: 3,
                            site_id: 0,
                        },
                        IrInst::BinOp {
                            dst: 7,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t,
                            lhs: 4,
                            rhs: 2,
                            site_id: 0,
                        },
                        IrInst::PortOut { port: 0, val: 6 },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Return(Some(4)),
                },
            ],
            next_val: 8,
            ..Default::default()
        };
        verify_prog(func)
    }

    #[test]
    fn osr_reduces_loop_mul_to_incremental_add() {
        let mut prog = loop_fn(IrBinOp::Mul, 3);
        assert!(osr(&mut prog.functions[0]));
        verify_program(&prog).expect("OSR Mul output must verify");

        // No Mul remains in latch bb2; sr_iv Phi is added in bb1 and step=3 add is in bb2.
        assert!(!prog.functions[0].blocks[2].insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                op: IrBinOp::Mul,
                ..
            }
        )));
        assert_eq!(
            prog.functions[0].blocks[1]
                .insts
                .iter()
                .filter(|i| matches!(i, IrInst::Phi { .. }))
                .count(),
            2
        );
    }

    #[test]
    fn osr_reduces_loop_shl_to_incremental_add() {
        let mut prog = loop_fn(IrBinOp::Shl, 2);
        assert!(osr(&mut prog.functions[0]));
        verify_program(&prog).expect("OSR Shl output must verify");

        assert!(!prog.functions[0].blocks[2].insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                op: IrBinOp::Shl,
                ..
            }
        )));
        // Step constant for (1 << 2) * 1 == 4 added in bb2.
        assert!(
            prog.functions[0].blocks[2]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::ConstInt { val: 4, .. }))
        );
    }

    #[test]
    fn osr_reduces_invariant_mul_of_offset_cast_iv() {
        let u32t = IrType::Int(IntType::U32);
        let i32t = IrType::Int(IntType::I32);
        let func = IrFunction {
            id: 0,
            name: "ramp".into(),
            is_pub: false,
            inline_hint: Default::default(),
            is_hot: true,
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            param_count: 2,
            locals: vec![
                crate::LocalSlot::new(0, "len".into(), u32t.clone(), false),
                crate::LocalSlot::new(1, "delta".into(), i32t.clone(), false),
            ],
            ret_ty: i32t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: u32t.clone(),
                            val: 0,
                        },
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 0,
                            ty: u32t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 2,
                            slot: 1,
                            ty: i32t.clone(),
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
                            incoming: vec![(0, 0), (2, 6)],
                        },
                        IrInst::BinOp {
                            dst: 5,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Checked,
                            ty: u32t.clone(),
                            lhs: 4,
                            rhs: 1,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 5,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 4,
                            rhs: 3,
                            site_id: 0,
                        },
                        IrInst::Cast {
                            dst: 7,
                            val: 6,
                            from_ty: u32t,
                            to_ty: i32t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 8,
                            op: IrBinOp::Mul,
                            mode: ArithMode::Wrapping,
                            ty: i32t.clone(),
                            lhs: 2,
                            rhs: 7,
                            site_id: 0,
                        },
                        IrInst::PortOut { port: 0, val: 8 },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Return(Some(2)),
                },
            ],
            next_val: 9,
            ..Default::default()
        };
        let mut prog = verify_prog(func);
        assert!(osr(&mut prog.functions[0]));
        verify_program(&prog).expect("invariant OSR output must verify");
        // Zero multiplies remain anywhere (init is `delta`, step is `delta`).
        assert!(!prog.functions[0].blocks.iter().any(|bb| {
            bb.insts.iter().any(|i| {
                matches!(
                    i,
                    IrInst::BinOp {
                        op: IrBinOp::Mul,
                        ..
                    }
                )
            })
        }));
    }

    #[test]
    fn issue970_geometric_osr_reduces_bounded_const_shl_and_skips_unsafe_or_trivial_bounds() {
        let u8t = IrType::Int(IntType::U8);
        let make_shl_loop = |bound: i64| IrFunction {
            id: 0,
            name: "geo".into(),
            ret_ty: IrType::Unit,
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: u8t.clone(),
                            val: 0,
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: u8t.clone(),
                            val: bound,
                        },
                        IrInst::ConstInt {
                            dst: 2,
                            ty: u8t.clone(),
                            val: 1,
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::Phi {
                            dst: 3,
                            ty: u8t.clone(),
                            incoming: vec![(0, 0), (2, 6)],
                        },
                        IrInst::BinOp {
                            dst: 4,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 3,
                            rhs: 1,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 4,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::BinOp {
                            dst: 5,
                            op: IrBinOp::Shl,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 2,
                            rhs: 3,
                            site_id: 0,
                        },
                        IrInst::PortOut { port: 0, val: 5 },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 3,
                            rhs: 2,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
            ],
            next_val: 7,
            ..Default::default()
        };

        // Bound 7 <= 8: `1u8 << i` strength-reduces to `sr_iv +% sr_iv` with zero `Shl`.
        let mut p7 = verify_prog(make_shl_loop(7));
        assert!(osr(&mut p7.functions[0]));
        verify_program(&p7).expect("geometric OSR output must verify");
        assert!(!p7.functions[0].blocks.iter().any(|bb| {
            bb.insts.iter().any(|i| {
                matches!(
                    i,
                    IrInst::BinOp {
                        op: IrBinOp::Shl,
                        ..
                    }
                )
            })
        }));

        // Bound 2 (0..2): deferred to VRP `x +% 1` without introducing a shadow IV.
        let mut p2 = verify_prog(make_shl_loop(2));
        assert!(!osr(&mut p2.functions[0]));

        // Bound 9 > 8: exceeds u8 bit width, so must not strength-reduce.
        let mut p9 = verify_prog(make_shl_loop(9));
        assert!(!osr(&mut p9.functions[0]));
    }
}
