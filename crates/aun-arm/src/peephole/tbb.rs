//! Unified typed LIR Thumb-2 `tbb [pc, rIdx]` jump-table lowering (#653, #939).
//!
//! Replaces the two previously duplicated string-based `tbb` lowerers (`lower_match_to_tbb_cfg`
//! in `peephole_cfg_ext.rs` and `lower_unguarded_dense_match_to_tbb_cfg` in `peephole_loop.rs`)
//! with a single typed implementation emitting first-class [`ArmInst::Tbb`] nodes.

use std::collections::{HashMap, HashSet};

use crate::lir::{ArmCond, ArmInst, ArmReg, CmpOp, DpRhs, MovSrc};
use crate::lir_cfg::{
    ArmFnCfg, as_cmp_imm, as_mov_rr, branch_target, is_non_code, is_pure_reg_prefix_inst,
    is_uncond_term,
};

struct TbbBlock {
    label: Option<String>,
    label_idx: Option<usize>,
    inst_indices: Vec<usize>,
    has_directive: bool,
}

struct TbbView {
    fn_prefix: String,
    blocks: Vec<TbbBlock>,
    label_to_bb: HashMap<String, usize>,
    branch_refs: HashMap<String, usize>,
    has_ft: Vec<bool>,
}

impl TbbView {
    fn build(insts: &[ArmInst], cfg: &ArmFnCfg) -> Self {
        let mut blocks: Vec<TbbBlock> = Vec::new();
        let mut cur = TbbBlock {
            label: None,
            label_idx: None,
            inst_indices: Vec::new(),
            has_directive: false,
        };
        let mut fn_prefix = String::from("__tbb");

        for (idx, inst) in insts.iter().enumerate() {
            if is_non_code(inst) {
                continue;
            }
            match inst {
                ArmInst::Label(lbl) => {
                    if blocks.is_empty() && cur.label.is_none() && cur.inst_indices.is_empty() {
                        fn_prefix = lbl.clone();
                    }
                    if cur.label.is_some() || !cur.inst_indices.is_empty() || cur.has_directive {
                        blocks.push(cur);
                    }
                    cur = TbbBlock {
                        label: Some(lbl.clone()),
                        label_idx: Some(idx),
                        inst_indices: Vec::new(),
                        has_directive: false,
                    };
                }
                ArmInst::Directive(_) => {
                    cur.has_directive = true;
                }
                _ => {
                    cur.inst_indices.push(idx);
                }
            }
        }
        if cur.label.is_some() || !cur.inst_indices.is_empty() || cur.has_directive {
            blocks.push(cur);
        }

        let mut label_to_bb = HashMap::new();
        for (bi, b) in blocks.iter().enumerate() {
            if let Some(ref lbl) = b.label {
                label_to_bb.insert(lbl.clone(), bi);
            }
        }

        let mut branch_refs: HashMap<String, usize> = HashMap::new();
        for inst in insts {
            if let Some((_, tgt)) = branch_target(inst) {
                if label_to_bb.contains_key(tgt) {
                    *branch_refs.entry(tgt.to_string()).or_default() += 1;
                }
            } else if let ArmInst::Tbb { targets, .. } = inst {
                for t in targets {
                    if label_to_bb.contains_key(t) {
                        *branch_refs.entry(t.clone()).or_default() += 1;
                    }
                }
            } else if let ArmInst::Raw(s) = inst {
                for tok in s.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
                    if label_to_bb.contains_key(tok) {
                        *branch_refs.entry(tok.to_string()).or_default() += 1;
                    }
                }
            }
        }

        let has_ft = (0..blocks.len())
            .map(|bi| {
                bi > 0
                    && blocks[bi - 1]
                        .inst_indices
                        .last()
                        .is_none_or(|&idx| !is_uncond_term(&insts[idx], cfg.it_mask[idx]))
            })
            .collect();

        Self {
            fn_prefix,
            blocks,
            label_to_bb,
            branch_refs,
            has_ft,
        }
    }

    fn ref_count(&self, lbl: &str) -> usize {
        self.branch_refs.get(lbl).copied().unwrap_or(0)
    }
}

struct TrailingSelectSplit {
    last_val: u32,
    join_lbl: String,
    delete_indices: Vec<usize>,
    replace_inst: Option<(usize, ArmInst)>,
}

struct TbbArmChain {
    arms: Vec<(u32, usize, usize)>,
    used_vals: HashSet<u32>,
    default_bb: usize,
}

struct TrailingSelectCtx<'a> {
    insts: &'a [ArmInst],
    cfg: &'a ArmFnCfg,
    view: &'a TbbView,
}

/// Checks whether `default_bb` ends with a `cmp rF, #last` conditional IT select whose false path
/// leaves `rDst` unchanged and branches to `join_lbl`, with a side-effect-free prefix whose
/// written registers are dead at `join_lbl` (#653).
fn try_match_trailing_select(
    ctx: &TrailingSelectCtx<'_>,
    entry_bb: usize,
    default_bb: usize,
    rf: ArmReg,
    max_val: u32,
    used_vals: &HashSet<u32>,
) -> Option<TrailingSelectSplit> {
    let TrailingSelectCtx { insts, cfg, view } = *ctx;
    let di = &view.blocks[default_bb].inst_indices;
    if di.len() < 4 {
        return None;
    }
    let ArmInst::B {
        target: join_lbl,
        cond: None,
    } = &insts[*di.last()?]
    else {
        return None;
    };
    let &join_bb = view.label_to_bb.get(join_lbl)?;
    if join_bb <= entry_bb {
        return None;
    }
    let join_first = *view.blocks[join_bb].inst_indices.first()?;
    let join_live_in = cfg.live_before[join_first];
    let n = di.len();

    let cond_mov = |idx: usize, want: ArmCond| -> Option<(ArmReg, MovSrc)> {
        match insts[idx] {
            ArmInst::Mov {
                dst,
                src,
                set_flags: false,
                cond: Some(c),
            } if c == want && dst.is_gp() => Some((dst, src)),
            _ => None,
        }
    };
    let is_it = |idx: usize, want_mask: &str, want_cond: ArmCond| -> bool {
        matches!(
            &insts[idx],
            ArmInst::It { mask, cond } if mask == want_mask && *cond == want_cond
        )
    };

    // Match 4 Thumb-2 IT select shapes immediately preceding `b join_lbl`:
    // (A) `cmp rF, #k; it ne; movne rTmp, rDst; mov rDst, rTmp; b join`
    // (B) `cmp rF, #k; it eq; moveq rDst, src; b join`
    // (C) `cmp rF, #k; ite eq; moveq rTmp, src; movne rTmp, rDst; mov rDst, rTmp; b join`
    // (D) `cmp rF, #k; ite eq; moveq rDst, src; movne rDst, rDst; b join`
    let (cmp_pos, last_val, r_dst, delete_indices, replace_inst) = if n >= 5
        && let Some((cr, k)) = as_cmp_imm(&insts[di[n - 5]])
        && cr == rf
        && is_it(di[n - 4], "", ArmCond::Ne)
        && let Some((rt, MovSrc::Reg(rd))) = cond_mov(di[n - 3], ArmCond::Ne)
        && let Some((md, ms)) = as_mov_rr(&insts[di[n - 2]])
        && md == rd
        && ms == rt
        && rt != rd
    {
        (n - 5, k, rd, vec![di[n - 5], di[n - 4], di[n - 3]], None)
    } else if n >= 4
        && let Some((cr, k)) = as_cmp_imm(&insts[di[n - 4]])
        && cr == rf
        && is_it(di[n - 3], "", ArmCond::Eq)
        && let Some((rd, rtrue)) = cond_mov(di[n - 2], ArmCond::Eq)
    {
        let rep = if rtrue == MovSrc::Reg(rd) {
            None
        } else {
            Some((
                di[n - 2],
                ArmInst::Mov {
                    dst: rd,
                    src: rtrue,
                    set_flags: false,
                    cond: None,
                },
            ))
        };
        let mut del = vec![di[n - 4], di[n - 3]];
        if rep.is_none() {
            del.push(di[n - 2]);
        }
        (n - 4, k, rd, del, rep)
    } else if n >= 6
        && let Some((cr, k)) = as_cmp_imm(&insts[di[n - 6]])
        && cr == rf
        && is_it(di[n - 5], "e", ArmCond::Eq)
        && let Some((rt, rtrue)) = cond_mov(di[n - 4], ArmCond::Eq)
        && let Some((rt2, MovSrc::Reg(rd))) = cond_mov(di[n - 3], ArmCond::Ne)
        && rt == rt2
        && let Some((md, ms)) = as_mov_rr(&insts[di[n - 2]])
        && md == rd
        && ms == rt
    {
        let rep = if rtrue == MovSrc::Reg(rd) {
            None
        } else {
            Some((
                di[n - 2],
                ArmInst::Mov {
                    dst: rd,
                    src: rtrue,
                    set_flags: false,
                    cond: None,
                },
            ))
        };
        let mut del = vec![di[n - 6], di[n - 5], di[n - 4], di[n - 3]];
        if rep.is_none() {
            del.push(di[n - 2]);
        }
        (n - 6, k, rd, del, rep)
    } else if n >= 5
        && let Some((cr, k)) = as_cmp_imm(&insts[di[n - 5]])
        && cr == rf
        && is_it(di[n - 4], "e", ArmCond::Eq)
        && let Some((rd, rtrue)) = cond_mov(di[n - 3], ArmCond::Eq)
        && let Some((rd2, MovSrc::Reg(rd_src))) = cond_mov(di[n - 2], ArmCond::Ne)
        && rd == rd2
        && rd_src == rd
    {
        let rep = if rtrue == MovSrc::Reg(rd) {
            None
        } else {
            Some((
                di[n - 3],
                ArmInst::Mov {
                    dst: rd,
                    src: rtrue,
                    set_flags: false,
                    cond: None,
                },
            ))
        };
        let mut del = vec![di[n - 5], di[n - 4], di[n - 2]];
        if rep.is_none() {
            del.push(di[n - 3]);
        }
        (n - 5, k, rd, del, rep)
    } else {
        return None;
    };

    if last_val > max_val || used_vals.contains(&last_val) {
        return None;
    }
    let protected = rf.mask() | r_dst.mask();
    let mut prefix_defs = 0u16;
    for &idx in &di[..cmp_pos] {
        if !is_pure_reg_prefix_inst(&insts[idx]) {
            return None;
        }
        // Check actual register destinations (including inside IT blocks).
        let (_, defs) = insts[idx].use_def_masks(false);
        if (defs & protected) != 0 {
            return None;
        }
        prefix_defs |= defs;
    }
    if cfg.it_mask[di[cmp_pos]] || (prefix_defs & join_live_in) != 0 {
        return None;
    }
    Some(TrailingSelectSplit {
        last_val,
        join_lbl: join_lbl.clone(),
        delete_indices,
        replace_inst,
    })
}

/// Shared walker for sequential `cmp rF, #val; bne next_lbl` dispatch chains starting at `start_bb`.
fn walk_cmp_bne_chain(
    insts: &[ArmInst],
    view: &TbbView,
    rf: ArmReg,
    max_val: u32,
    start_bb: usize,
    mut arms: Vec<(u32, usize, usize)>,
    mut used_vals: HashSet<u32>,
) -> Option<TbbArmChain> {
    let mut cur_bb = start_bb;
    while cur_bb + 1 < view.blocks.len() {
        let ci = &view.blocks[cur_bb].inst_indices;
        if ci.len() != 2 || view.blocks[cur_bb].has_directive {
            break;
        }
        let Some((cr, val)) = as_cmp_imm(&insts[ci[0]]) else {
            break;
        };
        if cr != rf || val > max_val || used_vals.contains(&val) {
            break;
        }
        let ArmInst::B {
            target: next_lbl,
            cond: Some(ArmCond::Ne),
        } = &insts[ci[1]]
        else {
            break;
        };
        let Some(&next_bb) = view.label_to_bb.get(next_lbl) else {
            break;
        };
        let arm_bb = cur_bb + 1;
        if next_bb <= arm_bb {
            return None;
        }
        let arm_lbl = view.blocks[arm_bb].label.as_ref()?;
        if view.ref_count(arm_lbl) != 0 || view.ref_count(next_lbl) != 1 || view.has_ft[next_bb] {
            return None;
        }
        used_vals.insert(val);
        arms.push((val, cur_bb, arm_bb));
        cur_bb = next_bb;
    }
    Some(TbbArmChain {
        arms,
        used_vals,
        default_bb: cur_bb,
    })
}

/// Deduplicates identical self-contained arm bodies and verifies fallthrough safety.
fn deduplicate_arms(
    insts: &[ArmInst],
    cfg: &ArmFnCfg,
    view: &TbbView,
    arms: &[(u32, usize, usize)],
) -> Option<(HashMap<u32, String>, HashSet<usize>)> {
    let mut deleted_bbs: HashSet<usize> = arms[1..].iter().map(|&(_, d, _)| d).collect();
    for &(_, _, arm_bb) in arms {
        let ends_uncond = view.blocks[arm_bb]
            .inst_indices
            .last()
            .is_some_and(|&idx| is_uncond_term(&insts[idx], cfg.it_mask[idx]));
        if !ends_uncond && deleted_bbs.contains(&(arm_bb + 1)) {
            return None;
        }
    }

    let mut body_to_lbl: HashMap<Vec<ArmInst>, String> = HashMap::new();
    let mut val_to_lbl: HashMap<u32, String> = HashMap::new();
    for &(val, _, arm_bb) in arms {
        let arm_lbl = view.blocks[arm_bb].label.as_ref()?.clone();
        let ends_uncond = view.blocks[arm_bb]
            .inst_indices
            .last()
            .is_some_and(|&idx| is_uncond_term(&insts[idx], cfg.it_mask[idx]));
        if ends_uncond && !view.blocks[arm_bb].has_directive {
            let sig: Vec<ArmInst> = view.blocks[arm_bb]
                .inst_indices
                .iter()
                .map(|&idx| insts[idx].clone())
                .collect();
            if let Some(existing_lbl) = body_to_lbl.get(&sig) {
                val_to_lbl.insert(val, existing_lbl.clone());
                deleted_bbs.insert(arm_bb);
                continue;
            }
            body_to_lbl.insert(sig, arm_lbl.clone());
        }
        val_to_lbl.insert(val, arm_lbl);
    }
    Some((val_to_lbl, deleted_bbs))
}

/// Verifies every table target is strictly forward of `entry_bb` and fits safely within the
/// 8-bit halfword `tbb` displacement limit (`<= 500` bytes conservatively).
fn targets_fit_tbb_range(
    view: &TbbView,
    entry_bb: usize,
    table_targets: &[String],
    deleted_bbs: &HashSet<usize>,
    forbid_directives: bool,
    extra_header_bytes: usize,
) -> bool {
    let mut max_target_bb = entry_bb;
    for lbl in table_targets {
        let Some(&tb) = view.label_to_bb.get(lbl) else {
            return false;
        };
        if tb <= entry_bb || deleted_bbs.contains(&tb) {
            return false;
        }
        max_target_bb = max_target_bb.max(tb);
    }
    let table_bytes = table_targets.len().div_ceil(2) * 2;
    let mut est_bytes = table_bytes + extra_header_bytes;
    for (bi, blk) in view
        .blocks
        .iter()
        .enumerate()
        .take(max_target_bb)
        .skip(entry_bb + 1)
    {
        if deleted_bbs.contains(&bi) {
            continue;
        }
        if forbid_directives && blk.has_directive {
            return false;
        }
        est_bytes += blk.inst_indices.len() * 4;
    }
    est_bytes <= 500
}

/// Lowers guarded bounded match chains (`#653`) into `ArmInst::Tbb` with arm deduplication and
/// optional trailing IT select splitting.
fn lower_guarded_match_to_tbb(insts: &mut Vec<ArmInst>) {
    if insts.len() < 12 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let view = TbbView::build(insts, &cfg);
    if view.blocks.len() < 6 {
        return;
    }

    for gb in 0..view.blocks.len() {
        let g_insts = &view.blocks[gb].inst_indices;
        if g_insts.len() < 2 {
            continue;
        }
        let Some((rf, bound)) = as_cmp_imm(&insts[g_insts[g_insts.len() - 2]]) else {
            continue;
        };
        if bound > 32 {
            continue;
        }
        let ArmInst::B {
            target: b_tgt,
            cond: Some(b_cond),
        } = &insts[g_insts[g_insts.len() - 1]]
        else {
            continue;
        };
        let (max_val, entry_bb) = match b_cond {
            ArmCond::Ls => {
                let Some(&eb) = view.label_to_bb.get(b_tgt) else {
                    continue;
                };
                if eb <= gb || view.ref_count(b_tgt) != 1 || view.has_ft[eb] {
                    continue;
                }
                (bound, eb)
            }
            ArmCond::Lo if bound >= 1 => {
                let Some(&eb) = view.label_to_bb.get(b_tgt) else {
                    continue;
                };
                if eb <= gb || view.ref_count(b_tgt) != 1 || view.has_ft[eb] {
                    continue;
                }
                (bound - 1, eb)
            }
            ArmCond::Hi => {
                let eb = gb + 1;
                if eb >= view.blocks.len()
                    || view.blocks[eb]
                        .label
                        .as_ref()
                        .is_some_and(|l| view.ref_count(l) != 0)
                {
                    continue;
                }
                (bound, eb)
            }
            ArmCond::Hs if bound >= 1 => {
                let eb = gb + 1;
                if eb >= view.blocks.len()
                    || view.blocks[eb]
                        .label
                        .as_ref()
                        .is_some_and(|l| view.ref_count(l) != 0)
                {
                    continue;
                }
                (bound - 1, eb)
            }
            _ => continue,
        };
        if !(3..=32).contains(&max_val) {
            continue;
        }

        let Some(TbbArmChain {
            arms,
            used_vals,
            default_bb,
        }) = walk_cmp_bne_chain(
            insts,
            &view,
            rf,
            max_val,
            entry_bb,
            Vec::new(),
            HashSet::new(),
        )
        else {
            continue;
        };
        if arms.len() < 3 || default_bb <= entry_bb || view.blocks[default_bb].label.is_none() {
            continue;
        }
        let Some((val_to_lbl, deleted_bbs)) = deduplicate_arms(insts, &cfg, &view, &arms) else {
            continue;
        };

        let ts_ctx = TrailingSelectCtx {
            insts,
            cfg: &cfg,
            view: &view,
        };
        let split =
            try_match_trailing_select(&ts_ctx, entry_bb, default_bb, rf, max_val, &used_vals);
        let default_lbl = view.blocks[default_bb].label.as_ref().unwrap().clone();
        let table_targets: Vec<String> = (0..=max_val)
            .map(|v| {
                if let Some(lbl) = val_to_lbl.get(&v) {
                    lbl.clone()
                } else if let Some(ref sp) = split {
                    if v == sp.last_val {
                        default_lbl.clone()
                    } else {
                        sp.join_lbl.clone()
                    }
                } else {
                    default_lbl.clone()
                }
            })
            .collect();

        if !targets_fit_tbb_range(&view, entry_bb, &table_targets, &deleted_bbs, true, 0) {
            continue;
        }

        let mut delete = vec![false; insts.len()];
        let tbl_lbl = format!("{}__tbb_{entry_bb}", view.fn_prefix);
        insts[view.blocks[entry_bb].inst_indices[0]] = ArmInst::Tbb {
            idx: rf,
            table_label: tbl_lbl,
            targets: table_targets,
        };
        delete[view.blocks[entry_bb].inst_indices[1]] = true;

        for bi in deleted_bbs {
            if let Some(li) = view.blocks[bi].label_idx {
                delete[li] = true;
            }
            for &idx in &view.blocks[bi].inst_indices {
                delete[idx] = true;
            }
        }
        if let Some(sp) = split {
            for idx in sp.delete_indices {
                delete[idx] = true;
            }
            if let Some((idx, rep)) = sp.replace_inst {
                insts[idx] = rep;
            }
        }
        super::cfg_cleanup::retain_not_deleted(insts, &delete);
        // One lowered table per pass avoids stale block/liveness indices.
        break;
    }
}

/// Lowers unguarded dense `cmp rF, #k; bne next` match chains (>= 5 arms, `max_val <= 32`,
/// density >= 50%) — including chains inside loops and arms containing `bl` calls — into
/// `cmp rF, #max_val; bhi default; tbb [pc, rF]` (#939).
fn lower_unguarded_dense_match_to_tbb(insts: &mut Vec<ArmInst>) {
    if insts.len() < 16 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let view = TbbView::build(insts, &cfg);
    if view.blocks.len() < 10 {
        return;
    }

    let mut delete = vec![false; insts.len()];
    let mut replace_with: HashMap<usize, Vec<ArmInst>> = HashMap::new();
    let mut claimed: HashSet<usize> = HashSet::new();

    for entry_bb in 0..view.blocks.len() {
        if claimed.contains(&entry_bb) || view.blocks[entry_bb].has_directive {
            continue;
        }
        let ei = &view.blocks[entry_bb].inst_indices;
        if ei.len() < 2 {
            continue;
        }
        let cmp0_idx = ei[ei.len() - 2];
        let bne0_idx = ei[ei.len() - 1];
        let Some((rf, val0)) = as_cmp_imm(&insts[cmp0_idx]) else {
            continue;
        };
        if val0 > 32 {
            continue;
        }
        let ArmInst::B {
            target: next0_lbl,
            cond: Some(ArmCond::Ne),
        } = &insts[bne0_idx]
        else {
            continue;
        };
        let Some(&next0_bb) = view.label_to_bb.get(next0_lbl) else {
            continue;
        };
        let arm0_bb = entry_bb + 1;
        if next0_bb <= arm0_bb
            || view.blocks[arm0_bb]
                .label
                .as_ref()
                .is_none_or(|l| view.ref_count(l) != 0)
            || view.ref_count(next0_lbl) != 1
            || view.has_ft[next0_bb]
        {
            continue;
        }

        let Some(TbbArmChain {
            arms, default_bb, ..
        }) = walk_cmp_bne_chain(
            insts,
            &view,
            rf,
            32,
            next0_bb,
            vec![(val0, entry_bb, arm0_bb)],
            HashSet::from([val0]),
        )
        else {
            continue;
        };
        if arms.len() < 5 {
            continue;
        }
        let max_val = arms.iter().map(|&(v, _, _)| v).max().unwrap_or(0);
        if max_val > 32 || arms.len() * 2 < (max_val as usize + 1) {
            continue;
        }
        if default_bb <= entry_bb || view.blocks[default_bb].label.is_none() {
            continue;
        }
        let Some((val_to_lbl, deleted_bbs)) = deduplicate_arms(insts, &cfg, &view, &arms) else {
            continue;
        };

        let default_lbl = view.blocks[default_bb].label.as_ref().unwrap().clone();
        let table_targets: Vec<String> = (0..=max_val)
            .map(|v| {
                val_to_lbl
                    .get(&v)
                    .cloned()
                    .unwrap_or_else(|| default_lbl.clone())
            })
            .collect();

        if !targets_fit_tbb_range(&view, entry_bb, &table_targets, &deleted_bbs, false, 4) {
            continue;
        }

        let tbl_lbl = format!("{}__tbbu_{entry_bb}", view.fn_prefix);
        replace_with.insert(
            cmp0_idx,
            vec![
                ArmInst::Cmp {
                    op: CmpOp::Cmp,
                    lhs: rf,
                    rhs: DpRhs::Imm {
                        val: i64::from(max_val),
                        hex: false,
                    },
                    cond: None,
                },
                ArmInst::B {
                    target: default_lbl,
                    cond: Some(ArmCond::Hi),
                },
                ArmInst::Tbb {
                    idx: rf,
                    table_label: tbl_lbl,
                    targets: table_targets,
                },
            ],
        );
        delete[bne0_idx] = true;
        for &bi in &deleted_bbs {
            if let Some(li) = view.blocks[bi].label_idx {
                delete[li] = true;
            }
            for &il in &view.blocks[bi].inst_indices {
                delete[il] = true;
            }
            claimed.insert(bi);
        }
        for &(_, disp_bb, arm_bb) in &arms {
            claimed.insert(disp_bb);
            claimed.insert(arm_bb);
        }
    }

    if !replace_with.is_empty() {
        let mut rebuilt = Vec::with_capacity(insts.len() + replace_with.len() * 2);
        for (idx, inst) in std::mem::take(insts).into_iter().enumerate() {
            if let Some(mut seq) = replace_with.remove(&idx) {
                rebuilt.append(&mut seq);
            } else if !delete[idx] {
                rebuilt.push(inst);
            }
        }
        *insts = rebuilt;
    }
}

/// Runs both guarded (`#653`) and unguarded dense (`#939`) Thumb-2 `tbb` match-chain lowerers.
pub(crate) fn lower_match_chains_to_tbb(insts: &mut Vec<ArmInst>) {
    lower_guarded_match_to_tbb(insts);
    lower_unguarded_dense_match_to_tbb(insts);
}

/// Extract the target label from a textual `tbb`/`tbh` table entry (`.byte (tgt - tbl) / 2`).
/// Retained temporarily for `peephole_dsp` until Phase 4.3.2d migrates `peephole_dsp` to typed LIR.
pub(crate) fn parse_tbb_table_target(line: &str) -> Option<&str> {
    let t = line.trim();
    let rest = t
        .strip_prefix(".byte (")
        .or_else(|| t.strip_prefix(".hword ("))?;
    Some(rest.split_once(" - ")?.0.trim())
}
