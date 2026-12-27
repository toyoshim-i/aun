//! Shared typed CFG, liveness, natural-loop, and prologue/epilogue helpers for `aun-arm`.
//!
//! Replaces the duplicated string-based CFG builders, `label_to_off` maps, `it*` block scanners,
//! register bitmask parsers, and `push`/`pop` rewriters that were previously copied across
//! `peephole*.rs`.

use std::collections::{HashMap, HashSet};

use aun_ir::lir_opt::LabelIndex;

use crate::lir::{
    ArmAddr, ArmCond, ArmFnMeta, ArmInst, ArmMemOp, ArmReg, BfOp, CmpOp, DpOp, DpRhs, Mov16Imm,
    MovSrc, Mul3Op, ShiftAmt, ShiftOp, reg_list_mask,
};

/// Returns `true` for non-executing metadata/formatting lines (`Blank`, `Comment`, `FnHeader`).
#[inline]
pub(crate) fn is_non_code(inst: &ArmInst) -> bool {
    matches!(
        inst,
        ArmInst::Blank | ArmInst::Comment(_) | ArmInst::FnHeader(_)
    )
}

/// Returns `true` for instructions that terminate or form a barrier for straight-line BB motion.
#[inline]
pub(crate) fn is_bb_barrier(inst: &ArmInst) -> bool {
    match inst {
        ArmInst::B { .. }
        | ArmInst::Cbz { .. }
        | ArmInst::Bl(_)
        | ArmInst::Blx(_)
        | ArmInst::Bx(_)
        | ArmInst::Tbb { .. }
        | ArmInst::It { .. }
        | ArmInst::Push(_)
        | ArmInst::Pop(_)
        | ArmInst::RetPlaceholder
        | ArmInst::InlineAsmBegin(_)
        | ArmInst::InlineAsmEnd(_)
        | ArmInst::Label(_)
        | ArmInst::Directive(_) => true,
        ArmInst::Raw(s) => {
            let mn = s.split_whitespace().next().unwrap_or("");
            mn.starts_with('b')
                || mn.starts_with("it")
                || matches!(
                    mn,
                    "cbz" | "cbnz" | "push" | "pop" | "svc" | "bkpt" | "tbb" | "tbh"
                )
        }
        _ => false,
    }
}

/// Returns `true` if `inst` is an unconditional control-flow terminator (never falls through).
#[inline]
pub(crate) fn is_uncond_term(inst: &ArmInst, in_it: bool) -> bool {
    if in_it {
        return false;
    }
    match inst {
        ArmInst::B { cond: None, .. }
        | ArmInst::Bx(_)
        | ArmInst::Tbb { .. }
        | ArmInst::RetPlaceholder => true,
        ArmInst::Pop(regs) => regs.contains("pc"),
        ArmInst::Raw(s) => {
            let t = s.trim();
            t.starts_with("b ") || t.starts_with("tbh ") || t.starts_with("tbb ")
        }
        _ => false,
    }
}

/// Returns the branch target label if `inst` is a direct conditional or unconditional branch.
#[inline]
pub(crate) fn branch_target(inst: &ArmInst) -> Option<(Option<ArmCond>, &str)> {
    match inst {
        ArmInst::B { target, cond } => Some((*cond, target.as_str())),
        ArmInst::Cbz { target, .. } => Some((Some(ArmCond::Eq), target.as_str())),
        _ => None,
    }
}

/// Returns `(dst, src)` for an unpredicated, non-flag-setting `mov rD, rS` between GP regs.
#[inline]
pub(crate) fn as_mov_rr(inst: &ArmInst) -> Option<(ArmReg, ArmReg)> {
    match *inst {
        ArmInst::Mov {
            dst,
            src: MovSrc::Reg(src),
            set_flags: false,
            cond: None,
        } if dst.is_gp() && src.is_gp() => Some((dst, src)),
        _ => None,
    }
}

/// Returns `(lhs, imm)` for an unpredicated `cmp rX, #imm` (`imm >= 0`) on a GP reg.
#[inline]
pub(crate) fn as_cmp_imm(inst: &ArmInst) -> Option<(ArmReg, u32)> {
    match *inst {
        ArmInst::Cmp {
            op: CmpOp::Cmp,
            lhs,
            rhs: DpRhs::Imm { val, .. },
            cond: None,
        } if lhs.is_gp() && val >= 0 => Some((lhs, val as u32)),
        _ => None,
    }
}

/// Returns `(is_movt, dst, imm16)` for an unpredicated `movw`/`movt rD, #imm16` on a GP reg.
#[inline]
pub(crate) fn as_movw_movt_imm(inst: &ArmInst) -> Option<(bool, ArmReg, u32)> {
    match inst {
        ArmInst::Movw {
            dst,
            imm: Mov16Imm::Imm { val, .. },
            cond: None,
        } if dst.is_gp() && *val <= 0xFFFF => Some((false, *dst, *val)),
        ArmInst::Movt {
            dst,
            imm: Mov16Imm::Imm { val, .. },
            cond: None,
        } if dst.is_gp() && *val <= 0xFFFF => Some((true, *dst, *val)),
        _ => None,
    }
}

/// Returns the destination register of an unpredicated, non-flag-setting single-destination ALU
/// or non-writeback load instruction eligible for register coalescing (`#630`).
pub(crate) fn nonflags_single_dst_reg(inst: &ArmInst) -> Option<ArmReg> {
    match *inst {
        ArmInst::Dp {
            op: DpOp::Add | DpOp::Sub | DpOp::Rsb | DpOp::And | DpOp::Orr | DpOp::Eor | DpOp::Bic,
            dst,
            set_flags: false,
            cond: None,
            ..
        }
        | ArmInst::Shift {
            op: ShiftOp::Lsl | ShiftOp::Lsr | ShiftOp::Asr,
            dst,
            set_flags: false,
            cond: None,
            ..
        }
        | ArmInst::Mul3 {
            op: Mul3Op::Mul | Mul3Op::Smulwb,
            dst,
            cond: None,
            ..
        }
        | ArmInst::Sat {
            dst, cond: None, ..
        }
        | ArmInst::BitField {
            op: BfOp::Ubfx | BfOp::Sbfx,
            dst,
            cond: None,
            ..
        } if dst.is_gp() => Some(dst),
        ArmInst::Mem {
            op,
            reg,
            ref addr,
            cond: None,
        } if op.is_load() && addr.writeback_mask() == 0 && reg.is_gp() => Some(reg),
        _ => None,
    }
}

/// Retargets the destination register of an instruction accepted by [`nonflags_single_dst_reg`].
pub(crate) fn set_nonflags_single_dst_reg(inst: &mut ArmInst, new_dst: ArmReg) -> bool {
    match inst {
        ArmInst::Dp { dst, .. }
        | ArmInst::Shift { dst, .. }
        | ArmInst::Mul3 { dst, .. }
        | ArmInst::Sat { dst, .. }
        | ArmInst::BitField { dst, .. } => {
            *dst = new_dst;
            true
        }
        ArmInst::Mem { reg, .. } => {
            *reg = new_dst;
            true
        }
        _ => false,
    }
}

/// Returns the base register of an [`ArmAddr`].
#[inline]
pub(crate) const fn addr_base_reg(addr: &ArmAddr) -> ArmReg {
    match *addr {
        ArmAddr::BaseImm { base, .. }
        | ArmAddr::PreIdx { base, .. }
        | ArmAddr::PostIdx { base, .. }
        | ArmAddr::BaseReg { base, .. } => base,
    }
}

/// Returns the next executing instruction index in the same basic block starting at `from`,
/// skipping non-code items (`Blank`, `Comment`, `FnHeader`) and stopping at labels/directives/asm.
pub(crate) fn next_insn_in_bb(insts: &[ArmInst], mut from: usize) -> Option<usize> {
    while from < insts.len() {
        match &insts[from] {
            ArmInst::Blank | ArmInst::Comment(_) | ArmInst::FnHeader(_) => {
                from += 1;
            }
            ArmInst::Label(_)
            | ArmInst::Directive(_)
            | ArmInst::InlineAsmBegin(_)
            | ArmInst::InlineAsmEnd(_) => return None,
            _ => return Some(from),
        }
    }
    None
}

/// Returns the previous executing instruction index in the same basic block strictly before `before`.
pub(crate) fn prev_insn_in_bb(insts: &[ArmInst], mut before: usize) -> Option<usize> {
    while before > 0 {
        before -= 1;
        match &insts[before] {
            ArmInst::Blank | ArmInst::Comment(_) | ArmInst::FnHeader(_) => continue,
            ArmInst::Label(_)
            | ArmInst::Directive(_)
            | ArmInst::InlineAsmBegin(_)
            | ArmInst::InlineAsmEnd(_) => return None,
            _ => return Some(before),
        }
    }
    None
}

/// Returns the register bitmask of a `Push(...)` instruction, if `inst` is a push.
#[inline]
pub(crate) fn reg_list_mask_from_push(inst: &ArmInst) -> Option<u16> {
    match inst {
        ArmInst::Push(list) => Some(reg_list_mask(list)),
        _ => None,
    }
}

/// Parses an ARM register list (`{r4, r5, r6, lr}` or `{r4-r11, pc}`) into individual [`ArmReg`]s.
pub(crate) fn parse_reg_list_regs(list: &str) -> Option<Vec<ArmReg>> {
    let inner = list.trim().strip_prefix('{')?.strip_suffix('}')?;
    let mut regs = Vec::new();
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            let ra = ArmReg::parse(a)?;
            let rb = ArmReg::parse(b)?;
            for r in ra.0.min(rb.0)..=ra.0.max(rb.0) {
                regs.push(ArmReg(r));
            }
        } else {
            regs.push(ArmReg::parse(p)?);
        }
    }
    Some(regs)
}

/// Formats an ARM register list in canonical register order (`r4, r5, ..., r11, lr`/`pc`).
pub(crate) fn format_reg_list(regs: &[ArmReg]) -> String {
    let mut sorted = regs.to_vec();
    sorted.sort_unstable_by_key(|r| r.0);
    sorted.dedup();
    let names: Vec<String> = sorted
        .into_iter()
        .map(|r| match r.0 {
            13 => "sp".to_string(),
            14 => "lr".to_string(),
            15 => "pc".to_string(),
            n => format!("r{n}"),
        })
        .collect();
    format!("{{{}}}", names.join(", "))
}

/// Widens a leaf function's entry `push {...}` and all matching `pop {...}` instructions by
/// inserting `extra_regs` in canonical order.
pub(crate) fn widen_leaf_push_pop(
    insts: &mut [ArmInst],
    entry_push_idx: usize,
    extra_regs: &[ArmReg],
) {
    if extra_regs.is_empty() {
        return;
    }
    let widen = |list: &str| -> Option<String> {
        let mut regs = parse_reg_list_regs(list)?;
        for &r in extra_regs {
            if !regs.contains(&r) {
                regs.push(r);
            }
        }
        Some(format_reg_list(&regs))
    };
    if let ArmInst::Push(list) = &mut insts[entry_push_idx]
        && let Some(new_list) = widen(list)
    {
        *list = new_list;
    }
    for inst in insts.iter_mut() {
        if let ArmInst::Pop(list) = inst
            && let Some(new_list) = widen(list)
        {
            *list = new_list;
        }
    }
}

/// Returns `true` if `inst` is a non-flag-setting pure register instruction safe to duplicate/skip
/// in a TBB trailing-select prefix (`#653`).
pub(crate) fn is_pure_reg_prefix_inst(inst: &ArmInst) -> bool {
    match inst {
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
        | ArmInst::Cmp { .. }
        | ArmInst::It { .. }
        | ArmInst::Nop => true,
        ArmInst::Mem { op, .. } => op.is_load(),
        _ => false,
    }
}

/// Returns `true` if `inst` supports direct source-register substitution of `old_reg` -> `new_reg`
/// for hoisted constant propagation (`#675`, `#717`), without modifying its destination register.
pub(crate) fn can_substitute_const_source(inst: &ArmInst, old_reg: ArmReg) -> bool {
    let old_m = old_reg.mask();
    match inst {
        ArmInst::Dp {
            op: DpOp::Add | DpOp::Sub | DpOp::Rsb | DpOp::And | DpOp::Orr | DpOp::Eor | DpOp::Bic,
            dst,
            lhs,
            rhs,
            set_flags: false,
            cond: None,
        } => *dst != old_reg && ((lhs.mask() | rhs.uses_mask()) & old_m) != 0,
        ArmInst::Mul3 {
            op: Mul3Op::Mul | Mul3Op::Smmul,
            dst,
            lhs,
            rhs,
            shift: None,
            cond: None,
        } => *dst != old_reg && ((lhs.mask() | rhs.mask()) & old_m) != 0,
        ArmInst::Mul4 {
            op: crate::lir::Mul4Op::Mla | crate::lir::Mul4Op::Mls | crate::lir::Mul4Op::Smmla,
            dst,
            rn,
            rm,
            ra,
            cond: None,
        } => *dst != old_reg && ((rn.mask() | rm.mask() | ra.mask()) & old_m) != 0,
        _ => false,
    }
}

/// Substitutes all source register occurrences of `old_reg` with `new_reg` on an instruction
/// accepted by [`can_substitute_const_source`].
pub(crate) fn substitute_const_source(inst: &mut ArmInst, old_reg: ArmReg, new_reg: ArmReg) {
    let repl = |r: &mut ArmReg| {
        if *r == old_reg {
            *r = new_reg;
        }
    };
    match inst {
        ArmInst::Dp { lhs, rhs, .. } => {
            repl(lhs);
            if let DpRhs::Reg(reg, _) = rhs {
                repl(reg);
            }
        }
        ArmInst::Mul3 { lhs, rhs, .. } => {
            repl(lhs);
            repl(rhs);
        }
        ArmInst::Mul4 { rn, rm, ra, .. } => {
            repl(rn);
            repl(rm);
            repl(ra);
        }
        _ => {}
    }
}

/// Complete typed CFG, IT/inline-asm masks, and backward liveness for one ARM function.
pub(crate) struct ArmFnCfg {
    pub(crate) meta: Option<ArmFnMeta>,
    pub(crate) ret_live_mask: u16,
    pub(crate) bb_starts: Vec<usize>,
    pub(crate) inst_to_bb: Vec<usize>,
    pub(crate) succs: Vec<Vec<usize>>,
    pub(crate) it_mask: Vec<bool>,
    pub(crate) in_asm: Vec<bool>,
    pub(crate) live_before: Vec<u16>,
    pub(crate) live_after: Vec<u16>,
}

/// A single-backedge call-free natural loop in a typed ARM function.
#[derive(Debug, Clone)]
pub(crate) struct NaturalLoop {
    pub(crate) header: usize,
    pub(crate) latch: usize,
}

impl ArmFnCfg {
    /// Builds CFG, $O(1)$ label index, IT/inline-asm masks, and exact backward register liveness
    /// (including `ArmInst::Tbb` jump-table successors and all 1..=4 IT block slots).
    pub(crate) fn build(insts: &[ArmInst]) -> Self {
        let len = insts.len();
        let meta = insts.iter().find_map(|i| match i {
            ArmInst::FnHeader(m) => Some(m.clone()),
            _ => None,
        });
        let ret_live_mask = meta.as_ref().map_or(0b0011, |m| m.ret_live_mask);
        let labels = LabelIndex::build(insts, ArmInst::label_name);

        if len == 0 {
            return Self {
                meta,
                ret_live_mask,
                bb_starts: vec![0],
                inst_to_bb: Vec::new(),
                succs: Vec::new(),
                it_mask: Vec::new(),
                in_asm: Vec::new(),
                live_before: Vec::new(),
                live_after: Vec::new(),
            };
        }

        // Compute inline-asm and IT-block line masks in a single linear pass.
        let mut in_asm = vec![false; len];
        let mut it_mask = vec![false; len];
        let mut inside_asm = false;
        let mut it_rem = 0usize;
        for (i, inst) in insts.iter().enumerate() {
            match inst {
                ArmInst::InlineAsmBegin(_) => {
                    inside_asm = true;
                    in_asm[i] = true;
                    it_rem = 0;
                    continue;
                }
                ArmInst::InlineAsmEnd(_) => {
                    in_asm[i] = true;
                    inside_asm = false;
                    it_rem = 0;
                    continue;
                }
                _ if inside_asm => {
                    in_asm[i] = true;
                    continue;
                }
                ArmInst::Blank | ArmInst::Comment(_) | ArmInst::FnHeader(_) => continue,
                ArmInst::Label(_) | ArmInst::Directive(_) => {
                    it_rem = 0;
                    continue;
                }
                ArmInst::It { .. } => {
                    it_rem = inst.it_slot_count();
                    continue;
                }
                _ => {
                    if it_rem > 0 {
                        it_mask[i] = true;
                        it_rem -= 1;
                    }
                }
            }
        }

        // Identify basic-block boundaries.
        let mut is_bb_start = vec![false; len];
        is_bb_start[0] = true;
        for (i, inst) in insts.iter().enumerate() {
            match inst {
                ArmInst::Label(_) => {
                    is_bb_start[i] = true;
                }
                ArmInst::B { .. } | ArmInst::Cbz { .. } | ArmInst::Tbb { .. }
                    if !in_asm[i] && i + 1 < len =>
                {
                    is_bb_start[i + 1] = true;
                }
                ArmInst::Bx(r) if *r == ArmReg::LR && !in_asm[i] && i + 1 < len => {
                    is_bb_start[i + 1] = true;
                }
                ArmInst::Pop(regs) if regs.contains("pc") && !in_asm[i] && i + 1 < len => {
                    is_bb_start[i + 1] = true;
                }
                _ => {}
            }
        }

        let mut bb_starts: Vec<usize> = (0..len).filter(|&i| is_bb_start[i]).collect();
        bb_starts.push(len);
        let n_bbs = bb_starts.len() - 1;
        let mut inst_to_bb = vec![0usize; len];
        for bi in 0..n_bbs {
            for slot in &mut inst_to_bb[bb_starts[bi]..bb_starts[bi + 1]] {
                *slot = bi;
            }
        }

        let mut line_ud = vec![(0u16, 0u16); len];
        let mut bb_use = vec![0u16; n_bbs];
        let mut bb_def = vec![0u16; n_bbs];
        let mut bb_exit_live = vec![0u16; n_bbs];
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n_bbs];

        for bi in 0..n_bbs {
            let s = bb_starts[bi];
            let e = bb_starts[bi + 1];
            let mut u_mask = 0u16;
            let mut d_mask = 0u16;
            let mut falls_through = true;
            for off in s..e {
                let inst = &insts[off];
                let in_it = it_mask[off];
                let (u, d) = if in_asm[off] {
                    (0x1FFF, 0)
                } else {
                    match inst {
                        // Prologue push / non-return pop do not pollute GP liveness.
                        ArmInst::Push(_) => (0, 0),
                        ArmInst::Pop(regs) => {
                            if regs.contains("pc") {
                                (ret_live_mask, 0)
                            } else {
                                (0, 0)
                            }
                        }
                        ArmInst::Bx(r) if *r == ArmReg::LR && !in_it => (ret_live_mask, 0),
                        _ => inst.use_def_masks(in_it),
                    }
                };
                line_ud[off] = (u, d);
                u_mask |= u & !d_mask;
                d_mask |= d;

                if in_asm[off] || in_it {
                    continue;
                }
                match inst {
                    ArmInst::B { target, cond } => {
                        if cond.is_none() {
                            falls_through = false;
                        }
                        if let Some(to) = labels.get(target.as_str()) {
                            succs[bi].push(inst_to_bb[to]);
                        } else {
                            bb_exit_live[bi] = 0x1FFF;
                        }
                    }
                    ArmInst::Cbz { target, .. } => {
                        if let Some(to) = labels.get(target.as_str()) {
                            succs[bi].push(inst_to_bb[to]);
                        } else {
                            bb_exit_live[bi] = 0x1FFF;
                        }
                    }
                    ArmInst::Tbb { targets, .. } => {
                        falls_through = false;
                        for tgt in targets {
                            if let Some(to) = labels.get(tgt.as_str()) {
                                let tbb = inst_to_bb[to];
                                if !succs[bi].contains(&tbb) {
                                    succs[bi].push(tbb);
                                }
                            } else {
                                bb_exit_live[bi] = 0x1FFF;
                            }
                        }
                    }
                    ArmInst::Bx(r) if *r == ArmReg::LR => {
                        falls_through = false;
                    }
                    ArmInst::Pop(regs) if regs.contains("pc") => {
                        falls_through = false;
                    }
                    ArmInst::Raw(s) if s.trim().starts_with("tbh ") => {
                        falls_through = false;
                        bb_exit_live[bi] = 0x1FFF;
                    }
                    _ => {}
                }
            }
            if falls_through {
                if bi + 1 < n_bbs {
                    succs[bi].push(bi + 1);
                } else {
                    bb_exit_live[bi] = 0x1FFF;
                }
            }
            bb_use[bi] = u_mask;
            bb_def[bi] = d_mask;
        }

        let mut live_in = vec![0u16; n_bbs];
        let mut live_out = vec![0u16; n_bbs];
        loop {
            let mut changed = false;
            for bi in (0..n_bbs).rev() {
                let mut lo = bb_exit_live[bi];
                for &si in &succs[bi] {
                    lo |= live_in[si];
                }
                let li = bb_use[bi] | (lo & !bb_def[bi]);
                if lo != live_out[bi] || li != live_in[bi] {
                    live_out[bi] = lo;
                    live_in[bi] = li;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let mut live_before = vec![0u16; len];
        let mut live_after = vec![0u16; len];
        for bi in 0..n_bbs {
            let s = bb_starts[bi];
            let e = bb_starts[bi + 1];
            let mut cur = live_out[bi];
            for off in (s..e).rev() {
                live_after[off] = cur;
                let (u, d) = line_ud[off];
                cur = u | (cur & !d);
                live_before[off] = cur;
            }
        }

        Self {
            meta,
            ret_live_mask,
            bb_starts,
            inst_to_bb,
            succs,
            it_mask,
            in_asm,
            live_before,
            live_after,
        }
    }

    /// Finds single-backedge call-free natural loops whose preheader falls straight through
    /// into the header label and whose internal labels have no external branch entries.
    pub(crate) fn find_call_free_natural_loops(&self, insts: &[ArmInst]) -> Vec<NaturalLoop> {
        let mut branch_srcs: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, inst) in insts.iter().enumerate() {
            if let Some((_, tgt)) = branch_target(inst) {
                branch_srcs.entry(tgt).or_default().push(i);
            } else if let ArmInst::Tbb { targets, .. } = inst {
                for tgt in targets {
                    branch_srcs.entry(tgt.as_str()).or_default().push(i);
                }
            }
        }

        let mut loops = Vec::new();
        for (h_off, inst) in insts.iter().enumerate() {
            let ArmInst::Label(hdr_lbl) = inst else {
                continue;
            };
            if h_off == 0 {
                continue;
            }
            // Preheader must fall through directly into `hdr_lbl:`.
            if let Some(prev) = prev_insn_in_bb(insts, h_off)
                && is_uncond_term(&insts[prev], self.it_mask[prev])
            {
                continue;
            }
            let Some(srcs) = branch_srcs.get(hdr_lbl.as_str()) else {
                continue;
            };
            let back_edges: Vec<usize> = srcs.iter().copied().filter(|&s| s > h_off).collect();
            if back_edges.len() != 1 || srcs.iter().any(|&s| s < h_off) {
                continue;
            }
            let latch = back_edges[0];
            let call_free_natural = (h_off..=latch).all(|o| {
                if self.in_asm[o] {
                    return false;
                }
                if o > h_off
                    && let ArmInst::Label(lbl) = &insts[o]
                    && branch_srcs
                        .get(lbl.as_str())
                        .is_some_and(|bs| bs.iter().any(|&s| s < h_off || s > latch))
                {
                    return false;
                }
                !matches!(
                    &insts[o],
                    ArmInst::Bl(_) | ArmInst::Blx(_) | ArmInst::Tbb { .. }
                ) && !matches!(&insts[o], ArmInst::Bx(r) if *r != ArmReg::LR)
                    && !matches!(&insts[o], ArmInst::Raw(s) if s.trim().starts_with("tbh "))
            });
            if call_free_natural {
                loops.push(NaturalLoop {
                    header: h_off,
                    latch,
                });
            }
        }
        loops
    }

    /// Computes register usage mask across all non-prologue/epilogue instructions in `insts`.
    pub(crate) fn fn_body_used_mask(&self, insts: &[ArmInst]) -> u16 {
        let mut mask = 0u16;
        for (i, inst) in insts.iter().enumerate() {
            if matches!(inst, ArmInst::Push(_) | ArmInst::Pop(_)) {
                continue;
            }
            let (u, d) = inst.use_def_masks(self.it_mask[i]);
            mask |= u | d;
        }
        mask
    }

    /// Returns whether `r14` (`lr`) is saved at entry, restored via `pop {..., pc}`, and never
    /// otherwise referenced in `insts` (eligible for leaf/call-free loop hoisting `#652`).
    pub(crate) fn can_reuse_saved_r14(insts: &[ArmInst]) -> bool {
        let has_push_lr = insts.iter().any(
            |i| matches!(i, ArmInst::Push(list) if (reg_list_mask(list) & ArmReg::LR.mask()) != 0),
        );
        let has_pop_pc = insts.iter().any(
            |i| matches!(i, ArmInst::Pop(list) if (reg_list_mask(list) & ArmReg::PC.mask()) != 0),
        );
        if !has_push_lr || !has_pop_pc {
            return false;
        }
        insts.iter().all(|i| match i {
            ArmInst::Push(_) | ArmInst::Pop(_) => true,
            ArmInst::Bl(_) | ArmInst::Blx(_) => false,
            _ => {
                let (u, d) = i.use_def_masks(false);
                ((u | d) & ArmReg::LR.mask()) == 0
            }
        })
    }

    /// Returns whether a leaf function's `push {...}` (without `lr`) can safely be widened with
    /// unused callee-saved registers (`#716`, `#717`).
    pub(crate) fn can_widen_leaf_push_pop(&self, insts: &[ArmInst]) -> Option<usize> {
        let entry_push = insts.iter().position(|i| matches!(i, ArmInst::Push(_)))?;
        let ArmInst::Push(list) = &insts[entry_push] else {
            return None;
        };
        if (reg_list_mask(list) & ArmReg::LR.mask()) != 0 {
            return None;
        }
        let safe = insts.iter().enumerate().all(|(i, inst)| {
            if self.in_asm[i] {
                return false;
            }
            match inst {
                ArmInst::Bl(_) | ArmInst::Blx(_) => false,
                ArmInst::Push(_) | ArmInst::Pop(_) => true,
                _ => {
                    let (u, d) = inst.use_def_masks(false);
                    ((u | d) & ArmReg::SP.mask()) == 0
                }
            }
        });
        safe.then_some(entry_push)
    }
}

/// Checks whether a typed store's addressing mode is `[rBase, #0]` (explicit or implicit zero).
#[inline]
pub(crate) fn as_zero_offset_mem(inst: &ArmInst) -> Option<(ArmMemOp, ArmReg, ArmReg)> {
    match *inst {
        ArmInst::Mem {
            op,
            reg,
            addr: ArmAddr::BaseImm { base, off: 0, .. },
            cond: None,
        } if reg.is_gp() && base.is_gp() => Some((op, reg, base)),
        _ => None,
    }
}

/// Returns `(shift_op, dst, src, amount)` for unpredicated non-flag `asr`/`lsl` eligible for
/// folding into `ssat`/`usat` (`#628`).
#[inline]
pub(crate) fn as_sat_foldable_shift(inst: &ArmInst) -> Option<(ShiftOp, ArmReg, ArmReg, u8)> {
    match *inst {
        ArmInst::Shift {
            op: op @ (ShiftOp::Asr | ShiftOp::Lsl),
            dst,
            lhs,
            amt: ShiftAmt::Imm(k),
            set_flags: false,
            cond: None,
        } if dst.is_gp()
            && lhs.is_gp()
            && ((op == ShiftOp::Asr && (1..=32).contains(&k))
                || (op == ShiftOp::Lsl && (1..=31).contains(&k))) =>
        {
            Some((op, dst, lhs, k))
        }
        _ => None,
    }
}

/// Returns `(op, reg, off)` for an unpredicated `[r9, #off]` load/store (`off >= 0`, GP or `r14`).
#[inline]
pub(crate) fn as_r9_mem(inst: &ArmInst) -> Option<(ArmMemOp, ArmReg, u32)> {
    match *inst {
        ArmInst::Mem {
            op,
            reg,
            addr:
                ArmAddr::BaseImm {
                    base: ArmReg::R9,
                    off,
                    ..
                },
            cond: None,
        } if reg.is_sched_gp() && off >= 0 => Some((op, reg, off as u32)),
        _ => None,
    }
}

/// Structurally renames every register occurrence of `from` to `to` on a typed [`ArmInst`].
/// Returns `false` if `inst` is a raw/push/pop/call instruction that cannot be structurally renamed.
pub(crate) fn rename_reg(inst: &mut ArmInst, from: ArmReg, to: ArmReg) -> bool {
    let r = |reg: &mut ArmReg| {
        if *reg == from {
            *reg = to;
        }
    };
    match inst {
        ArmInst::Mov { dst, src, .. } => {
            r(dst);
            if let MovSrc::Reg(s) = src {
                r(s);
            }
            true
        }
        ArmInst::Mvn { dst, src, .. } => {
            r(dst);
            if let DpRhs::Reg(s, _) = src {
                r(s);
            }
            true
        }
        ArmInst::Movw { dst, .. } | ArmInst::Movt { dst, .. } => {
            r(dst);
            true
        }
        ArmInst::Dp { dst, lhs, rhs, .. } => {
            r(dst);
            r(lhs);
            if let DpRhs::Reg(s, _) = rhs {
                r(s);
            }
            true
        }
        ArmInst::Shift { dst, lhs, amt, .. } => {
            r(dst);
            r(lhs);
            if let ShiftAmt::Reg(s) = amt {
                r(s);
            }
            true
        }
        ArmInst::Ext { dst, src, .. }
        | ArmInst::BitField { dst, src, .. }
        | ArmInst::Sat { dst, src, .. } => {
            r(dst);
            r(src);
            true
        }
        ArmInst::Mul3 { dst, lhs, rhs, .. } => {
            r(dst);
            r(lhs);
            r(rhs);
            true
        }
        ArmInst::Mul4 {
            dst, rn, rm, ra, ..
        } => {
            r(dst);
            r(rn);
            r(rm);
            r(ra);
            true
        }
        ArmInst::WideMul {
            rd_lo,
            rd_hi,
            rn,
            rm,
            ..
        } => {
            r(rd_lo);
            r(rd_hi);
            r(rn);
            r(rm);
            true
        }
        ArmInst::Cmp { lhs, rhs, .. } => {
            r(lhs);
            if let DpRhs::Reg(s, _) = rhs {
                r(s);
            }
            true
        }
        ArmInst::Mem { reg, addr, .. } => {
            r(reg);
            match addr {
                ArmAddr::BaseImm { base, .. }
                | ArmAddr::PreIdx { base, .. }
                | ArmAddr::PostIdx { base, .. } => r(base),
                ArmAddr::BaseReg { base, idx, .. } => {
                    r(base);
                    r(idx);
                }
            }
            true
        }
        ArmInst::Cbz { reg, .. } => {
            r(reg);
            true
        }
        ArmInst::Nop
        | ArmInst::Blank
        | ArmInst::Comment(_)
        | ArmInst::FnHeader(_)
        | ArmInst::Label(_)
        | ArmInst::Directive(_)
        | ArmInst::B { .. } => true,
        _ => false,
    }
}

/// Returns `true` if NZCV flags at `start` are provably overwritten (or discarded at a
/// call/return) before any flag-reading instruction within `insts[start..end_exclusive]` (#755, #774).
pub(crate) fn are_flags_dead_after_in_bb(
    insts: &[ArmInst],
    cfg: &ArmFnCfg,
    start: usize,
    end_exclusive: usize,
) -> bool {
    let limit = end_exclusive.min(insts.len());
    for (k, inst) in insts.iter().enumerate().take(limit).skip(start) {
        if cfg.in_asm[k] || cfg.it_mask[k] {
            return false;
        }
        if is_non_code(inst) {
            continue;
        }
        match inst {
            ArmInst::Label(_) | ArmInst::Directive(_) | ArmInst::It { .. } => return false,
            ArmInst::B { cond: Some(_), .. } => return false,
            ArmInst::Dp {
                op: DpOp::Adc | DpOp::Sbc,
                ..
            } => return false,
            // Flag-killing instructions / ABI call & return boundaries.
            ArmInst::Cmp { .. } | ArmInst::Bl(_) | ArmInst::Blx(_) => return true,
            ArmInst::Bx(r) if *r == ArmReg::LR => return true,
            ArmInst::Pop(regs) if regs.contains("pc") => return true,
            ArmInst::Dp {
                set_flags: true, ..
            }
            | ArmInst::Shift {
                set_flags: true, ..
            }
            | ArmInst::Mov {
                set_flags: true, ..
            }
            | ArmInst::Mvn {
                set_flags: true, ..
            }
            | ArmInst::Mul3 {
                op: Mul3Op::Muls, ..
            } => return true,
            // Control-flow exits / unknown raw instructions stop conservatively.
            ArmInst::B { cond: None, .. }
            | ArmInst::Bx(_)
            | ArmInst::Cbz { .. }
            | ArmInst::Tbb { .. }
            | ArmInst::Pop(_)
            | ArmInst::RetPlaceholder
            | ArmInst::InlineAsmBegin(_)
            | ArmInst::InlineAsmEnd(_)
            | ArmInst::Raw(_) => return false,
            // Non-flag-setting ALU, shift, memory, push, nop leave NZCV untouched.
            _ => continue,
        }
    }
    false
}

/// Computes a per-instruction mask marking inline-`asm!` delimiter and body items.
pub(crate) fn compute_in_asm_mask(insts: &[ArmInst]) -> Vec<bool> {
    let mut mask = vec![false; insts.len()];
    let mut inside = false;
    for (i, inst) in insts.iter().enumerate() {
        match inst {
            ArmInst::InlineAsmBegin(_) => {
                inside = true;
                mask[i] = true;
            }
            ArmInst::InlineAsmEnd(_) => {
                mask[i] = true;
                inside = false;
            }
            _ if inside => {
                mask[i] = true;
            }
            _ => {}
        }
    }
    mask
}

/// Utility helper returning the set of branch-referenced labels in `insts` (including `Tbb`).
pub(crate) fn collect_label_refs(insts: &[ArmInst]) -> HashSet<String> {
    let mut refs = HashSet::new();
    for inst in insts {
        if let Some((_, tgt)) = branch_target(inst) {
            refs.insert(tgt.to_string());
        } else if let ArmInst::Tbb { targets, .. } = inst {
            for t in targets {
                refs.insert(t.clone());
            }
        }
    }
    refs
}

/// Suppresses unused-function warnings for utility helpers shared across incremental Phase 4.3.2
/// migration commits.
#[allow(dead_code)]
fn _keep_shared_cfg_helpers_used(cfg: &ArmFnCfg, insts: &[ArmInst]) -> usize {
    let _ = (
        &cfg.meta,
        cfg.ret_live_mask,
        &cfg.bb_starts,
        &cfg.succs,
        &cfg.inst_to_bb,
    );
    collect_label_refs(insts).len()
}
