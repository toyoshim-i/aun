//! LIR machine outliner for Z80 code-size compression.
//!
//! Identifies repeated straight-line `LirInst` sequences within single basic blocks,
//! extracts them into shared `__aun_out_<id>` helper routines when net encoded bytes
//! (accounting for `call` overhead + helper `ret`/tail-`jp`) decrease, and collapses
//! trailing `call target; ret` sequences into `jp target`.

mod catalog;
mod inline_args;
mod tail_layout;

pub use catalog::{ExternalOutliner, extract_outliner_catalog};
use tail_layout::{collapse_tail_calls_lir, layout_fallthrough_units, merge_shared_tails};

use crate::lir::{
    ControlFlow, IndexReg, LirInst, LirItem, LirRegion, MemoryKind, Op8, Reg8, Reg16, RegSet,
    StackEffect, SymExpr,
};
use std::collections::{HashMap, HashSet, VecDeque};

/// Collects Z80 symbol names for `extern "asm"` functions that take any `in stack` argument.
/// Calling such callees pops caller-pushed arguments above the return address, so `outline_lir`
/// must never split a stack-argument call away from its caller's stack setup.
pub fn collect_stack_cleanup_extern_syms(program: &aun_ir::IrProgram) -> HashSet<String> {
    let mut out = HashSet::new();
    for ef in &program.externs {
        if ef
            .params
            .iter()
            .any(|(_, _, reg)| reg.eq_ignore_ascii_case("stack"))
        {
            out.insert(ef.name.clone());
        }
    }
    for f in &program.functions {
        if !f.fixed_abi_stack_params.is_empty() {
            out.insert(crate::analysis::z80_sym(&f.name));
            if let Some(ref exp) = f.export_name {
                out.insert(exp.clone());
            }
        }
    }
    out
}

fn is_outlinable(inst: &LirInst, forbidden_calls: &HashSet<String>) -> bool {
    match inst {
        LirInst::LdSp(_)
        | LirInst::Jp { .. }
        | LirInst::JpInd(_)
        | LirInst::Jr { .. }
        | LirInst::Djnz(_)
        | LirInst::Ret(_)
        | LirInst::Reti
        | LirInst::Retn
        | LirInst::Halt
        | LirInst::Di
        | LirInst::Ei
        | LirInst::InAImm(_)
        | LirInst::InAC
        | LirInst::OutImmA(_)
        | LirInst::OutCA
        | LirInst::ExSpIndex(_)
        | LirInst::ExSpHl
        | LirInst::Raw(_) => false,
        LirInst::Call { cond: Some(_), .. } => false,
        LirInst::Call { cond: None, target } => {
            !target.starts_with("__aun_out_") && !forbidden_calls.contains(target.as_str())
        }
        LirInst::Ld16Imm { dst, .. }
        | LirInst::Ld16Mem { dst, .. }
        | LirInst::Inc16(dst)
        | LirInst::Dec16(dst) => *dst != Reg16::SP,
        LirInst::St16Mem { src, .. } => *src != Reg16::SP,
        LirInst::Add16 { dst, src } => *dst != Reg16::SP && *src != Reg16::SP,
        LirInst::SbcHl { src } | LirInst::AdcHl { src } => *src != Reg16::SP,
        _ => true,
    }
}

const FP_ALL: u16 = u16::MAX;

fn fp_r8(reg: crate::lir::Reg8) -> u16 {
    RegSet::r8(reg).bits()
}

fn fp_r16(reg: Reg16) -> u16 {
    RegSet::r16(reg).bits() | if reg == Reg16::AF { 2 } else { 0 }
}

fn fp_index_reg(reg: IndexReg) -> u16 {
    match reg {
        IndexReg::IX => fp_r16(Reg16::IX),
        IndexReg::IY => fp_r16(Reg16::IY),
    }
}

/// Conservative `(uses, defs)` register footprint from shared effects, plus memory barrier flags.
fn inst_reg_mem_info(inst: &LirInst) -> (u16, u16, bool, bool) {
    let effects = inst.effects();
    if effects.is_reg_opaque()
        || effects.io
        || effects.changes_interrupts
        || effects.flow != ControlFlow::Next
        || matches!(
            inst,
            LirInst::Daa | LirInst::Rld | LirInst::Rrd | LirInst::ExSpHl | LirInst::ExSpIndex(_)
        )
    {
        return (FP_ALL, FP_ALL, true, true);
    }
    let (uses, defs) = effects.whole_register_uses_defs();
    let mut reads_mem = false;
    let mut writes_mem = false;
    for acc in effects.memory.iter().flatten() {
        match acc.kind {
            MemoryKind::Read => reads_mem = true,
            MemoryKind::Write => writes_mem = true,
            MemoryKind::ReadWrite => {
                reads_mem = true;
                writes_mem = true;
            }
        }
    }
    (uses, defs, reads_mem, writes_mem)
}

/// Returns `(dst_fp, use_fp, reads_mem)` for a load/copy that may become a hoisted helper parameter.
fn hoistable_load_spec(inst: &LirInst) -> Option<(u16, u16, bool)> {
    match inst {
        LirInst::Ld8 {
            dst,
            src: Op8::Imm(_),
        } => Some((fp_r8(*dst), 0, false)),
        LirInst::Ld8 {
            dst,
            src: Op8::Reg(src),
        } if dst != src => Some((fp_r8(*dst), fp_r8(*src), false)),
        LirInst::Ld8 {
            dst,
            src: Op8::Indexed(ir, _),
        } => Some((fp_r8(*dst), fp_index_reg(*ir), true)),
        LirInst::LdMem8 { dst, .. } => Some((fp_r8(*dst), 0, true)),
        LirInst::Ld16Imm { dst, .. } if *dst != Reg16::SP => Some((fp_r16(*dst), 0, false)),
        LirInst::Ld16Mem { dst, .. } if *dst != Reg16::SP => Some((fp_r16(*dst), 0, true)),
        _ => None,
    }
}

/// Returns `(dst_fp, use_fp, writes_mem)` for a store/copy that may be sunk after the helper call.
fn sinkable_store_spec(inst: &LirInst) -> Option<(u16, u16, bool)> {
    match inst {
        LirInst::StMem8 { src, .. } => Some((0, fp_r8(*src), true)),
        LirInst::St16Mem { src, .. } if *src != Reg16::SP => Some((0, fp_r16(*src), true)),
        LirInst::LdInd8 { reg, src, .. } => {
            let src_fp = match src {
                Op8::Reg(r) => fp_r8(*r),
                Op8::Imm(_) => 0,
                _ => return None,
            };
            Some((0, fp_index_reg(*reg) | src_fp, true))
        }
        LirInst::Ld8 {
            dst,
            src: Op8::Reg(src),
        } if dst != src => Some((fp_r8(*dst), fp_r8(*src), false)),
        _ => None,
    }
}

/// Parameterized-outlining view of a window:
/// - loads/copies (`ld r, imm/reg/(ix/iy+d)/(addr)`, `ld rr, imm/(addr)`) that can be hoisted
///   to the window start stay in front of the `call` at each call site (unified by destination
///   register so immediate, register, and memory sources share one helper);
/// - stores/copies (`ld (addr), r/rr`, `ld (ix/iy+d), r/imm`, `ld dst, src`) that can be sunk
///   to the window end stay after the `call` at each call site.
///
/// When `imm_only` is true, only immediate loads (`ld r, imm`, `ld rr, imm`) are parameterized,
/// preserving exact memory/register loads inside the helper body so sites sharing an identical
/// memory load are not merged with unrelated sites that load a different address.
/// Returns `(hoist_offsets, sink_offsets, normalized_key, used_extended)`.
pub(super) use crate::lir::BankSwitch;

#[inline]
pub(super) fn bank_switch_of(effects: crate::lir::InstEffects<'_>) -> BankSwitch {
    effects.bank_switch
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BankAxis {
    Unreached,
    Main,
    Alt,
    Unknown,
}

impl BankAxis {
    #[inline]
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unreached, x) | (x, Self::Unreached) => x,
            (a, b) if a == b => a,
            _ => Self::Unknown,
        }
    }

    #[inline]
    fn flip(self) -> Self {
        match self {
            Self::Main => Self::Alt,
            Self::Alt => Self::Main,
            other => other,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BankState {
    af: BankAxis,
    gpr: BankAxis,
}

impl BankState {
    const UNREACHED: Self = Self {
        af: BankAxis::Unreached,
        gpr: BankAxis::Unreached,
    };
    const MAIN: Self = Self {
        af: BankAxis::Main,
        gpr: BankAxis::Main,
    };
    const UNKNOWN: Self = Self {
        af: BankAxis::Unknown,
        gpr: BankAxis::Unknown,
    };

    #[inline]
    fn join(self, other: Self) -> Self {
        Self {
            af: self.af.join(other.af),
            gpr: self.gpr.join(other.gpr),
        }
    }

    #[inline]
    fn is_main(self) -> bool {
        self.af == BankAxis::Main && self.gpr == BankAxis::Main
    }
}

/// Computes intra-function forward CFG bank state `(af_bank, gpr_bank)` in $O(N)$ time,
/// returning `true` at item `i` iff incoming `af == Main && gpr == Main`.
///
/// Each top-level function label (`!is_intra_fn_label(lbl)`) starts in `(Main, Main)`.
/// `ExAf` flips `af`, `Exx` flips `gpr`, `Raw` and `AsmBegin..AsmEnd` poison both axes
/// to `Unknown`, and conflicting merges poison that axis to `Unknown`.
fn compute_item_main_bank(items: &[LirItem]) -> Vec<bool> {
    let mut main_bank = vec![false; items.len()];
    if items.is_empty() {
        return main_bank;
    }

    // Partition items into top-level function spans in one O(N) pass, ignoring labels inside
    // inline-assembly regions (`AsmBegin..AsmEnd`).
    let mut fn_starts: Vec<usize> = Vec::new();
    let mut cur_fn_name: Option<&str> = None;
    let mut asm_depth = 0usize;
    for (idx, it) in items.iter().enumerate() {
        match it {
            LirItem::Region(LirRegion::AsmBegin) => asm_depth += 1,
            LirItem::Region(LirRegion::AsmEnd) => asm_depth = asm_depth.saturating_sub(1),
            LirItem::Label(lbl)
                if asm_depth == 0
                    && !lbl.starts_with('.')
                    && !crate::peephole::is_intra_fn_label(lbl, cur_fn_name) =>
            {
                fn_starts.push(idx);
                cur_fn_name = Some(lbl.as_str());
            }
            _ => {}
        }
    }

    // Include any leading items before the first top-level label as an initial span so
    // label-less code fragments also start from `(Main, Main)`.
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(fn_starts.len() + 1);
    if fn_starts.first().copied().unwrap_or(items.len()) > 0 {
        spans.push((0, fn_starts.first().copied().unwrap_or(items.len())));
    }
    for (si, &start) in fn_starts.iter().enumerate() {
        let end = fn_starts.get(si + 1).copied().unwrap_or(items.len());
        spans.push((start, end));
    }

    let mut worklist: VecDeque<usize> = VecDeque::new();
    for (fn_start, fn_end) in spans {
        let len = fn_end - fn_start;
        if len == 0 {
            continue;
        }
        // Split the function span into basic blocks at every label outside `AsmBegin..AsmEnd`.
        let mut block_starts: Vec<usize> = vec![0];
        let mut local_labels: HashMap<&str, usize> = HashMap::new();
        let mut scan_asm_depth = 0usize;
        for k in 0..len {
            match &items[fn_start + k] {
                LirItem::Region(LirRegion::AsmBegin) => scan_asm_depth += 1,
                LirItem::Region(LirRegion::AsmEnd) => {
                    scan_asm_depth = scan_asm_depth.saturating_sub(1);
                }
                LirItem::Label(lbl) if scan_asm_depth == 0 => {
                    let blk_id = if k == 0 {
                        0
                    } else {
                        let id = block_starts.len();
                        block_starts.push(k);
                        id
                    };
                    local_labels.insert(lbl.as_str(), blk_id);
                }
                _ => {}
            }
        }

        let num_blocks = block_starts.len();
        let mut block_in = vec![BankState::UNREACHED; num_blocks];
        let mut in_queue = vec![false; num_blocks];
        block_in[0] = BankState::MAIN;
        in_queue[0] = true;
        worklist.clear();
        worklist.push_back(0);

        // Each axis has lattice height 2 (`Unreached < {Main, Alt} < Unknown`), so each block
        // can change at most 4 times; enforce an explicit `8 * num_blocks` safety cap.
        let max_steps = num_blocks.saturating_mul(8).max(8);
        let mut steps = 0usize;
        while let Some(b) = worklist.pop_front() {
            in_queue[b] = false;
            steps += 1;
            if steps > max_steps {
                break;
            }
            let blk_start = block_starts[b];
            let blk_end = block_starts.get(b + 1).copied().unwrap_or(len);
            let mut cur = block_in[b];
            let mut blk_asm_depth = 0usize;
            let mut falls_through = true;

            for k in blk_start..blk_end {
                let idx = fn_start + k;
                let item = &items[idx];
                match item {
                    LirItem::Region(LirRegion::AsmBegin) => {
                        blk_asm_depth += 1;
                        cur = BankState::UNKNOWN;
                        main_bank[idx] = false;
                        continue;
                    }
                    LirItem::Region(LirRegion::AsmEnd) => {
                        blk_asm_depth = blk_asm_depth.saturating_sub(1);
                        cur = BankState::UNKNOWN;
                        main_bank[idx] = false;
                        continue;
                    }
                    _ => {}
                }
                if blk_asm_depth > 0 {
                    cur = BankState::UNKNOWN;
                    main_bank[idx] = false;
                    if let LirItem::Inst(
                        LirInst::Jp { target, .. }
                        | LirInst::Jr { target, .. }
                        | LirInst::Djnz(target),
                    ) = item
                        && let Some(&tb) = local_labels.get(target.as_str())
                    {
                        let merged = block_in[tb].join(BankState::UNKNOWN);
                        if merged != block_in[tb] {
                            block_in[tb] = merged;
                            if !in_queue[tb] {
                                in_queue[tb] = true;
                                worklist.push_back(tb);
                            }
                        }
                    }
                    continue;
                }

                // Incoming bank state before executing item `idx`.
                main_bank[idx] = cur.is_main();
                if let LirItem::Inst(inst) = item {
                    let effects = inst.effects();
                    if effects.is_truly_opaque() {
                        cur = BankState::UNKNOWN;
                    } else {
                        match bank_switch_of(effects) {
                            BankSwitch::None => {}
                            BankSwitch::Af => cur.af = cur.af.flip(),
                            BankSwitch::Gpr => cur.gpr = cur.gpr.flip(),
                        }
                    }
                    match inst {
                        LirInst::Jp { cond, target } | LirInst::Jr { cond, target } => {
                            if let Some(&tb) = local_labels.get(target.as_str()) {
                                let merged = block_in[tb].join(cur);
                                if merged != block_in[tb] {
                                    block_in[tb] = merged;
                                    if !in_queue[tb] {
                                        in_queue[tb] = true;
                                        worklist.push_back(tb);
                                    }
                                }
                            }
                            if cond.is_none() {
                                falls_through = false;
                                break;
                            }
                        }
                        LirInst::Djnz(target) => {
                            if let Some(&tb) = local_labels.get(target.as_str()) {
                                let merged = block_in[tb].join(cur);
                                if merged != block_in[tb] {
                                    block_in[tb] = merged;
                                    if !in_queue[tb] {
                                        in_queue[tb] = true;
                                        worklist.push_back(tb);
                                    }
                                }
                            }
                        }
                        LirInst::Ret(None)
                        | LirInst::Reti
                        | LirInst::Retn
                        | LirInst::Halt
                        | LirInst::JpInd(_) => {
                            falls_through = false;
                            break;
                        }
                        _ => {}
                    }
                }
            }

            if falls_through && b + 1 < num_blocks {
                let nb = b + 1;
                let merged = block_in[nb].join(cur);
                if merged != block_in[nb] {
                    block_in[nb] = merged;
                    if !in_queue[nb] {
                        in_queue[nb] = true;
                        worklist.push_back(nb);
                    }
                }
            }
        }
    }

    main_bank
}

/// Precomputed metadata for a single outlinable `LirInst` inside a contiguous run,
/// avoiding repeated `LirInst` matching and heap allocations in the inner window loop (#420).
#[derive(Clone, Copy)]
struct InstMeta {
    is_imm_load: bool,
    hoist_spec: Option<(u16, u16, bool)>,
    sink_spec: Option<(u16, u16, bool)>,
    reg_mem: (u16, u16, bool, bool),
    /// `None` if stack effect is Assign/Unknown/ConditionalAdjust (disqualifies any window).
    stack_delta: Option<i32>,
    bank_switch: BankSwitch,
    is_call: bool,
    exact_id: u32,
    hoist_id: u32,
    sink_id: u32,
}

fn normalize_hoist_inst(inst: &LirInst) -> LirInst {
    match inst {
        LirInst::Ld8 { dst, .. } | LirInst::LdMem8 { dst, .. } => LirInst::Ld8 {
            dst: *dst,
            src: Op8::Imm(0),
        },
        LirInst::Ld16Imm { dst, .. } | LirInst::Ld16Mem { dst, .. } => LirInst::Ld16Imm {
            dst: *dst,
            val: SymExpr::Addr(0),
        },
        _ => inst.clone(),
    }
}

fn normalize_sink_inst(inst: &LirInst) -> LirInst {
    match inst {
        LirInst::StMem8 { src, .. }
        | LirInst::Ld8 {
            src: Op8::Reg(src), ..
        }
        | LirInst::LdInd8 {
            src: Op8::Reg(src), ..
        } => LirInst::StMem8 {
            addr: SymExpr::Addr(0),
            src: *src,
        },
        LirInst::St16Mem { src, .. } => LirInst::St16Mem {
            addr: SymExpr::Addr(0),
            src: *src,
        },
        LirInst::LdInd8 { reg, src, .. } => LirInst::LdInd8 {
            reg: *reg,
            disp: 0,
            src: if matches!(src, Op8::Imm(_)) {
                Op8::Imm(0)
            } else {
                *src
            },
        },
        _ => inst.clone(),
    }
}

/// Zero-allocation bitmask version of parameterized window key computation (#420).
/// Returns `(hoist_mask, sink_mask, key_len, key_ids, used_extended)`.
fn param_window_key_fast(
    metas: &[InstMeta],
    imm_only: bool,
) -> Option<(u16, u16, [u32; 16], bool)> {
    let w = metas.len();
    debug_assert!(w <= 16);
    let mut hoist_mask = 0u16;
    let mut hoist_cnt = 0usize;
    let mut prefix_fp = 0u16;
    let mut prefix_defs = 0u16;
    let mut hoisted_defs = 0u16;
    let mut prefix_writes_mem = false;
    let mut hoist_crosses = false;
    let mut used_extended = false;
    for (j, m) in metas.iter().enumerate() {
        let spec = if imm_only {
            if m.is_imm_load { m.hoist_spec } else { None }
        } else {
            m.hoist_spec
        };
        if let Some((dst_fp, use_fp, reads_mem)) = spec
            && (prefix_fp & dst_fp) == 0
            && (prefix_defs & use_fp) == 0
            && (hoisted_defs & dst_fp) == 0
            && (hoisted_defs & use_fp) == 0
            && (!reads_mem || !prefix_writes_mem)
        {
            if j != hoist_cnt {
                hoist_crosses = true;
            }
            if !m.is_imm_load {
                used_extended = true;
            }
            hoist_mask |= 1u16 << j;
            hoist_cnt += 1;
            hoisted_defs |= dst_fp;
        } else {
            let (uses, defs, _, writes_mem) = m.reg_mem;
            prefix_fp |= uses | defs;
            prefix_defs |= defs;
            prefix_writes_mem |= writes_mem;
        }
    }
    if !hoist_crosses && (imm_only || hoist_cnt < 2) {
        hoist_mask = 0;
        hoist_cnt = 0;
    }

    let mut sink_mask = 0u16;
    let mut sink_cnt = 0usize;
    let mut sink_crosses = false;
    if !imm_only {
        let mut suffix_fp = 0u16;
        let mut suffix_defs = 0u16;
        let mut sunk_uses = 0u16;
        let mut sunk_defs = 0u16;
        let mut suffix_touches_mem = false;
        for (j, m) in metas.iter().enumerate().rev() {
            if (hoist_mask & (1u16 << j)) != 0 {
                continue;
            }
            if let Some((dst_fp, use_fp, writes_mem)) = m.sink_spec
                && (!writes_mem || !suffix_touches_mem)
                && (suffix_defs & use_fp) == 0
                && (suffix_fp & dst_fp) == 0
                && (sunk_uses & dst_fp) == 0
                && (sunk_defs & dst_fp) == 0
                && (sunk_defs & use_fp) == 0
            {
                if j + 1 + sink_cnt != w {
                    sink_crosses = true;
                }
                sink_mask |= 1u16 << j;
                sink_cnt += 1;
                sunk_uses |= use_fp;
                sunk_defs |= dst_fp;
            } else {
                let (uses, defs, reads_mem, writes_mem) = m.reg_mem;
                suffix_fp |= uses | defs;
                suffix_defs |= defs;
                suffix_touches_mem |= reads_mem || writes_mem;
            }
        }
        if !sink_crosses && sink_cnt < 2 {
            sink_mask = 0;
            sink_cnt = 0;
        }
        if sink_cnt > 0 {
            used_extended = true;
        }
    }

    if (hoist_cnt == 0 && sink_cnt == 0) || w - hoist_cnt - sink_cnt < 2 {
        return None;
    }
    let mut key = [0u32; 16];
    for (j, m) in metas.iter().enumerate() {
        let bit = 1u16 << j;
        key[j] = if (hoist_mask & bit) != 0 {
            m.hoist_id
        } else if (sink_mask & bit) != 0 {
            m.sink_id
        } else {
            m.exact_id
        };
    }
    Some((hoist_mask, sink_mask, key, used_extended))
}

fn mask_to_offsets(mask: u16, len: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(mask.count_ones() as usize);
    for j in 0..len {
        if (mask & (1u16 << j)) != 0 {
            out.push(j);
        }
    }
    out
}

#[cfg(test)]
fn param_window_key(slice: &[LirInst]) -> Option<(Vec<usize>, Vec<usize>, Vec<LirInst>)> {
    param_window_key_mode(slice, false).map(|(h, s, k, _)| (h, s, k))
}

#[cfg(test)]
type ParamWindowKey = (Vec<usize>, Vec<usize>, Vec<LirInst>, bool);

#[cfg(test)]
fn param_window_key_mode(slice: &[LirInst], imm_only: bool) -> Option<ParamWindowKey> {
    let mut hoist: Vec<usize> = Vec::new();
    let mut prefix_fp = 0u16;
    let mut prefix_defs = 0u16;
    let mut hoisted_defs = 0u16;
    let mut prefix_writes_mem = false;
    let mut hoist_crosses = false;
    let mut used_extended = false;
    for (j, inst) in slice.iter().enumerate() {
        let is_imm_load = matches!(
            inst,
            LirInst::Ld8 {
                src: Op8::Imm(_),
                ..
            } | LirInst::Ld16Imm { .. }
        );
        let spec = if imm_only {
            if is_imm_load {
                hoistable_load_spec(inst)
            } else {
                None
            }
        } else {
            hoistable_load_spec(inst)
        };
        if let Some((dst_fp, use_fp, reads_mem)) = spec
            && (prefix_fp & dst_fp) == 0
            && (prefix_defs & use_fp) == 0
            && (hoisted_defs & dst_fp) == 0
            && (hoisted_defs & use_fp) == 0
            && (!reads_mem || !prefix_writes_mem)
        {
            if j != hoist.len() {
                hoist_crosses = true;
            }
            if !is_imm_load {
                used_extended = true;
            }
            hoist.push(j);
            hoisted_defs |= dst_fp;
        } else {
            let (uses, defs, _, writes_mem) = inst_reg_mem_info(inst);
            prefix_fp |= uses | defs;
            prefix_defs |= defs;
            prefix_writes_mem |= writes_mem;
        }
    }
    // Keep a multi-load prefix (`hoist.len() >= 2`) in extended mode so that when an earlier
    // load is invariant across sites and a later load varies, invariant pruning can fold the
    // earlier load back into the helper body and hoist only the varying load past it (#134).
    if !hoist_crosses && (imm_only || hoist.len() < 2) {
        hoist.clear();
    }

    let mut sink: Vec<usize> = Vec::new();
    let mut sink_crosses = false;
    if !imm_only {
        let mut suffix_fp = 0u16;
        let mut suffix_defs = 0u16;
        let mut sunk_uses = 0u16;
        let mut sunk_defs = 0u16;
        let mut suffix_touches_mem = false;
        for (j, inst) in slice.iter().enumerate().rev() {
            if hoist.contains(&j) {
                continue;
            }
            if let Some((dst_fp, use_fp, writes_mem)) = sinkable_store_spec(inst)
                && (!writes_mem || !suffix_touches_mem)
                && (suffix_defs & use_fp) == 0
                && (suffix_fp & dst_fp) == 0
                && (sunk_uses & dst_fp) == 0
                && (sunk_defs & dst_fp) == 0
                && (sunk_defs & use_fp) == 0
            {
                if j + 1 + sink.len() != slice.len() {
                    sink_crosses = true;
                }
                sink.push(j);
                sunk_uses |= use_fp;
                sunk_defs |= dst_fp;
            } else {
                let (uses, defs, reads_mem, writes_mem) = inst_reg_mem_info(inst);
                suffix_fp |= uses | defs;
                suffix_defs |= defs;
                suffix_touches_mem |= reads_mem || writes_mem;
            }
        }
        sink.reverse();
        if !sink_crosses && sink.len() < 2 {
            sink.clear();
        }
        if !sink.is_empty() {
            used_extended = true;
        }
    }

    if (hoist.is_empty() && sink.is_empty()) || slice.len() - hoist.len() - sink.len() < 2 {
        return None;
    }
    let key = slice
        .iter()
        .enumerate()
        .map(|(j, inst)| {
            if hoist.contains(&j) {
                match inst {
                    LirInst::Ld8 { dst, .. } | LirInst::LdMem8 { dst, .. } => LirInst::Ld8 {
                        dst: *dst,
                        src: Op8::Imm(0),
                    },
                    LirInst::Ld16Imm { dst, .. } | LirInst::Ld16Mem { dst, .. } => {
                        LirInst::Ld16Imm {
                            dst: *dst,
                            val: SymExpr::Addr(0),
                        }
                    }
                    _ => inst.clone(),
                }
            } else if sink.contains(&j) {
                match inst {
                    LirInst::StMem8 { src, .. }
                    | LirInst::Ld8 {
                        src: Op8::Reg(src), ..
                    } => LirInst::StMem8 {
                        addr: SymExpr::Addr(0),
                        src: *src,
                    },
                    LirInst::St16Mem { src, .. } => LirInst::St16Mem {
                        addr: SymExpr::Addr(0),
                        src: *src,
                    },
                    LirInst::LdInd8 {
                        src: Op8::Reg(src), ..
                    } => LirInst::StMem8 {
                        addr: SymExpr::Addr(0),
                        src: *src,
                    },
                    LirInst::LdInd8 { reg, src, .. } => LirInst::LdInd8 {
                        reg: *reg,
                        disp: 0,
                        src: if matches!(src, Op8::Imm(_)) {
                            Op8::Imm(0)
                        } else {
                            *src
                        },
                    },
                    _ => inst.clone(),
                }
            } else {
                inst.clone()
            }
        })
        .collect();
    Some((hoist, sink, key, used_extended))
}

/// Per-BB outgoing edge list (at most 2 edges: fallthrough + branch target).
#[derive(Clone, Copy, Default)]
struct BbSuccs {
    targets: [usize; 2],
    len: u8,
}

impl BbSuccs {
    #[inline]
    fn push(&mut self, bb: usize) {
        self.targets[usize::from(self.len)] = bb;
        self.len += 1;
    }

    #[inline]
    fn as_slice(&self) -> &[usize] {
        &self.targets[..usize::from(self.len)]
    }
}

/// Per-function BB-level CFG layout for loop and event-loop analysis.
struct FnCfg {
    bb_starts: Vec<usize>,
    fn_end: usize,
    bb_succs: Vec<BbSuccs>,
}

impl FnCfg {
    #[inline]
    fn bb_range(&self, b: usize) -> std::ops::Range<usize> {
        let start = self.bb_starts[b];
        let end = self.bb_starts.get(b + 1).copied().unwrap_or(self.fn_end);
        start..end
    }
}

/// A natural loop within a single function, merging all back edges to the same header BB.
struct FnLoop {
    header_bb: usize,
    latch_bbs: Vec<usize>,
    body_bbs: HashSet<usize>,
}

#[inline]
fn chk_intersect(mut b1: usize, mut b2: usize, idom: &[usize]) -> usize {
    while b1 != b2 {
        while b1 > b2 {
            b1 = idom[b1];
        }
        while b2 > b1 {
            b2 = idom[b2];
        }
    }
    b1
}

#[inline]
fn dominates(hr: usize, mut lr: usize, idom: &[usize]) -> bool {
    while lr > hr {
        lr = idom[lr];
    }
    lr == hr
}

fn is_main_event_loop(
    items: &[LirItem],
    lp: &FnLoop,
    loops: &[FnLoop],
    cfg: &FnCfg,
    name_to_fn: &HashMap<String, usize>,
) -> bool {
    // Match the MIR policy: only the outer scheduling loop is exempt. Inner
    // computation loops remain hot, even if they call external routines.
    if loops.iter().any(|other| {
        other.body_bbs.len() > lp.body_bbs.len() && lp.body_bbs.is_subset(&other.body_bbs)
    }) {
        return false;
    }
    let has_exit = lp.body_bbs.iter().any(|&b| {
        cfg.bb_succs[b]
            .as_slice()
            .iter()
            .any(|n| !lp.body_bbs.contains(n))
    });
    // A counted/conditional latch is a computation loop, not a scheduler.
    if lp.latch_bbs.iter().any(|&b| {
        cfg.bb_succs[b]
            .as_slice()
            .iter()
            .any(|n| !lp.body_bbs.contains(n))
    }) {
        return false;
    }
    // Likewise for a loop with an exit test at its header. Stop at calls so
    // a later event/scene dispatch condition is not mistaken for a trip test.
    let mut b = lp.header_bb;
    let mut visited = HashSet::new();
    while visited.insert(b) {
        if items[cfg.bb_range(b)]
            .iter()
            .any(|it| matches!(it, LirItem::Inst(LirInst::Call { .. } | LirInst::JpInd(_))))
        {
            break;
        }
        let succs = cfg.bb_succs[b].as_slice();
        if succs.iter().any(|n| !lp.body_bbs.contains(n)) {
            return false;
        }
        if succs.len() != 1 {
            break;
        }
        b = succs[0];
    }
    if !has_exit {
        return true;
    }
    lp.body_bbs.iter().any(|&b| {
        items[cfg.bb_range(b)].iter().any(|it| {
            matches!(
                it,
                LirItem::Inst(LirInst::Call { target, .. })
                    if !name_to_fn.contains_key(target.as_str()) || target.contains("_disp_")
            )
        })
    })
}

/// Static hotness facts used to keep outlining and tail sharing off hot paths.
struct Hotness {
    /// Item lies inside an intra-function natural computation loop.
    in_loop: Vec<bool>,
    /// Owning function index of each item (`None` before the first function label).
    item_fn: Vec<Option<usize>>,
    /// Function names indexed by function id.
    fn_names: Vec<String>,
    /// Map from top-level function label to function id (last occurrence if duplicated).
    name_to_fn: HashMap<String, usize>,
    /// Function is reachable from a call/tail-jump inside some loop.
    loop_hot: Vec<bool>,
}

impl Hotness {
    fn is_hot(&self, idx: usize) -> bool {
        self.in_loop[idx] || self.item_fn[idx].is_some_and(|fid| self.loop_hot[fid])
    }
    fn is_protected(&self, idx: usize, hot_fns: &HashSet<String>) -> bool {
        self.item_fn[idx].is_some_and(|fid| is_protected_fn_label(&self.fn_names[fid], hot_fns))
    }
}

/// Identifies natural loops within a single function span `[fn_start, fn_end)` in $O(B_{fn})$
/// using a per-function BB CFG and Cooper-Harvey-Kennedy dominators, marking loop items `true`
/// in `in_loop`.
fn analyze_single_fn_loops(
    items: &[LirItem],
    fn_start: usize,
    fn_end: usize,
    fn_name: &str,
    name_to_fn: &HashMap<String, usize>,
    in_loop: &mut [bool],
) {
    let fn_len = fn_end.saturating_sub(fn_start);
    if fn_len == 0 {
        return;
    }

    let mut bb_starts: Vec<usize> = Vec::new();
    let mut item_to_bb: Vec<usize> = vec![0; fn_len];
    let mut label_pos: HashMap<&str, usize> = HashMap::new();
    let mut prev_splits_bb = true;
    for (k, it) in items[fn_start..fn_end].iter().enumerate() {
        let idx = fn_start + k;
        let is_label = matches!(it, LirItem::Label(_));
        if prev_splits_bb || is_label {
            bb_starts.push(idx);
        }
        item_to_bb[k] = bb_starts.len() - 1;
        if let LirItem::Label(l) = it {
            label_pos.insert(l.as_str(), idx);
        }
        prev_splits_bb = matches!(
            it,
            LirItem::Inst(
                LirInst::Jp { .. }
                    | LirInst::Jr { .. }
                    | LirInst::Djnz(_)
                    | LirInst::Ret(None)
                    | LirInst::Reti
                    | LirInst::Retn
                    | LirInst::Halt
                    | LirInst::JpInd(_)
            )
        );
    }

    let n_bbs = bb_starts.len();
    let mut bb_succs: Vec<BbSuccs> = vec![BbSuccs::default(); n_bbs];
    let mut bb_preds: Vec<Vec<usize>> = vec![Vec::new(); n_bbs];
    let mut has_any_branch = false;
    for b in 0..n_bbs {
        let bb_end = bb_starts.get(b + 1).copied().unwrap_or(fn_end);
        let last = bb_end - 1;
        let falls_through = !matches!(
            &items[last],
            LirItem::Inst(
                LirInst::Ret(None)
                    | LirInst::Reti
                    | LirInst::Retn
                    | LirInst::Halt
                    | LirInst::Jp { cond: None, .. }
                    | LirInst::Jr { cond: None, .. }
                    | LirInst::JpInd(_)
            )
        );
        if falls_through && b + 1 < n_bbs {
            bb_succs[b].push(b + 1);
            bb_preds[b + 1].push(b);
        }
        if let LirItem::Inst(
            LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target),
        ) = &items[last]
        {
            has_any_branch = true;
            if let Some(&t) = label_pos.get(target.as_str()) {
                let tb = item_to_bb[t - fn_start];
                bb_succs[b].push(tb);
                bb_preds[tb].push(b);
            }
        }
    }
    if !has_any_branch {
        return;
    }

    // Iterative postorder DFS from entry BB 0 to compute RPO without stack-overflow risk.
    const UNDEF: usize = usize::MAX;
    let mut visited = vec![false; n_bbs];
    let mut postorder: Vec<usize> = Vec::with_capacity(n_bbs);
    let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
    visited[0] = true;
    dfs_stack.push((0, 0));
    while let Some((u, si)) = dfs_stack.last_mut() {
        let u = *u;
        let succs = bb_succs[u].as_slice();
        if *si < succs.len() {
            let v = succs[*si];
            *si += 1;
            if !visited[v] {
                visited[v] = true;
                dfs_stack.push((v, 0));
            }
        } else {
            dfs_stack.pop();
            postorder.push(u);
        }
    }
    postorder.reverse();
    let rpo = postorder;
    let n_reach = rpo.len();
    let mut rpo_num = vec![UNDEF; n_bbs];
    for (pos, &bb) in rpo.iter().enumerate() {
        rpo_num[bb] = pos;
    }

    // Cooper-Harvey-Kennedy dominator tree indexed by RPO number, with explicit iteration cap.
    let mut idom = vec![UNDEF; n_reach];
    idom[0] = 0;
    let mut changed = true;
    let mut iters = 0usize;
    let max_iters = (n_bbs * 4).max(32);
    while changed && iters < max_iters {
        changed = false;
        iters += 1;
        for (r, &b) in rpo.iter().enumerate().skip(1) {
            let mut new_idom = UNDEF;
            for &p in &bb_preds[b] {
                let pr = rpo_num[p];
                if pr == UNDEF || idom[pr] == UNDEF {
                    continue;
                }
                new_idom = if new_idom == UNDEF {
                    pr
                } else {
                    chk_intersect(pr, new_idom, &idom)
                };
            }
            if new_idom != UNDEF && idom[r] != new_idom {
                idom[r] = new_idom;
                changed = true;
            }
        }
    }

    let collect_body = |hb: usize,
                        lb: usize,
                        in_reach: &dyn Fn(usize) -> bool,
                        work: &mut Vec<usize>|
     -> HashSet<usize> {
        let mut body_bbs = HashSet::from([hb, lb]);
        work.clear();
        work.push(lb);
        while let Some(cur) = work.pop() {
            if cur == hb {
                continue;
            }
            for &p in &bb_preds[cur] {
                if in_reach(p) && body_bbs.insert(p) {
                    work.push(p);
                }
            }
        }
        body_bbs
    };

    let mut loops: Vec<FnLoop> = Vec::new();
    let mut in_cmp_ovf_stub = false;
    let mut work: Vec<usize> = Vec::new();
    for (k, it) in items[fn_start..fn_end].iter().enumerate() {
        let idx = fn_start + k;
        match it {
            LirItem::Label(l) => {
                in_cmp_ovf_stub = l.contains("_cmp_ovf_");
            }
            LirItem::Comment(_) | LirItem::Blank => {}
            LirItem::Inst(
                inst @ (LirInst::Jp { target, .. }
                | LirInst::Jr { target, .. }
                | LirInst::Djnz(target)),
            ) => {
                if in_cmp_ovf_stub {
                    continue;
                }
                if let Some(&header) = label_pos.get(target.as_str()) {
                    let lb = item_to_bb[k];
                    let hb = item_to_bb[header - fn_start];
                    let lr = rpo_num[lb];
                    let body_bbs = if lr != UNDEF {
                        // Reachable back edge: `hb` dominates `lb` iff `hb` is reachable and
                        // lies on `lb`'s dominator chain. Walking `bb_preds` backward within
                        // entry-reachable blocks is bit-exact equivalent to `reachable_from_hb`.
                        let hr = rpo_num[hb];
                        if hr == UNDEF || !dominates(hr, lr, &idom) {
                            continue;
                        }
                        collect_body(hb, lb, &|p| rpo_num[p] != UNDEF, &mut work)
                    } else {
                        // Unreachable (dead) loop: per-function BB reachability from `hb`.
                        if rpo_num[hb] != UNDEF {
                            continue;
                        }
                        let mut reach_hb = vec![false; n_bbs];
                        work.clear();
                        reach_hb[hb] = true;
                        work.push(hb);
                        while let Some(cur) = work.pop() {
                            for &s in bb_succs[cur].as_slice() {
                                if !reach_hb[s] {
                                    reach_hb[s] = true;
                                    work.push(s);
                                }
                            }
                        }
                        if !reach_hb[lb] {
                            continue;
                        }
                        collect_body(hb, lb, &|p| reach_hb[p], &mut work)
                    };
                    if let Some(lp) = loops.iter_mut().find(|lp| lp.header_bb == hb) {
                        lp.body_bbs.extend(body_bbs);
                        lp.latch_bbs.push(lb);
                    } else {
                        loops.push(FnLoop {
                            header_bb: hb,
                            latch_bbs: vec![lb],
                            body_bbs,
                        });
                    }
                } else if matches!(inst, LirInst::Djnz(_)) {
                    in_loop[idx] = true;
                }
            }
            _ => {
                in_cmp_ovf_stub = false;
            }
        }
    }

    let cfg = FnCfg {
        bb_starts,
        fn_end,
        bb_succs,
    };
    let is_main = matches!(fn_name, "main" | "_main");
    for lp in &loops {
        if is_main && is_main_event_loop(items, lp, &loops, &cfg, name_to_fn) {
            continue;
        }
        for &b in &lp.body_bbs {
            in_loop[cfg.bb_range(b)].fill(true);
        }
    }
}

/// Clears and recomputes `in_loop[fn_start..fn_end]` for a single modified function.
fn reanalyze_single_fn_loops(
    items: &[LirItem],
    fn_start: usize,
    fn_end: usize,
    fn_name: &str,
    name_to_fn: &HashMap<String, usize>,
    in_loop: &mut [bool],
) {
    in_loop[fn_start..fn_end].fill(false);
    analyze_single_fn_loops(items, fn_start, fn_end, fn_name, name_to_fn, in_loop);
}

/// Recomputes transitive `loop_hot` flags from `items` and `in_loop` via an $O(N + F)$
/// intra-module call-graph BFS without rebuilding per-function CFGs or dominators.
fn recompute_loop_hot(
    items: &[LirItem],
    in_loop: &[bool],
    item_fn: &[Option<usize>],
    fn_names: &[String],
    name_to_fn: &HashMap<String, usize>,
) -> Vec<bool> {
    let mut callees: Vec<Vec<usize>> = vec![Vec::new(); fn_names.len()];
    let mut loop_hot = vec![false; fn_names.len()];
    for (idx, it) in items.iter().enumerate() {
        let Some(caller_fid) = item_fn[idx] else {
            continue;
        };
        if let LirItem::Inst(LirInst::Call { target, .. } | LirInst::Jp { target, .. }) = it
            && let Some(&callee_fid) = name_to_fn.get(target.as_str())
        {
            if callee_fid != caller_fid {
                callees[caller_fid].push(callee_fid);
            }
            if in_loop[idx] {
                loop_hot[callee_fid] = true;
            }
        }
    }
    for (fid, name) in fn_names.iter().enumerate() {
        if let Some(base_name) = name.strip_suffix("__ix")
            && let Some(&base_fid) = name_to_fn.get(base_name)
            && base_fid != fid
        {
            callees[base_fid].push(fid);
        }
    }
    let mut queue: VecDeque<usize> = loop_hot
        .iter()
        .enumerate()
        .filter_map(|(fid, &hot)| hot.then_some(fid))
        .collect();
    while let Some(u) = queue.pop_front() {
        for &v in &callees[u] {
            if !loop_hot[v] {
                loop_hot[v] = true;
                queue.push_back(v);
            }
        }
    }
    loop_hot
}

fn analyze_hotness(items: &[LirItem]) -> Hotness {
    // Identify intra-function natural loops (independent of textual branch direction) and
    // build an intra-module LIR call graph across functions so `loop_hot` propagates
    // transitively along `call` / `jp` tail-call edges to callees reachable from any loop.
    // Exception (#39): outer main scheduling loops do not seed hotness. Header/latch-tested
    // computation loops still do, including those containing external I/O/HAL calls.
    let mut in_loop = vec![false; items.len()];
    let mut item_fn: Vec<Option<usize>> = vec![None; items.len()];
    let mut fn_names: Vec<String> = Vec::new();
    let mut fn_entries: Vec<usize> = Vec::new();
    let mut name_to_fn: HashMap<String, usize> = HashMap::new();
    {
        let mut cur_fn_name: Option<&str> = None;
        let mut cur_fn_id: Option<usize> = None;
        for (idx, it) in items.iter().enumerate() {
            if let LirItem::Label(l) = it
                && !crate::peephole::is_intra_fn_label(l, cur_fn_name)
                && !l.starts_with("__aun_out_")
            {
                let fid = fn_names.len();
                fn_names.push(l.clone());
                fn_entries.push(idx);
                name_to_fn.insert(l.clone(), fid);
                cur_fn_name = Some(l.as_str());
                cur_fn_id = Some(fid);
            }
            item_fn[idx] = cur_fn_id;
        }
    }
    for (fid, fn_name) in fn_names.iter().enumerate() {
        let fn_start = fn_entries[fid];
        let fn_end = fn_entries.get(fid + 1).copied().unwrap_or(items.len());
        analyze_single_fn_loops(items, fn_start, fn_end, fn_name, &name_to_fn, &mut in_loop);
    }
    let loop_hot = recompute_loop_hot(items, &in_loop, &item_fn, &fn_names, &name_to_fn);
    Hotness {
        in_loop,
        item_fn,
        fn_names,
        name_to_fn,
        loop_hot,
    }
}

/// Outlines profitable repeated LIR instruction sequences into `__aun_out_<n>` helpers
/// and returns the number of helper routines generated.
pub fn outline_lir(items: &mut Vec<LirItem>) -> usize {
    outline_lir_with_forbidden_calls(items, &HashSet::new())
}

/// Like `outline_lir`, while never outlining or tail-collapsing `Call`s in `forbidden_calls`
/// (such as SDCC `--sdcccall(1)` `in stack` externs whose callee cleans up caller stack args).
pub fn outline_lir_with_forbidden_calls(
    items: &mut Vec<LirItem>,
    forbidden_calls: &HashSet<String>,
) -> usize {
    outline_lir_with_options(items, forbidden_calls, "__aun_out_")
}

/// Like `outline_lir_with_forbidden_calls`, allowing callers to namespace helper labels
/// (e.g. `"__aun_out_ovl{blob_id}_"` for HSM overlay blobs). Note: `helper_prefix` MUST start
/// with `"__aun_out_"` so outlined-helper detection and stack-depth checks apply uniformly.
pub fn outline_lir_with_options(
    items: &mut Vec<LirItem>,
    forbidden_calls: &HashSet<String>,
    helper_prefix: &str,
) -> usize {
    outline_lir_with_options_and_annots(items, forbidden_calls, helper_prefix, None)
}

/// Like `outline_lir_with_options`, keeping an index-aligned `superopt::Annot` table
/// synchronized with `items`.
pub fn outline_lir_with_options_and_annots(
    items: &mut Vec<LirItem>,
    forbidden_calls: &HashSet<String>,
    helper_prefix: &str,
    annots: Option<&mut Vec<crate::superopt::Annot>>,
) -> usize {
    outline_lir_with_goal_and_annots(
        items,
        forbidden_calls,
        helper_prefix,
        annots,
        false,
        &HashSet::new(),
    )
}

pub(super) fn is_protected_fn_label(name: &str, hot_fns: &HashSet<String>) -> bool {
    hot_fns.contains(name) || name.starts_with("__aun_bcd_") || name.starts_with("___aun_bcd_")
}

/// Outlines repeated LIR sequences respecting `program.opt_goal`, per-function
/// `[opt] speed` / `#[hot]` / `#[inline(always)]` / `#[budget(...)]` protection, and BCD
/// runtime helpers (#308, #564, #582, #648, #894).
pub fn outline_lir_for_program(
    program: &aun_ir::IrProgram,
    items: &mut Vec<LirItem>,
    forbidden_calls: &HashSet<String>,
    helper_prefix: &str,
    annots: Option<&mut Vec<crate::superopt::Annot>>,
) -> usize {
    outline_lir_for_program_with_catalog(
        program,
        items,
        forbidden_calls,
        helper_prefix,
        &[],
        annots,
    )
}

/// Like [`outline_lir_for_program`], also allowing sequences that match an already-emitted
/// helper in `external_catalog` (Resident, ancestor overlay, or same-state primary blob) to
/// emit `call <ext.sym>` at 0 B helper body cost (#853).
pub fn outline_lir_for_program_with_catalog(
    program: &aun_ir::IrProgram,
    items: &mut Vec<LirItem>,
    forbidden_calls: &HashSet<String>,
    helper_prefix: &str,
    external_catalog: &[ExternalOutliner],
    mut annots: Option<&mut Vec<crate::superopt::Annot>>,
) -> usize {
    let size_mode = program.opt_goal == aun_ir::OptGoal::Size;
    let mut protected_fns: HashSet<String> = HashSet::new();
    for f in &program.functions {
        if f.is_hot
            || f.inline_hint == aun_ir::InlineHint::Always
            || f.opt_goal == Some(aun_ir::OptGoal::Speed)
            || f.cycle_budget.is_some()
        {
            protected_fns.insert(f.name.clone());
            let zsym = crate::codegen::z80_sym(&f.name);
            protected_fns.insert(format!("_{zsym}"));
            protected_fns.insert(zsym);
            if let Some(exp) = &f.export_name {
                protected_fns.insert(exp.clone());
                protected_fns.insert(format!("_{exp}"));
            }
        }
    }
    let mut created = 0usize;
    if size_mode {
        created += catalog::deduplicate_sldi_loops(
            items,
            &protected_fns,
            helper_prefix,
            annots.as_deref_mut(),
        );
        created += inline_args::outline_inline_arg_calls(
            items,
            forbidden_calls,
            &protected_fns,
            helper_prefix,
            annots.as_deref_mut(),
        );
    }
    created
        + outline_lir_with_goal_and_annots_and_catalog(
            items,
            forbidden_calls,
            helper_prefix,
            external_catalog,
            annots,
            size_mode,
            &protected_fns,
        )
}

pub fn outline_lir_with_goal_and_annots(
    items: &mut Vec<LirItem>,
    forbidden_calls: &HashSet<String>,
    helper_prefix: &str,
    annots: Option<&mut Vec<crate::superopt::Annot>>,
    size_mode: bool,
    hot_fns: &HashSet<String>,
) -> usize {
    outline_lir_with_goal_and_annots_and_catalog(
        items,
        forbidden_calls,
        helper_prefix,
        &[],
        annots,
        size_mode,
        hot_fns,
    )
}

fn outline_lir_with_goal_and_annots_and_catalog(
    items: &mut Vec<LirItem>,
    forbidden_calls: &HashSet<String>,
    helper_prefix: &str,
    external_catalog: &[ExternalOutliner],
    mut annots: Option<&mut Vec<crate::superopt::Annot>>,
    size_mode: bool,
    hot_fns: &HashSet<String>,
) -> usize {
    if let Some(a) = annots.as_deref_mut() {
        a.resize(items.len(), crate::superopt::Annot::default());
    }
    debug_assert!(helper_prefix.starts_with("__aun_out_"));
    const MIN_LEN: usize = 2;
    const MAX_LEN: usize = 16;
    const MAX_ITERS: usize = 128;

    let _t_out = aun_ir::timings::phase_detail("z80::outliner::main", || {
        format!("{} items, size_mode={size_mode}", items.len())
    });
    let mut helpers: Vec<LirItem> = Vec::new();
    let mut helper_id = 0usize;
    let mut hot = analyze_hotness(items);
    let mut item_main_bank = compute_item_main_bank(items);

    for _ in 0..MAX_ITERS {
        let is_eligible = |i: usize| -> bool {
            if hot.is_protected(i, hot_fns) {
                return false;
            }
            if size_mode {
                !hot.in_loop[i]
            } else {
                !hot.is_hot(i)
            }
        };

        // Intern distinct `LirInst`s once per iteration so window keys are stack `[u32; 16]`
        // arrays with zero per-window `Vec`/`String` allocations (#420).
        let mut intern_map: HashMap<LirInst, u32> = HashMap::new();
        let mut intern_id = |inst: LirInst| -> u32 {
            if let Some(&id) = intern_map.get(&inst) {
                id
            } else {
                let id = intern_map.len() as u32;
                intern_map.insert(inst, id);
                id
            }
        };

        // Partition eligible `items` into contiguous runs of outlinable `LirItem::Inst` elements.
        let mut runs: Vec<(usize, Vec<InstMeta>)> = Vec::new();
        let mut idx = 0usize;
        let mut in_inline_asm = false;
        while idx < items.len() {
            if matches!(&items[idx], LirItem::Comment(_) | LirItem::Region(_)) {
                if items[idx] == LirItem::Region(LirRegion::AsmBegin) {
                    in_inline_asm = true;
                } else if items[idx] == LirItem::Region(LirRegion::AsmEnd) {
                    in_inline_asm = false;
                }
                idx += 1;
            } else if !in_inline_asm
                && is_eligible(idx)
                && let LirItem::Inst(inst) = &items[idx]
                && is_outlinable(inst, forbidden_calls)
            {
                let start = idx;
                let mut metas: Vec<InstMeta> = Vec::new();
                while idx < items.len()
                    && is_eligible(idx)
                    && let LirItem::Inst(i2) = &items[idx]
                    && is_outlinable(i2, forbidden_calls)
                {
                    let effects = i2.effects();
                    let stack_delta = if effects.flow != ControlFlow::Next {
                        Some(0)
                    } else {
                        match effects.stack {
                            StackEffect::Adjust(d) => Some(-i32::from(d)),
                            StackEffect::Assign
                            | StackEffect::Unknown
                            | StackEffect::ConditionalAdjust(_) => None,
                        }
                    };
                    let hoist_spec = hoistable_load_spec(i2);
                    let sink_spec = sinkable_store_spec(i2);
                    let exact_id = intern_id(i2.clone());
                    let hoist_id = if hoist_spec.is_some() {
                        intern_id(normalize_hoist_inst(i2))
                    } else {
                        exact_id
                    };
                    let sink_id = if sink_spec.is_some() {
                        intern_id(normalize_sink_inst(i2))
                    } else {
                        exact_id
                    };
                    metas.push(InstMeta {
                        is_imm_load: matches!(
                            i2,
                            LirInst::Ld8 {
                                src: Op8::Imm(_),
                                ..
                            } | LirInst::Ld16Imm { .. }
                        ),
                        hoist_spec,
                        sink_spec,
                        reg_mem: inst_reg_mem_info(i2),
                        stack_delta,
                        bank_switch: bank_switch_of(effects),
                        is_call: matches!(i2, LirInst::Call { .. }),
                        exact_id,
                        hoist_id,
                        sink_id,
                    });
                    idx += 1;
                }
                if metas.len() >= MIN_LEN {
                    runs.push((start, metas));
                }
            } else {
                idx += 1;
            }
        }

        if runs.is_empty() {
            break;
        }

        // Count non-overlapping occurrences of each sub-slice of length `MIN_LEN..=MAX_LEN`.
        // Keys are `(len as u8, [u32; 16])` (stack-allocated, zero heap cloning per window).
        type WinKey = (u8, [u32; 16]);
        let mut occs: HashMap<WinKey, Vec<usize>> = HashMap::new();
        // Parameterized windows: normalized key -> (hoist_mask, sink_mask, positions).
        let mut pocc: HashMap<WinKey, (u16, u16, Vec<usize>)> = HashMap::new();
        for (run_start, run_metas) in &runs {
            let rlen = run_metas.len();
            for off in 0..rlen {
                let max_w = MAX_LEN.min(rlen - off);
                if max_w < MIN_LEN {
                    break;
                }
                let item_pos = *run_start + off;
                let in_main_bank = item_main_bank[item_pos];
                let mut depth: i32 = 0;
                let mut af_parity = false;
                let mut gpr_parity = false;
                let mut has_switch = false;
                let mut exact_key = [0u32; 16];
                for w in 1..=max_w {
                    let m = run_metas[off + w - 1];
                    let Some(delta) = m.stack_delta else {
                        break;
                    };
                    depth += delta;
                    if depth < 0 {
                        break;
                    }
                    match m.bank_switch {
                        BankSwitch::None => {}
                        BankSwitch::Af => {
                            af_parity = !af_parity;
                            has_switch = true;
                        }
                        BankSwitch::Gpr => {
                            gpr_parity = !gpr_parity;
                            has_switch = true;
                        }
                    }
                    if m.is_call && (af_parity || gpr_parity) {
                        break;
                    }
                    exact_key[w - 1] = m.exact_id;
                    if w < MIN_LEN || depth != 0 || af_parity || gpr_parity {
                        continue;
                    }
                    if has_switch && !in_main_bank {
                        break;
                    }
                    let entry = occs.entry((w as u8, exact_key)).or_default();
                    if entry.last().is_none_or(|&prev| prev + w <= item_pos) {
                        entry.push(item_pos);
                    }
                    let win_metas = &run_metas[off..(off + w)];
                    if let Some((hoist_m, sink_m, key, used_extended)) =
                        param_window_key_fast(win_metas, false)
                    {
                        let entry = pocc
                            .entry((w as u8, key))
                            .or_insert_with(|| (hoist_m, sink_m, Vec::new()));
                        if entry.2.last().is_none_or(|&prev| prev + w <= item_pos) {
                            entry.2.push(item_pos);
                        }
                        if used_extended
                            && let Some((hoist_imm, sink_imm, key_imm, _)) =
                                param_window_key_fast(win_metas, true)
                        {
                            let entry = pocc
                                .entry((w as u8, key_imm))
                                .or_insert_with(|| (hoist_imm, sink_imm, Vec::new()));
                            if entry.2.last().is_none_or(|&prev| prev + w <= item_pos) {
                                entry.2.push(item_pos);
                            }
                        }
                    }
                }
            }
        }

        struct BestCand {
            savings: isize,
            seq_bytes: usize,
            positions: Vec<usize>,
            /// Window length in `items` at each position.
            len: usize,
            /// Window offsets that stay before the call (hoisted loads).
            hoist: Vec<usize>,
            /// Window offsets that stay after the call (sunk stores).
            sink: Vec<usize>,
            /// Helper body (the window minus `hoist` and `sink`).
            seq: Vec<LirInst>,
            /// Existing ancestor/primary helper symbol to reuse at 0 B body cost (#853).
            reuse_sym: Option<String>,
        }
        let mut best: Option<BestCand> = None;

        // #853: Evaluate matches against already-emitted ancestor / same-state-primary
        // outliner helpers first (0 B helper body cost, profitable even for 1 site).
        for ext in external_catalog {
            let len = ext.seq.len();
            if !(MIN_LEN..=MAX_LEN).contains(&len) {
                continue;
            }
            let mut key = [0u32; 16];
            let mut all_present = true;
            for (k, inst) in ext.seq.iter().enumerate() {
                if let Some(&id) = intern_map.get(inst) {
                    key[k] = id;
                } else {
                    all_present = false;
                    break;
                }
            }
            if !all_present {
                continue;
            }
            let Some(positions) = occs.get(&(len as u8, key)) else {
                continue;
            };
            let ext_has_switch = ext.seq.iter().any(|inst| inst.effects().is_bank_switch());
            let positions: Vec<usize> = if ext_has_switch {
                positions
                    .iter()
                    .copied()
                    .filter(|&p| item_main_bank[p])
                    .collect()
            } else {
                positions.clone()
            };
            if positions.is_empty() {
                continue;
            }
            let seq_bytes: usize = ext.seq.iter().map(LirInst::byte_len).sum();
            let ends_with_call = matches!(ext.seq.last(), Some(LirInst::Call { cond: None, .. }));
            let any_loop_hot = positions
                .iter()
                .any(|&p| hot.item_fn[p].is_some_and(|fid| hot.loop_hot[fid]));
            // Evaluate all occurrences first; when a loop-hot occurrence disqualifies shorter
            // fragments under size mode, also evaluate the cold-only subset so cold sites still
            // reuse the ancestor helper while hot sites stay inline (#954).
            let mut eval_sets: Vec<(Vec<usize>, bool)> = Vec::with_capacity(2);
            if size_mode && any_loop_hot {
                let cold_only: Vec<usize> = positions
                    .iter()
                    .copied()
                    .filter(|&p| !hot.item_fn[p].is_some_and(|fid| hot.loop_hot[fid]))
                    .collect();
                eval_sets.push((positions, any_loop_hot));
                if !cold_only.is_empty() {
                    eval_sets.push((cold_only, false));
                }
            } else {
                eval_sets.push((positions, any_loop_hot));
            }
            for (cand_positions, cand_loop_hot) in eval_sets {
                let min_seq_bytes = if size_mode {
                    if !cand_loop_hot {
                        4
                    } else if ends_with_call || catalog::is_size_outlined_idiom(&ext.seq) {
                        5
                    } else {
                        10
                    }
                } else if !ends_with_call && cand_loop_hot {
                    10
                } else {
                    7
                };
                if seq_bytes < min_seq_bytes {
                    continue;
                }
                let count = cand_positions.len();
                let savings = (count * seq_bytes) as isize - (count * 3) as isize;
                if savings < 1 {
                    continue;
                }
                let better = match &best {
                    None => true,
                    Some(b) => {
                        (
                            savings,
                            seq_bytes,
                            std::cmp::Reverse(cand_positions[0]),
                            std::cmp::Reverse(0usize),
                            len,
                        ) > (
                            b.savings,
                            b.seq_bytes,
                            std::cmp::Reverse(b.positions[0]),
                            std::cmp::Reverse(b.hoist.len() + b.sink.len()),
                            b.len,
                        )
                    }
                };
                if better {
                    best = Some(BestCand {
                        savings,
                        seq_bytes,
                        positions: cand_positions,
                        len,
                        hoist: Vec::new(),
                        sink: Vec::new(),
                        seq: ext.seq.clone(),
                        reuse_sym: Some(ext.sym.clone()),
                    });
                }
            }
        }

        let exact = occs
            .into_iter()
            .filter(|(_, positions)| positions.len() >= 2)
            .map(|((w, _), positions)| (w as usize, 0u16, 0u16, positions));
        let param = pocc
            .into_iter()
            .filter(|(_, (_, _, positions))| positions.len() >= 2)
            .map(|((w, _), (hoist_m, sink_m, positions))| (w as usize, hoist_m, sink_m, positions));
        for (len, hoist_m, sink_m, positions) in exact.chain(param) {
            let mut hoist = mask_to_offsets(hoist_m, len);
            let mut sink = mask_to_offsets(sink_m, len);
            let is_param = !hoist.is_empty() || !sink.is_empty();
            if is_param {
                // Fold back any hoisted load / sunk store that is identical across all sites
                // when doing so preserves instruction dependencies (#134).
                if !hoist.is_empty() {
                    let mut kept_hoist: Vec<usize> = Vec::with_capacity(hoist.len());
                    let mut later_hoist_defs = 0u16;
                    for &o in hoist.iter().rev() {
                        let first_item = &items[positions[0] + o];
                        let is_invariant =
                            positions[1..].iter().all(|&p| &items[p + o] == first_item);
                        let can_unhoist = if is_invariant {
                            if let LirItem::Inst(inst) = first_item {
                                let (_, use_fp, _) =
                                    hoistable_load_spec(inst).unwrap_or((0, u16::MAX, true));
                                (later_hoist_defs & use_fp) == 0
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !can_unhoist {
                            for &p in &positions {
                                if let LirItem::Inst(inst) = &items[p + o]
                                    && let Some((dst_fp, _, _)) = hoistable_load_spec(inst)
                                {
                                    later_hoist_defs |= dst_fp;
                                }
                            }
                            kept_hoist.push(o);
                        }
                    }
                    kept_hoist.reverse();
                    hoist = kept_hoist;
                }
                if !sink.is_empty() {
                    let mut kept_sink: Vec<usize> = Vec::with_capacity(sink.len());
                    let mut earlier_sunk_uses = 0u16;
                    let mut earlier_sunk_defs = 0u16;
                    let mut earlier_sunk_writes_mem = false;
                    for &o in &sink {
                        let first_item = &items[positions[0] + o];
                        let is_invariant =
                            positions[1..].iter().all(|&p| &items[p + o] == first_item);
                        let can_unsink = if is_invariant {
                            if let LirItem::Inst(inst) = first_item {
                                let (dst_fp, use_fp, writes_mem) =
                                    sinkable_store_spec(inst).unwrap_or((u16::MAX, u16::MAX, true));
                                !(writes_mem && earlier_sunk_writes_mem)
                                    && (earlier_sunk_uses & dst_fp) == 0
                                    && (earlier_sunk_defs & dst_fp) == 0
                                    && (earlier_sunk_defs & use_fp) == 0
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !can_unsink {
                            for &p in &positions {
                                if let LirItem::Inst(inst) = &items[p + o]
                                    && let Some((dst_fp, use_fp, writes_mem)) =
                                        sinkable_store_spec(inst)
                                {
                                    earlier_sunk_uses |= use_fp;
                                    earlier_sunk_defs |= dst_fp;
                                    earlier_sunk_writes_mem |= writes_mem;
                                }
                            }
                            kept_sink.push(o);
                        }
                    }
                    sink = kept_sink;
                }
                let hoist_crosses = hoist.iter().enumerate().any(|(idx, &o)| o != idx);
                let sink_crosses = sink
                    .iter()
                    .rev()
                    .enumerate()
                    .any(|(idx, &o)| o + 1 + idx != len);
                if !hoist_crosses && !sink_crosses {
                    continue;
                }
            }
            let p0 = positions[0];
            let slice: Vec<LirInst> = {
                let mut body = Vec::with_capacity(len - hoist.len() - sink.len());
                for j in 0..len {
                    if (!is_param || (!hoist.contains(&j) && !sink.contains(&j)))
                        && let LirItem::Inst(inst) = &items[p0 + j]
                    {
                        body.push(inst.clone());
                    }
                }
                body
            };
            let seq_bytes: usize = slice.iter().map(LirInst::byte_len).sum();
            let ends_with_call = matches!(slice.last(), Some(LirInst::Call { cond: None, .. }));
            // #621: `u8`-indexed ROM/RAM table lookup suffixes exposed by moving `ld de, SYM`
            // first: 5 B (`ld l, a; ld h, 0x00; add hl, de; ld r, (hl)`, saves 2 B/site) and
            // 4 B address-only (`ld l, a; ld h, 0x00; add hl, de`, saves 1 B/site across >= 8 sites).
            let is_u8_table_idx_5b = matches!(
                slice.as_slice(),
                [
                    LirInst::Ld8 {
                        dst: Reg8::L,
                        src: Op8::Reg(Reg8::A),
                    },
                    LirInst::Ld8 {
                        dst: Reg8::H,
                        src: Op8::Imm(0),
                    },
                    LirInst::Add16 {
                        dst: Reg16::HL,
                        src: Reg16::DE,
                    },
                    LirInst::Ld8 {
                        src: Op8::HlInd,
                        ..
                    },
                ]
            );
            let is_u8_table_idx_4b = matches!(
                slice.as_slice(),
                [
                    LirInst::Ld8 {
                        dst: Reg8::L,
                        src: Op8::Reg(Reg8::A),
                    },
                    LirInst::Ld8 {
                        dst: Reg8::H,
                        src: Op8::Imm(0),
                    },
                    LirInst::Add16 {
                        dst: Reg16::HL,
                        src: Reg16::DE,
                    },
                ]
            );
            // Require >= 7 B (saving >= 4 B/site) for generic 2-inst or speed-mode non-call
            // helpers so short 2-instruction fragments do not pay +27 T `call`/`ret` overhead
            // (#582, #648). Under `size_mode`, dense exact multi-instruction sequences
            // (`slice.len() >= 3`, `!is_param`, 4..=6 B) are eligible in non-`loop_hot` sites
            // whenever they achieve clear net byte savings (>= 4 B, e.g. >= 9 sites for 4 B,
            // >= 5 sites for 5 B, >= 4 sites for 6 B; #954). When a sequence appears in both
            // `loop_hot` and cold functions, also evaluate the cold-only subset so a single hot
            // caller does not block outlining all cold occurrences.
            let any_loop_hot = positions
                .iter()
                .any(|&p| hot.item_fn[p].is_some_and(|fid| hot.loop_hot[fid]));
            let is_size_idiom = size_mode && catalog::is_size_outlined_idiom(&slice);
            let is_dense_size_seq = size_mode && !is_param && slice.len() >= 3;
            let helper_bytes = if ends_with_call {
                seq_bytes
            } else {
                seq_bytes + 1
            };
            let mut eval_sets: Vec<(Vec<usize>, bool)> = Vec::with_capacity(2);
            if size_mode && any_loop_hot && !ends_with_call {
                let cold_only: Vec<usize> = positions
                    .iter()
                    .copied()
                    .filter(|&p| !hot.item_fn[p].is_some_and(|fid| hot.loop_hot[fid]))
                    .collect();
                if cold_only.len() >= 2 {
                    eval_sets.push((cold_only, false));
                }
            }
            eval_sets.push((positions, any_loop_hot));

            for (cand_positions, cand_loop_hot) in eval_sets {
                let min_seq_bytes = if size_mode
                    && !cand_loop_hot
                    && (is_dense_size_seq || is_u8_table_idx_4b)
                {
                    4
                } else if size_mode
                    && (ends_with_call || is_size_idiom || (is_u8_table_idx_5b && !cand_loop_hot))
                {
                    5
                } else if !ends_with_call && cand_loop_hot {
                    10
                } else {
                    7
                };
                if seq_bytes < min_seq_bytes {
                    continue;
                }
                let count = cand_positions.len();
                let savings = (count * seq_bytes) as isize - (count * 3 + helper_bytes) as isize;
                let min_savings = if is_size_idiom {
                    4
                } else if !ends_with_call && cand_loop_hot {
                    9
                } else if size_mode && is_u8_table_idx_5b {
                    2
                } else if !ends_with_call && seq_bytes < 10 {
                    4
                } else if seq_bytes < 10 {
                    3
                } else {
                    2
                };
                if savings < min_savings {
                    continue;
                }
                let better = match &best {
                    None => true,
                    // Fully ordered so `HashMap` iteration order never leaks into the output.
                    Some(b) => {
                        (
                            savings,
                            seq_bytes,
                            std::cmp::Reverse(cand_positions[0]),
                            std::cmp::Reverse(hoist.len() + sink.len()),
                            len,
                        ) > (
                            b.savings,
                            b.seq_bytes,
                            std::cmp::Reverse(b.positions[0]),
                            std::cmp::Reverse(b.hoist.len() + b.sink.len()),
                            b.len,
                        )
                    }
                };
                if better {
                    best = Some(BestCand {
                        savings,
                        seq_bytes,
                        positions: cand_positions,
                        len,
                        hoist: hoist.clone(),
                        sink: sink.clone(),
                        seq: slice.clone(),
                        reuse_sym: None,
                    });
                }
            }
        }

        let Some(chosen) = best else {
            break;
        };

        let is_reused = chosen.reuse_sym.is_some();
        let helper_name = if let Some(sym) = chosen.reuse_sym {
            sym
        } else {
            let name = format!("{helper_prefix}{helper_id}");
            helper_id += 1;
            name
        };
        let len = chosen.len;

        // Replace non-overlapping occurrences in `items`, keeping hoisted loads in front of the
        // call and sunk stores after the call (each occurrence retaining its own values), and
        // splice `hot.in_loop`, `hot.item_fn`, and `item_main_bank` in lockstep.
        let chosen_has_local_call = size_mode
            && chosen.seq.iter().any(|inst| {
                matches!(
                    inst,
                    LirInst::Call { target, .. }
                        if hot.name_to_fn.contains_key(target.as_str())
                )
            });
        let mut any_replaced_loop_hot = false;
        let mut next_items: Vec<LirItem> = Vec::with_capacity(items.len());
        let mut next_annots: Option<Vec<crate::superopt::Annot>> =
            annots.as_deref().map(|_| Vec::with_capacity(items.len()));
        let mut next_in_loop: Vec<bool> = Vec::with_capacity(items.len());
        let mut next_item_fn: Vec<Option<usize>> = Vec::with_capacity(items.len());
        let mut next_main_bank: Vec<bool> = Vec::with_capacity(items.len());
        let mut cur = 0usize;
        for pos in chosen.positions {
            if chosen_has_local_call && hot.item_fn[pos].is_some_and(|fid| hot.loop_hot[fid]) {
                any_replaced_loop_hot = true;
            }
            next_items.extend_from_slice(&items[cur..pos]);
            next_in_loop.extend_from_slice(&hot.in_loop[cur..pos]);
            next_item_fn.extend_from_slice(&hot.item_fn[cur..pos]);
            next_main_bank.extend_from_slice(&item_main_bank[cur..pos]);
            if let (Some(na), Some(a)) = (next_annots.as_mut(), annots.as_deref()) {
                na.extend_from_slice(&a[cur..pos]);
            }
            let site_fn = hot.item_fn[pos];
            let site_main_bank = item_main_bank[pos];
            let repl_len = chosen.hoist.len() + 1 + chosen.sink.len();
            next_in_loop.resize(next_in_loop.len() + repl_len, false);
            next_item_fn.resize(next_item_fn.len() + repl_len, site_fn);
            next_main_bank.resize(next_main_bank.len() + repl_len, site_main_bank);
            for &o in &chosen.hoist {
                next_items.push(items[pos + o].clone());
                if let (Some(na), Some(a)) = (next_annots.as_mut(), annots.as_deref()) {
                    na.push(a[pos + o]);
                }
            }
            next_items.push(LirItem::Inst(LirInst::Call {
                cond: None,
                target: helper_name.clone(),
            }));
            if let Some(na) = next_annots.as_mut() {
                na.push(crate::superopt::Annot::default());
            }
            for &o in &chosen.sink {
                next_items.push(items[pos + o].clone());
                if let (Some(na), Some(a)) = (next_annots.as_mut(), annots.as_deref()) {
                    na.push(a[pos + o]);
                }
            }
            cur = pos + len;
        }
        next_items.extend_from_slice(&items[cur..]);
        next_in_loop.extend_from_slice(&hot.in_loop[cur..]);
        next_item_fn.extend_from_slice(&hot.item_fn[cur..]);
        next_main_bank.extend_from_slice(&item_main_bank[cur..]);
        if let (Some(na), Some(a)) = (next_annots.as_mut(), annots.as_deref()) {
            na.extend_from_slice(&a[cur..]);
        }
        *items = next_items;
        hot.in_loop = next_in_loop;
        hot.item_fn = next_item_fn;
        item_main_bank = next_main_bank;
        if let (Some(na), Some(a)) = (next_annots, annots.as_deref_mut()) {
            *a = na;
        }
        if any_replaced_loop_hot {
            hot.loop_hot = recompute_loop_hot(
                items,
                &hot.in_loop,
                &hot.item_fn,
                &hot.fn_names,
                &hot.name_to_fn,
            );
        }

        // Emit outlined helper body (skipped when reusing an ancestor/primary helper, #853).
        if !is_reused {
            helpers.push(LirItem::Blank);
            helpers.push(LirItem::Label(helper_name));
            if let Some(LirInst::Call { cond: None, target }) = chosen.seq.last() {
                for inst in &chosen.seq[..(chosen.seq.len() - 1)] {
                    helpers.push(LirItem::Inst(inst.clone()));
                }
                helpers.push(LirItem::Inst(LirInst::Jp {
                    cond: None,
                    target: target.clone(),
                }));
            } else {
                for inst in chosen.seq {
                    helpers.push(LirItem::Inst(inst));
                }
                helpers.push(LirItem::Inst(LirInst::Ret(None)));
            }
        }
    }

    if !helpers.is_empty() {
        items.extend(helpers);
        if let Some(a) = annots.as_deref_mut() {
            a.resize(items.len(), crate::superopt::Annot::default());
        }
    }

    // Collapse trailing `call target; ret` -> `jp target`.
    collapse_tail_calls_lir(items, forbidden_calls, annots.as_deref_mut());

    // Share identical `ret` / `jp` tails across blocks and functions (cross-jumping).
    merge_shared_tails(items, hot_fns, annots.as_deref_mut());

    // #802: Re-inline any outlined helper whose remaining call count yields net saving <= 0
    // (for example, single-use fragments left behind after tail merging or a later outlining round).
    reinline_unprofitable_outliner_helpers(items, helper_prefix, annots.as_deref_mut());

    // Reorder movable functions/helpers so unconditional tail `jp` edges fall through (#101).
    layout_fallthrough_units(items, annots);

    helper_id
}

/// #802: Re-inlines any `prefix`-labeled outliner helper whose net byte saving has dropped to
/// `<= 0` (e.g. a single-call fragment that adds +4 B and +27 T) and deletes the helper body.
fn reinline_unprofitable_outliner_helpers(
    items: &mut Vec<LirItem>,
    prefix: &str,
    mut annots: Option<&mut Vec<crate::superopt::Annot>>,
) {
    struct HelperCandidate {
        lbl: String,
        start: usize,
        end: usize,
        body_insts: Vec<LirInst>,
        ends_with_ret: bool,
        tail_jp_target: Option<String>,
    }
    #[derive(Clone, Default)]
    struct HelperStats {
        call_sites: Vec<usize>,
        jp_sites: Vec<usize>,
        other_ref: bool,
    }
    loop {
        let mut helpers: Vec<HelperCandidate> = Vec::new();
        let mut i = 0usize;
        while i < items.len() {
            let LirItem::Label(ref lbl) = items[i] else {
                i += 1;
                continue;
            };
            if !lbl.starts_with(prefix) {
                i += 1;
                continue;
            }
            let start = i;
            let mut end = i + 1;
            let mut body_insts: Vec<LirInst> = Vec::new();
            let mut ok = true;
            while end < items.len() {
                match &items[end] {
                    LirItem::Label(_)
                    | LirItem::Org(_)
                    | LirItem::Bndry(_)
                    | LirItem::Equ(_, _)
                    | LirItem::DataBytes(_)
                    | LirItem::DataWords(_) => break,
                    LirItem::Blank | LirItem::Comment(_) => {
                        end += 1;
                    }
                    LirItem::Region(_) => {
                        ok = false;
                        break;
                    }
                    LirItem::Inst(inst) => {
                        if matches!(
                            inst,
                            LirInst::Raw(_) | LirInst::Jr { .. } | LirInst::Djnz(_)
                        ) {
                            ok = false;
                            break;
                        }
                        body_insts.push(inst.clone());
                        end += 1;
                    }
                }
            }
            i = end;
            if !ok || body_insts.is_empty() {
                continue;
            }
            let last = body_insts.last().unwrap();
            let (ends_with_ret, tail_jp_target) = match last {
                LirInst::Ret(None) => (true, None),
                LirInst::Jp { cond: None, target } => (false, Some(target.clone())),
                _ => continue,
            };
            helpers.push(HelperCandidate {
                lbl: lbl.clone(),
                start,
                end,
                body_insts,
                ends_with_ret,
                tail_jp_target,
            });
        }
        if helpers.is_empty() {
            break;
        }

        // Single O(N) pass over `items` tracking `(call_sites, jp_sites, other_ref)` for all
        // helpers simultaneously using structured symbol references (zero `format_zilog` allocs).
        let mut stats: Vec<HelperStats> = vec![HelperStats::default(); helpers.len()];
        {
            let mut helper_by_lbl: HashMap<&str, usize> = HashMap::with_capacity(helpers.len());
            let mut next_same_lbl: Vec<Option<usize>> = vec![None; helpers.len()];
            for (hi, h) in helpers.iter().enumerate() {
                if let Some(prev) = helper_by_lbl.insert(h.lbl.as_str(), hi) {
                    next_same_lbl[hi] = Some(prev);
                }
            }
            for (idx, it) in items.iter().enumerate() {
                match it {
                    LirItem::Inst(LirInst::Call { cond: None, target }) => {
                        if let Some(&first) = helper_by_lbl.get(target.as_str()) {
                            let mut cur = Some(first);
                            while let Some(hi) = cur {
                                if !(helpers[hi].start..helpers[hi].end).contains(&idx) {
                                    stats[hi].call_sites.push(idx);
                                }
                                cur = next_same_lbl[hi];
                            }
                        }
                    }
                    LirItem::Inst(LirInst::Jp { cond: None, target }) => {
                        if let Some(&first) = helper_by_lbl.get(target.as_str()) {
                            let mut cur = Some(first);
                            while let Some(hi) = cur {
                                if !(helpers[hi].start..helpers[hi].end).contains(&idx) {
                                    stats[hi].jp_sites.push(idx);
                                }
                                cur = next_same_lbl[hi];
                            }
                        }
                    }
                    _ => {
                        it.for_each_sym_ref(|sym| {
                            if let Some(&first) = helper_by_lbl.get(sym) {
                                let mut cur = Some(first);
                                while let Some(hi) = cur {
                                    if !(helpers[hi].start..helpers[hi].end).contains(&idx) {
                                        stats[hi].other_ref = true;
                                    }
                                    cur = next_same_lbl[hi];
                                }
                            }
                        });
                    }
                }
            }
        }

        let mut chosen: Option<(HelperCandidate, HelperStats)> = None;
        for (cand, st) in helpers.into_iter().zip(stats) {
            if st.other_ref {
                continue;
            }
            let helper_bytes: usize = cand.body_insts.iter().map(LirInst::byte_len).sum();
            let call_seq_bytes = if cand.ends_with_ret {
                helper_bytes.saturating_sub(1)
            } else {
                helper_bytes
            };
            let jp_seq_bytes = helper_bytes;
            let total_sites = st.call_sites.len() + st.jp_sites.len();
            let inlined_bytes =
                st.call_sites.len() * call_seq_bytes + st.jp_sites.len() * jp_seq_bytes;
            let outlined_bytes = total_sites * 3 + helper_bytes;
            if (inlined_bytes as isize) <= (outlined_bytes as isize) {
                chosen = Some((cand, st));
                break;
            }
        }

        let Some((
            HelperCandidate {
                start,
                end,
                body_insts,
                ends_with_ret,
                tail_jp_target,
                ..
            },
            HelperStats {
                call_sites,
                jp_sites,
                ..
            },
        )) = chosen
        else {
            break;
        };

        let call_set: HashSet<usize> = call_sites.into_iter().collect();
        let jp_set: HashSet<usize> = jp_sites.into_iter().collect();
        let mut new_items: Vec<LirItem> = Vec::with_capacity(items.len());
        let mut new_annots: Option<Vec<crate::superopt::Annot>> =
            annots.as_ref().map(|a| Vec::with_capacity(a.len()));
        let default_annot = crate::superopt::Annot::default();

        for idx in 0..items.len() {
            if idx >= start && idx < end {
                continue;
            }
            if call_set.contains(&idx) {
                let n = body_insts.len();
                for inst in &body_insts[..n - 1] {
                    new_items.push(LirItem::Inst(inst.clone()));
                    if let Some(ref mut na) = new_annots {
                        na.push(default_annot);
                    }
                }
                if !ends_with_ret && let Some(ref tgt) = tail_jp_target {
                    new_items.push(LirItem::Inst(LirInst::Call {
                        cond: None,
                        target: tgt.clone(),
                    }));
                    if let Some(ref mut na) = new_annots {
                        na.push(annots.as_ref().map_or(default_annot, |a| a[idx]));
                    }
                }
            } else if jp_set.contains(&idx) {
                let n = body_insts.len();
                for (bi, inst) in body_insts.iter().enumerate() {
                    new_items.push(LirItem::Inst(inst.clone()));
                    if let Some(ref mut na) = new_annots {
                        let a = if bi + 1 == n {
                            annots.as_ref().map_or(default_annot, |av| av[idx])
                        } else {
                            default_annot
                        };
                        na.push(a);
                    }
                }
            } else {
                new_items.push(items[idx].clone());
                if let Some(ref mut na) = new_annots {
                    na.push(annots.as_ref().map_or(default_annot, |a| a[idx]));
                }
            }
        }
        *items = new_items;
        if let (Some(dst_a), Some(src_a)) = (annots.as_deref_mut(), new_annots) {
            *dst_a = src_a;
        }
    }
}

#[cfg(test)]
mod tests;
