//! LIR machine outliner for Z80 code-size compression.
//!
//! Identifies repeated straight-line `LirInst` sequences within single basic blocks,
//! extracts them into shared `__aun_out_<id>` helper routines when net encoded bytes
//! (accounting for `call` overhead + helper `ret`/tail-`jp`) decrease, and collapses
//! trailing `call target; ret` sequences into `jp target`.

mod catalog;
mod inline_args;

pub use catalog::{ExternalOutliner, extract_outliner_catalog};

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
    for &fid in program.fixed_abi_stack_params.keys() {
        if let Some(f) = program.functions.get(fid as usize) {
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
    if effects.unknown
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

/// A natural loop, merging all back edges to the same header.
struct LirLoop {
    fid: usize,
    header: usize,
    latches: Vec<usize>,
    body: HashSet<usize>,
}

fn is_main_event_loop(
    items: &[LirItem],
    lp: &LirLoop,
    loops: &[LirLoop],
    succs: &dyn Fn(usize, &mut Vec<usize>),
    name_to_fn: &HashMap<String, usize>,
) -> bool {
    // Match the MIR policy: only the outer scheduling loop is exempt. Inner
    // computation loops remain hot, even if they call external routines.
    if loops.iter().any(|other| {
        other.fid == lp.fid && other.body.len() > lp.body.len() && lp.body.is_subset(&other.body)
    }) {
        return false;
    }
    let mut next = Vec::new();
    let mut has_exit = false;
    for &i in &lp.body {
        next.clear();
        succs(i, &mut next);
        has_exit |= next.iter().any(|n| !lp.body.contains(n));
    }
    // A counted/conditional latch is a computation loop, not a scheduler.
    if lp.latches.iter().any(|&i| {
        next.clear();
        succs(i, &mut next);
        next.iter().any(|n| !lp.body.contains(n))
    }) {
        return false;
    }
    // Likewise for a loop with an exit test at its header. Stop at calls so
    // a later event/scene dispatch condition is not mistaken for a trip test.
    let mut i = lp.header;
    let mut visited = HashSet::new();
    while visited.insert(i) {
        if matches!(
            &items[i],
            LirItem::Inst(LirInst::Call { .. } | LirInst::JpInd(_))
        ) {
            break;
        }
        next.clear();
        succs(i, &mut next);
        if next.iter().any(|n| !lp.body.contains(n)) {
            return false;
        }
        if next.len() != 1 {
            break;
        }
        i = next[0];
    }
    if !has_exit {
        return true;
    }
    lp.body.iter().any(|&i| {
        matches!(&items[i],
        LirItem::Inst(LirInst::Call { target, .. })
            if !name_to_fn.contains_key(target.as_str()) || target.contains("_disp_"))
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
    /// Function is reachable from a call/tail-jump inside some loop.
    loop_hot: Vec<bool>,
}

impl Hotness {
    fn is_hot(&self, idx: usize) -> bool {
        self.in_loop[idx] || self.item_fn[idx].is_some_and(|fid| self.loop_hot[fid])
    }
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
    let mut name_to_fn: HashMap<String, usize> = HashMap::new();
    let mut fn_label_pos: Vec<HashMap<&str, usize>> = Vec::new();
    {
        let mut cur_fn_name: Option<&str> = None;
        let mut cur_fn_id: Option<usize> = None;
        for (idx, it) in items.iter().enumerate() {
            if let LirItem::Label(l) = it {
                if !crate::peephole::is_intra_fn_label(l, cur_fn_name)
                    && !l.starts_with("__aun_out_")
                {
                    let fid = fn_names.len();
                    fn_names.push(l.clone());
                    name_to_fn.insert(l.clone(), fid);
                    fn_label_pos.push(HashMap::new());
                    cur_fn_name = Some(l.as_str());
                    cur_fn_id = Some(fid);
                }
                if let Some(fid) = cur_fn_id {
                    fn_label_pos[fid].insert(l.as_str(), idx);
                }
            }
            item_fn[idx] = cur_fn_id;
        }
    }
    // Intra-function control-flow successors of item `cur`.
    let succs = |cur: usize, out: &mut Vec<usize>| {
        let Some(fid) = item_fn[cur] else {
            return;
        };
        let falls_through = !matches!(
            &items[cur],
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
        if falls_through && cur + 1 < items.len() && item_fn[cur + 1] == Some(fid) {
            out.push(cur + 1);
        }
        if let LirItem::Inst(
            LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target),
        ) = &items[cur]
            && let Some(&t) = fn_label_pos[fid].get(target.as_str())
        {
            out.push(t);
        }
    };
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); items.len()];
    {
        let mut out = Vec::new();
        for cur in 0..items.len() {
            out.clear();
            succs(cur, &mut out);
            for &n in &out {
                preds[n].push(cur);
            }
        }
    }
    let flood = |start: usize, next: &dyn Fn(usize, &mut Vec<usize>)| {
        let mut seen = vec![false; items.len()];
        let mut stack = vec![start];
        let mut out = Vec::new();
        seen[start] = true;
        while let Some(cur) = stack.pop() {
            out.clear();
            next(cur, &mut out);
            for &n in &out {
                if !seen[n] {
                    seen[n] = true;
                    stack.push(n);
                }
            }
        }
        seen
    };
    let mut loops: Vec<LirLoop> = Vec::new();
    let mut in_cmp_ovf_stub = false;
    let entries: Vec<usize> = (0..fn_names.len())
        .map(|fid| item_fn.iter().position(|&f| f == Some(fid)).unwrap())
        .collect();
    for (idx, it) in items.iter().enumerate() {
        let Some(fid) = item_fn[idx] else {
            in_cmp_ovf_stub = false;
            continue;
        };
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
                if let Some(&header) = fn_label_pos[fid].get(target.as_str()) {
                    let reachable = flood(header, &succs);
                    if !reachable[idx] {
                        continue;
                    }
                    // A back edge must return to a dominating header. Merely being
                    // in the same SCC also includes outer iterations, which made
                    // an inner loop incorrectly absorb main's whole event loop.
                    if entries[fid] != header {
                        let bypass = flood(entries[fid], &|cur, out| {
                            if cur != header {
                                succs(cur, out);
                            }
                            out.retain(|&n| n != header);
                        });
                        if bypass[idx] {
                            continue;
                        }
                    }
                    let mut body = HashSet::from([header, idx]);
                    let mut work = vec![idx];
                    while let Some(cur) = work.pop() {
                        if cur == header {
                            continue;
                        }
                        for &p in &preds[cur] {
                            if reachable[p] && body.insert(p) {
                                work.push(p);
                            }
                        }
                    }
                    if let Some(lp) = loops
                        .iter_mut()
                        .find(|lp| lp.fid == fid && lp.header == header)
                    {
                        lp.body.extend(body);
                        lp.latches.push(idx);
                    } else {
                        loops.push(LirLoop {
                            fid,
                            header,
                            latches: vec![idx],
                            body,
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
    for lp in &loops {
        if matches!(fn_names[lp.fid].as_str(), "main" | "_main")
            && is_main_event_loop(items, lp, &loops, &succs, &name_to_fn)
        {
            continue;
        }
        for &i in &lp.body {
            in_loop[i] = true;
        }
    }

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
    Hotness {
        in_loop,
        item_fn,
        fn_names,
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
/// runtime helpers (#308, #564, #582, #648).
/// Requires >= 7-byte generic non-call fragments (saving >= 4 B/site) so 5-6 byte fragments
/// do not pay +27 T `call`/`ret` overhead just to save 2-3 B/site. Under `OptGoal::Size`,
/// also allows 5-byte tail-jumped call setups (`ends_with_call`) and `#621` `u8` table lookup
/// suffixes outside loop-called functions, and requires >= 10 B for non-call helpers in
/// loop-called (`loop_hot`) functions (still skipping instructions strictly inside loops).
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
            || program.fn_opt_goals.get(&f.id) == Some(&aun_ir::OptGoal::Speed)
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
        created += catalog::deduplicate_sldi_loops(items, helper_prefix, annots.as_deref_mut());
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

    for _ in 0..MAX_ITERS {
        let hot = analyze_hotness(items);
        let is_eligible = |i: usize| -> bool {
            if hot.item_fn[i].is_some_and(|fid| is_protected_fn_label(&hot.fn_names[fid], hot_fns))
            {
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
                let mut depth: i32 = 0;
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
                    exact_key[w - 1] = m.exact_id;
                    if w < MIN_LEN || depth != 0 {
                        continue;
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
            if positions.is_empty() {
                continue;
            }
            let seq_bytes: usize = ext.seq.iter().map(LirInst::byte_len).sum();
            let ends_with_call = matches!(ext.seq.last(), Some(LirInst::Call { cond: None, .. }));
            let any_loop_hot = positions
                .iter()
                .any(|&p| hot.item_fn[p].is_some_and(|fid| hot.loop_hot[fid]));
            let min_seq_bytes = if size_mode {
                if !any_loop_hot {
                    4
                } else if ends_with_call || catalog::is_size_outlined_idiom(&ext.seq) {
                    5
                } else {
                    10
                }
            } else if !ends_with_call && any_loop_hot {
                10
            } else {
                7
            };
            if seq_bytes < min_seq_bytes {
                continue;
            }
            let count = positions.len();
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
                        std::cmp::Reverse(positions[0]),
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
                    positions: positions.clone(),
                    len,
                    hoist: Vec::new(),
                    sink: Vec::new(),
                    seq: ext.seq.clone(),
                    reuse_sym: Some(ext.sym.clone()),
                });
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
            // Require >= 7 B (saving >= 4 B/site) for generic non-call helpers so 5-6 B
            // fragments do not pay +27 T `call`/`ret` overhead just to save 2-3 B/site
            // (#582, #648). Keep 5 B tail-jumped call setups (`#308`) and `#621` `u8` table
            // lookup suffixes eligible under `--opt=size`. Also avoid outlining short (< 10 B)
            // non-call fragments inside loop-called functions (`hot.loop_hot`) under size mode.
            let any_loop_hot = positions
                .iter()
                .any(|&p| hot.item_fn[p].is_some_and(|fid| hot.loop_hot[fid]));
            let is_size_idiom = size_mode && catalog::is_size_outlined_idiom(&slice);
            let min_seq_bytes = if size_mode && is_u8_table_idx_4b && !any_loop_hot {
                4
            } else if size_mode
                && (ends_with_call || is_size_idiom || (is_u8_table_idx_5b && !any_loop_hot))
            {
                5
            } else if !ends_with_call && any_loop_hot {
                10
            } else {
                7
            };
            if seq_bytes < min_seq_bytes {
                continue;
            }
            let helper_bytes = if ends_with_call {
                seq_bytes
            } else {
                seq_bytes + 1
            };
            let count = positions.len();
            let savings = (count * seq_bytes) as isize - (count * 3 + helper_bytes) as isize;
            let min_savings = if is_size_idiom {
                4
            } else if !ends_with_call && any_loop_hot {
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
                        std::cmp::Reverse(positions[0]),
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
                    positions,
                    len,
                    hoist,
                    sink,
                    seq: slice,
                    reuse_sym: None,
                });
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
        // call and sunk stores after the call (each occurrence retaining its own values).
        let mut next_items: Vec<LirItem> = Vec::with_capacity(items.len());
        let mut next_annots: Option<Vec<crate::superopt::Annot>> =
            annots.as_deref().map(|_| Vec::with_capacity(items.len()));
        let mut cur = 0usize;
        for pos in chosen.positions {
            next_items.extend_from_slice(&items[cur..pos]);
            if let (Some(na), Some(a)) = (next_annots.as_mut(), annots.as_deref()) {
                na.extend_from_slice(&a[cur..pos]);
            }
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
        if let (Some(na), Some(a)) = (next_annots.as_mut(), annots.as_deref()) {
            na.extend_from_slice(&a[cur..]);
        }
        *items = next_items;
        if let (Some(na), Some(a)) = (next_annots, annots.as_deref_mut()) {
            *a = na;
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
    merge_shared_tails(items, annots.as_deref_mut());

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
    type HelperEntry = (String, usize, usize, Vec<LirInst>, bool, Option<String>);
    type ReinlineEntry = (
        usize,
        usize,
        Vec<LirInst>,
        bool,
        Option<String>,
        Vec<usize>,
        Vec<usize>,
    );
    loop {
        let mut helpers: Vec<HelperEntry> = Vec::new();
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
            helpers.push((
                lbl.clone(),
                start,
                end,
                body_insts,
                ends_with_ret,
                tail_jp_target,
            ));
        }

        let mut chosen: Option<ReinlineEntry> = None;
        for (lbl, start, end, body_insts, ends_with_ret, tail_jp_target) in helpers {
            let mut call_sites: Vec<usize> = Vec::new();
            let mut jp_sites: Vec<usize> = Vec::new();
            let mut other_ref = false;
            for (idx, it) in items.iter().enumerate() {
                if idx >= start && idx < end {
                    continue;
                }
                match it {
                    LirItem::Inst(LirInst::Call { cond: None, target }) if target == &lbl => {
                        call_sites.push(idx);
                    }
                    LirItem::Inst(LirInst::Jp { cond: None, target }) if target == &lbl => {
                        jp_sites.push(idx);
                    }
                    LirItem::Inst(inst) => {
                        let s = inst.format_zilog();
                        if s.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                            .any(|t| t == lbl)
                        {
                            other_ref = true;
                            break;
                        }
                    }
                    LirItem::DataWords(words) => {
                        for w in words {
                            if matches!(w, SymExpr::Sym(s) | SymExpr::SymOffset(s, _) if s == &lbl)
                            {
                                other_ref = true;
                                break;
                            }
                        }
                        if other_ref {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if other_ref {
                continue;
            }
            let helper_bytes: usize = body_insts.iter().map(LirInst::byte_len).sum();
            let call_seq_bytes = if ends_with_ret {
                helper_bytes.saturating_sub(1)
            } else {
                helper_bytes
            };
            let jp_seq_bytes = helper_bytes;
            let total_sites = call_sites.len() + jp_sites.len();
            let inlined_bytes = call_sites.len() * call_seq_bytes + jp_sites.len() * jp_seq_bytes;
            let outlined_bytes = total_sites * 3 + helper_bytes;
            if (inlined_bytes as isize) <= (outlined_bytes as isize) {
                chosen = Some((
                    start,
                    end,
                    body_insts,
                    ends_with_ret,
                    tail_jp_target,
                    call_sites,
                    jp_sites,
                ));
                break;
            }
        }

        let Some((start, end, body_insts, ends_with_ret, tail_jp_target, call_sites, jp_sites)) =
            chosen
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

/// Reorders movable top-level code units (functions and outlined helpers) within contiguous
/// unpinned code sections so that unconditional tail jumps `jp target` become zero-byte
/// fallthroughs into `target` (-3 B, -10 T per eliminated jump).
fn layout_fallthrough_units(
    items: &mut Vec<LirItem>,
    annots: Option<&mut Vec<crate::superopt::Annot>>,
) -> usize {
    struct Unit {
        start: usize,
        end: usize,
        entry_labels: Vec<String>,
        all_labels: HashSet<String>,
        last_inst_idx: Option<usize>,
        pinned: bool,
    }

    // Collect labels referenced with a non-zero offset (e.g. `stub + 1` for SMC patching).
    let mut offset_refs: HashSet<String> = HashSet::new();
    let mut record_sym_expr = |e: &SymExpr| {
        if let SymExpr::SymOffset(s, k) = e
            && *k != 0
        {
            offset_refs.insert(s.clone());
        }
    };
    for it in items.iter() {
        match it {
            LirItem::Inst(LirInst::Ld16Imm { val, .. }) => record_sym_expr(val),
            LirItem::Inst(
                LirInst::Ld16Mem { addr, .. }
                | LirInst::St16Mem { addr, .. }
                | LirInst::LdMem8 { addr, .. }
                | LirInst::StMem8 { addr, .. },
            ) => record_sym_expr(addr),
            LirItem::DataWords(words) => {
                for w in words {
                    record_sym_expr(w);
                }
            }
            _ => {}
        }
    }

    // Partition `items` into top-level units. Consecutive top-level labels (e.g. `_foo:` + `foo:`)
    // before any instruction stay in the same unit as multiple entry labels.
    let mut units: Vec<Unit> = Vec::new();
    let mut cur_fn: Option<String> = None;
    let mut cur_start = 0usize;
    let mut cur_has_body = false;
    let mut seen_any_label = false;

    let push_unit = |units: &mut Vec<Unit>, start: usize, end: usize, items: &[LirItem]| {
        if start >= end {
            return;
        }
        let mut entry_labels = Vec::new();
        let mut all_labels = HashSet::new();
        let mut seen_body = false;
        let mut last_inst_idx = None;
        let mut pinned = false;
        for (idx, it) in items.iter().enumerate().take(end).skip(start) {
            match it {
                LirItem::Label(l) => {
                    if !seen_body {
                        entry_labels.push(l.clone());
                    }
                    all_labels.insert(l.clone());
                }
                LirItem::Blank | LirItem::Comment(_) => {}
                LirItem::Inst(LirInst::Raw(_))
                | LirItem::Org(_)
                | LirItem::Bndry(_)
                | LirItem::Region(_)
                | LirItem::DataBytes(_)
                | LirItem::DataWords(_)
                | LirItem::Equ(..) => {
                    seen_body = true;
                    pinned = true;
                }
                LirItem::Inst(_) => {
                    seen_body = true;
                    last_inst_idx = Some(idx);
                }
            }
        }
        if entry_labels.is_empty() || last_inst_idx.is_none() {
            pinned = true;
        }
        units.push(Unit {
            start,
            end,
            entry_labels,
            all_labels,
            last_inst_idx,
            pinned,
        });
    };

    for (idx, it) in items.iter().enumerate() {
        match it {
            LirItem::Label(l) => {
                let is_top = !crate::peephole::is_intra_fn_label(l, cur_fn.as_deref());
                if is_top {
                    if !seen_any_label {
                        if idx > cur_start {
                            push_unit(&mut units, cur_start, idx, items);
                            cur_start = idx;
                        }
                        seen_any_label = true;
                    } else if cur_has_body {
                        push_unit(&mut units, cur_start, idx, items);
                        cur_start = idx;
                        cur_has_body = false;
                    }
                    cur_fn = Some(l.clone());
                }
            }
            LirItem::Blank | LirItem::Comment(_) => {}
            _ => {
                cur_has_body = true;
            }
        }
    }
    push_unit(&mut units, cur_start, items.len(), items);

    if units.len() < 2 {
        return 0;
    }

    // Pin the first unit that contains instructions (entry point at origin 0), any unit with
    // offset-referenced labels, any unit with external `jr`/`djnz`, and any existing fallthrough.
    if let Some(first_code) = units.iter_mut().find(|u| u.last_inst_idx.is_some()) {
        first_code.pinned = true;
    }
    for ui in 0..units.len() {
        if units[ui].all_labels.iter().any(|l| offset_refs.contains(l)) {
            units[ui].pinned = true;
        }
        let mut ext_short_branch = false;
        for it in &items[units[ui].start..units[ui].end] {
            if let LirItem::Inst(LirInst::Jr { target, .. } | LirInst::Djnz(target)) = it
                && !units[ui].all_labels.contains(target)
            {
                ext_short_branch = true;
                break;
            }
        }
        if ext_short_branch {
            units[ui].pinned = true;
        }
        if let Some(li) = units[ui].last_inst_idx {
            let uncond_term = matches!(
                &items[li],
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
            if !uncond_term {
                units[ui].pinned = true;
                if ui + 1 < units.len() {
                    units[ui + 1].pinned = true;
                }
            }
        }
    }

    let tail_jp_target = |u: &Unit| -> Option<&str> {
        let li = u.last_inst_idx?;
        match &items[li] {
            LirItem::Inst(LirInst::Jp { cond: None, target }) => Some(target.as_str()),
            _ => None,
        }
    };

    // Process each contiguous run of unpinned units.
    let mut order: Vec<usize> = Vec::with_capacity(units.len());
    let mut drop_tail: Vec<bool> = vec![false; units.len()];
    let mut eliminated = 0usize;
    let mut ui = 0usize;
    while ui < units.len() {
        if units[ui].pinned {
            order.push(ui);
            ui += 1;
            continue;
        }
        let run_start = ui;
        while ui < units.len() && !units[ui].pinned {
            ui += 1;
        }
        let run_end = ui;

        let mut label_to_unit: HashMap<&str, usize> = HashMap::new();
        for (u, unit) in units[run_start..run_end].iter().enumerate() {
            let u = run_start + u;
            for lbl in &unit.entry_labels {
                label_to_unit.insert(lbl.as_str(), u);
            }
        }

        // If the immediately preceding pinned unit ends with `jp v` into this run, keep `v`
        // as the first chain head so that pinned unit also falls through into `v`.
        let pinned_pred = if run_start > 0 {
            let p = run_start - 1;
            tail_jp_target(&units[p]).and_then(|t| label_to_unit.get(t).copied())
        } else {
            None
        };

        let mut next_of: HashMap<usize, usize> = HashMap::new();
        let mut prev_of: HashMap<usize, usize> = HashMap::new();
        for (u, unit) in units[run_start..run_end].iter().enumerate() {
            let u = run_start + u;
            let Some(tgt) = tail_jp_target(unit) else {
                continue;
            };
            let Some(&v) = label_to_unit.get(tgt) else {
                continue;
            };
            if v == u || prev_of.contains_key(&v) || pinned_pred == Some(v) {
                continue;
            }
            // Reject cycles (walking backward from `u` must not reach `v`).
            let mut cur = u;
            let mut creates_cycle = false;
            while let Some(&p) = prev_of.get(&cur) {
                if p == v {
                    creates_cycle = true;
                    break;
                }
                cur = p;
            }
            if creates_cycle {
                continue;
            }
            next_of.insert(u, v);
            prev_of.insert(v, u);
        }

        let mut emitted: HashSet<usize> = HashSet::new();
        let mut emit_chain = |head: usize,
                              order: &mut Vec<usize>,
                              drop_tail: &mut [bool],
                              eliminated: &mut usize| {
            let mut cur = head;
            loop {
                if !emitted.insert(cur) {
                    break;
                }
                order.push(cur);
                if let Some(&nx) = next_of.get(&cur) {
                    drop_tail[cur] = true;
                    *eliminated += 1;
                    cur = nx;
                } else {
                    break;
                }
            }
        };

        if let Some(v) = pinned_pred
            && !prev_of.contains_key(&v)
        {
            drop_tail[run_start - 1] = true;
            eliminated += 1;
            emit_chain(v, &mut order, &mut drop_tail, &mut eliminated);
        }
        for u in run_start..run_end {
            if !prev_of.contains_key(&u) {
                emit_chain(u, &mut order, &mut drop_tail, &mut eliminated);
            }
        }
    }

    if eliminated == 0 {
        return 0;
    }

    let mut next_items = Vec::with_capacity(items.len());
    let mut next_annots = annots.as_deref().map(|_| Vec::with_capacity(items.len()));
    for u_idx in order {
        let u = &units[u_idx];
        let skip_idx = if drop_tail[u_idx] {
            u.last_inst_idx
        } else {
            None
        };
        for idx in u.start..u.end {
            if Some(idx) == skip_idx {
                continue;
            }
            next_items.push(items[idx].clone());
            if let (Some(na), Some(a)) = (next_annots.as_mut(), annots.as_deref()) {
                na.push(a[idx]);
            }
        }
    }
    *items = next_items;
    if let (Some(na), Some(a)) = (next_annots, annots) {
        *a = na;
    }
    eliminated
}

fn is_tail_terminator(inst: &LirInst) -> bool {
    matches!(
        inst,
        LirInst::Ret(None)
            | LirInst::Reti
            | LirInst::Retn
            | LirInst::Jp { cond: None, .. }
            | LirInst::Jr { cond: None, .. }
            | LirInst::JpInd(_)
    )
}

/// A straight-line instruction run (no labels inside) that ends in an unconditional
/// `ret` / `jp` / `jr` and therefore never falls through.
struct TailRun {
    /// Item indices of the run's instructions, in order (the last one is the terminator).
    insts: Vec<usize>,
    /// Code segment (bumped at every `.org`); tails are shared only within one segment.
    segment: usize,
}

/// Cross-jumping over the final LIR: when two runs ending in the same unconditional
/// terminator share an identical instruction suffix (`>= 2` instructions, `>= 5` bytes),
/// replaces one copy with `jp <label>` into the other. Unlike the peephole-level
/// `merge_ret_tails`, this also covers function entry blocks, blocks entered through an
/// existing `_tail` label, and pairs in different functions (e.g. a shared
/// `call leave_crit; pop ix; ret` epilogue).
///
/// The rewritten copy pays one extra `jp` (10T), so it is never one inside a loop body or a
/// loop-hot function (the kept copy may be hot: it runs unchanged). The jump target is a `{fn}_tail<N>` label (or an existing label right before the
/// shared suffix); `wcet` re-roots the owning CFG at such labels when they are entered from
/// another function.
fn merge_shared_tails(
    items: &mut Vec<LirItem>,
    mut annots: Option<&mut Vec<crate::superopt::Annot>>,
) -> usize {
    const MAX_ITERS: usize = 256;
    const MIN_BYTES: usize = 5;
    let _t_tail = aun_ir::timings::phase_detail("z80::outliner::tail_merge", || {
        format!("{} items", items.len())
    });
    let mut merged = 0usize;

    for _ in 0..MAX_ITERS {
        let hot = analyze_hotness(items);
        let mut labels: HashSet<&str> = HashSet::new();
        let mut runs: Vec<TailRun> = Vec::new();
        {
            let mut cur: Vec<usize> = Vec::new();
            let mut poisoned = false;
            let mut in_inline_asm = false;
            let mut segment = 0usize;
            for (idx, it) in items.iter().enumerate() {
                match it {
                    LirItem::Blank | LirItem::Comment(_) => {}
                    LirItem::Region(region) => match region {
                        LirRegion::AsmBegin => {
                            in_inline_asm = true;
                            poisoned = true;
                        }
                        LirRegion::AsmEnd => {
                            in_inline_asm = false;
                            poisoned = true;
                        }
                        _ => {}
                    },
                    LirItem::Label(l) => {
                        labels.insert(l.as_str());
                        cur.clear();
                        poisoned = in_inline_asm;
                    }
                    LirItem::Org(_) | LirItem::Bndry(_) => {
                        segment += 1;
                        cur.clear();
                        poisoned = in_inline_asm;
                    }
                    LirItem::Equ(_, _) | LirItem::DataBytes(_) | LirItem::DataWords(_) => {
                        cur.clear();
                        poisoned = true;
                    }
                    LirItem::Inst(inst) => {
                        if matches!(inst, LirInst::Raw(_)) {
                            poisoned = true;
                        }
                        cur.push(idx);
                        if is_tail_terminator(inst) {
                            if !poisoned && cur.len() >= 2 && hot.item_fn[idx].is_some() {
                                runs.push(TailRun {
                                    insts: std::mem::take(&mut cur),
                                    segment,
                                });
                            }
                            cur.clear();
                            poisoned = in_inline_asm;
                        }
                    }
                }
            }
        }

        let inst_at = |i: usize| match &items[i] {
            LirItem::Inst(inst) => inst,
            _ => unreachable!(),
        };

        // Bucket tail runs by `(segment, last_inst, second_last_inst)` so only runs sharing at
        // least 2 trailing instructions in the same segment are compared (O(R^2) -> O(R)),
        // while preserving exact `(savings, earliest a, earliest b)` tie-breaking.
        let mut buckets: HashMap<(usize, &LirInst, &LirInst), Vec<usize>> = HashMap::new();
        for (ri, run) in runs.iter().enumerate() {
            let len = run.insts.len();
            let last = inst_at(run.insts[len - 1]);
            let prev = inst_at(run.insts[len - 2]);
            buckets
                .entry((run.segment, last, prev))
                .or_default()
                .push(ri);
        }

        // (savings, earliest_a, earliest_b, victim run, keeper run, common instruction count)
        let mut best: Option<(usize, usize, usize, usize, usize, usize)> = None;
        for group in buckets.values() {
            if group.len() < 2 {
                continue;
            }
            for gi in 0..group.len() {
                let a = group[gi];
                let ra = &runs[a].insts;
                for &b in &group[(gi + 1)..] {
                    let rb = &runs[b].insts;
                    let mut k = 0usize;
                    let mut bytes = 0usize;
                    while k < ra.len() && k < rb.len() {
                        let ia = inst_at(ra[ra.len() - 1 - k]);
                        if ia != inst_at(rb[rb.len() - 1 - k]) {
                            break;
                        }
                        bytes += ia.byte_len();
                        k += 1;
                    }
                    if k < 2 || bytes < MIN_BYTES {
                        continue;
                    }
                    let suffix_hot = |r: &[usize]| r[r.len() - k..].iter().any(|&i| hot.is_hot(i));
                    // A run that is shared in full is only reachable through its label: rewriting it
                    // would leave a `label: jp other` trampoline, so it can only be the keeper.
                    let (full_a, full_b) = (k == ra.len(), k == rb.len());
                    // Pick the copy to rewrite: never a hot one (loop span or loop-hot function).
                    let victim = match (suffix_hot(ra) || full_a, suffix_hot(rb) || full_b) {
                        (true, true) => continue,
                        (true, false) => b,
                        (false, _) => a,
                    };
                    let keeper = if victim == a { b } else { a };
                    let savings = bytes - 3;
                    let better = match best {
                        None => true,
                        Some((bs, ba, bb, ..)) => {
                            savings > bs || (savings == bs && (a, b) < (ba, bb))
                        }
                    };
                    if better {
                        best = Some((savings, a, b, victim, keeper, k));
                    }
                }
            }
        }

        let Some((_, _, _, victim, keeper, k)) = best else {
            break;
        };
        let v_insts = &runs[victim].insts;
        let k_insts = &runs[keeper].insts;
        let v_start = v_insts[v_insts.len() - k];
        let v_end = *v_insts.last().unwrap();
        let k_start = k_insts[k_insts.len() - k];

        // Reuse a label sitting right before the kept suffix, else mint `{fn}_tail<N>`.
        let mut reuse: Option<String> = None;
        let mut p = k_start;
        while p > 0 {
            p -= 1;
            match &items[p] {
                LirItem::Blank | LirItem::Comment(_) => continue,
                LirItem::Label(l) => {
                    reuse = Some(l.clone());
                    break;
                }
                _ => break,
            }
        }
        let (target, insert) = match reuse {
            Some(l) => (l, false),
            None => {
                let fid = hot.item_fn[k_start].expect("tail run has an owning function");
                let base = hot.fn_names[fid]
                    .strip_suffix("__ix")
                    .unwrap_or(&hot.fn_names[fid]);
                let mut n = 9500u32;
                let lbl = loop {
                    let cand = format!("{base}_tail{n}");
                    if !labels.contains(cand.as_str()) {
                        break cand;
                    }
                    n += 1;
                };
                (lbl, true)
            }
        };

        if let Some(a) = annots.as_deref_mut() {
            for (&vi, &ki) in v_insts[v_insts.len() - k..]
                .iter()
                .zip(&k_insts[k_insts.len() - k..])
            {
                a[ki] = crate::superopt::merge_annot(a[ki], a[vi]);
            }
        }

        let mut next: Vec<LirItem> = Vec::with_capacity(items.len() + 1);
        let mut next_annots: Option<Vec<crate::superopt::Annot>> = annots
            .as_deref()
            .map(|_| Vec::with_capacity(items.len() + 1));
        for (idx, it) in items.iter().enumerate() {
            if idx == v_start {
                next.push(LirItem::Inst(LirInst::Jp {
                    cond: None,
                    target: target.clone(),
                }));
                if let Some(na) = next_annots.as_mut() {
                    na.push(crate::superopt::Annot::default());
                }
                continue;
            }
            if idx > v_start && idx <= v_end && matches!(it, LirItem::Inst(_)) {
                continue;
            }
            if idx == k_start && insert {
                next.push(LirItem::Label(target.clone()));
                if let Some(na) = next_annots.as_mut() {
                    na.push(crate::superopt::Annot::default());
                }
            }
            next.push(it.clone());
            if let (Some(na), Some(a)) = (next_annots.as_mut(), annots.as_deref()) {
                na.push(a[idx]);
            }
        }
        *items = next;
        if let (Some(na), Some(a)) = (next_annots, annots.as_deref_mut()) {
            *a = na;
        }
        merged += 1;
    }
    merged
}

fn update_sp_state_lir(inst: &LirInst, sp_depth: &mut isize, sp_unknown: &mut bool) {
    let effects = inst.effects();
    match effects.stack {
        StackEffect::Unknown | StackEffect::Assign => *sp_unknown = true,
        StackEffect::Adjust(delta) if effects.flow == ControlFlow::Next => {
            // This pass tracks whole pushed words. Preserve the old barrier
            // for byte-granular SP arithmetic, even if a later pair balances.
            if delta % 2 == 0 {
                *sp_depth -= isize::from(delta) / 2;
            } else {
                *sp_unknown = true;
            }
        }
        // A call's instruction-local push is undone by its callee's return.
        _ => {}
    }
}

fn collapse_tail_calls_lir(
    items: &mut Vec<LirItem>,
    forbidden_calls: &HashSet<String>,
    mut annots: Option<&mut Vec<crate::superopt::Annot>>,
) {
    let mut drop = vec![false; items.len()];
    let mut in_inline_asm = false;
    let mut sp_depth: isize = 0;
    let mut sp_unknown = false;
    for i in 0..items.len() {
        if drop[i] {
            continue;
        }
        match &items[i] {
            LirItem::Region(region) => {
                if *region == LirRegion::AsmBegin {
                    in_inline_asm = true;
                } else if *region == LirRegion::AsmEnd {
                    in_inline_asm = false;
                }
                continue;
            }
            LirItem::Label(_)
            | LirItem::Org(_)
            | LirItem::Bndry(_)
            | LirItem::Equ(_, _)
            | LirItem::DataBytes(_)
            | LirItem::DataWords(_) => {
                if !in_inline_asm {
                    sp_depth = 0;
                    sp_unknown = false;
                }
                continue;
            }
            LirItem::Blank | LirItem::Comment(_) => continue,
            LirItem::Inst(_) => {}
        }
        if !in_inline_asm
            && let LirItem::Inst(LirInst::Call { cond: None, target }) = &items[i]
            && !forbidden_calls.contains(target.as_str())
            && ((!sp_unknown && sp_depth == 0) || target.starts_with("__aun_out_"))
        {
            let target = target.clone();
            let mut j = i + 1;
            let mut crosses_asm = false;
            while j < items.len() {
                match &items[j] {
                    LirItem::Blank | LirItem::Comment(_) => j += 1,
                    LirItem::Region(region) => {
                        if matches!(region, LirRegion::AsmBegin | LirRegion::AsmEnd) {
                            crosses_asm = true;
                            break;
                        }
                        j += 1;
                    }
                    _ => break,
                }
            }
            if !crosses_asm
                && j < items.len()
                && matches!(items[j], LirItem::Inst(LirInst::Ret(None)))
            {
                items[i] = LirItem::Inst(LirInst::Jp { cond: None, target });
                if let Some(a) = annots.as_deref_mut() {
                    a[i] = crate::superopt::Annot {
                        uses: a[i].uses,
                        live: a[j].live,
                    };
                }
                drop[j] = true;
                continue;
            }
        }
        if let LirItem::Inst(inst) = &items[i] {
            // A callee-cleanup stack-argument extern (`forbidden_calls`) pops its own pushed
            // stack arguments on return, restoring SP balance for subsequent tail calls (#201).
            if !in_inline_asm
                && let LirInst::Call { cond: None, target } = inst
                && forbidden_calls.contains(target.as_str())
            {
                sp_depth = 0;
                sp_unknown = false;
            } else {
                update_sp_state_lir(inst, &mut sp_depth, &mut sp_unknown);
            }
        }
    }
    if drop.iter().any(|&d| d) {
        let mut idx = 0usize;
        items.retain(|_| {
            let keep = !drop[idx];
            idx += 1;
            keep
        });
        if let Some(a) = annots {
            let mut idx = 0usize;
            a.retain(|_| {
                let keep = !drop[idx];
                idx += 1;
                keep
            });
        }
    }
}

#[cfg(test)]
mod tests;
