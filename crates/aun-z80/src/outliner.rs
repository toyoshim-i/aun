//! LIR machine outliner for Z80 code-size compression.
//!
//! Identifies repeated straight-line `LirInst` sequences within single basic blocks,
//! extracts them into shared `__aun_out_<id>` helper routines when net encoded bytes
//! (accounting for `call` overhead + helper `ret`/tail-`jp`) decrease, and collapses
//! trailing `call target; ret` sequences into `jp target`.

use crate::lir::{LirInst, LirItem, Reg16};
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

// Register footprint bits for hoisting legality (`reg_footprint`).
const FP_A: u16 = 1 << 0;
const FP_F: u16 = 1 << 1;
const FP_B: u16 = 1 << 2;
const FP_C: u16 = 1 << 3;
const FP_D: u16 = 1 << 4;
const FP_E: u16 = 1 << 5;
const FP_H: u16 = 1 << 6;
const FP_L: u16 = 1 << 7;
const FP_IX: u16 = 1 << 8;
const FP_IY: u16 = 1 << 9;
const FP_SP: u16 = 1 << 10;
const FP_ALL: u16 = u16::MAX;

fn fp_r8(r: crate::lir::Reg8) -> u16 {
    use crate::lir::Reg8;
    match r {
        Reg8::A => FP_A,
        Reg8::B => FP_B,
        Reg8::C => FP_C,
        Reg8::D => FP_D,
        Reg8::E => FP_E,
        Reg8::H => FP_H,
        Reg8::L => FP_L,
    }
}

fn fp_r16(r: Reg16) -> u16 {
    match r {
        Reg16::BC => FP_B | FP_C,
        Reg16::DE => FP_D | FP_E,
        Reg16::HL => FP_H | FP_L,
        Reg16::SP => FP_SP,
        Reg16::IX => FP_IX,
        Reg16::IY => FP_IY,
        Reg16::AF => FP_A | FP_F,
    }
}

fn fp_idx(r: crate::lir::IndexReg) -> u16 {
    match r {
        crate::lir::IndexReg::IX => FP_IX,
        crate::lir::IndexReg::IY => FP_IY,
    }
}

fn fp_op8(op: &crate::lir::Op8) -> u16 {
    use crate::lir::Op8;
    match op {
        Op8::Reg(r) => fp_r8(*r),
        Op8::Imm(_) => 0,
        Op8::HlInd => FP_H | FP_L,
        Op8::Indexed(r, _) => fp_idx(*r),
    }
}

/// Conservative set of registers an instruction reads or writes (memory is not tracked;
/// calls and anything unusual touch everything).
fn reg_footprint(inst: &LirInst) -> u16 {
    match inst {
        LirInst::Ld8 { dst, src } => fp_r8(*dst) | fp_op8(src),
        LirInst::LdAInd16(r) | LirInst::StInd16A(r) => FP_A | fp_r16(*r),
        LirInst::LdMem8 { dst: r, .. } | LirInst::StMem8 { src: r, .. } => fp_r8(*r),
        LirInst::LdInd8 { reg, src, .. } => fp_idx(*reg) | fp_op8(src),
        LirInst::StHlInd8 { src } => FP_H | FP_L | fp_op8(src),
        LirInst::Ld16Imm { dst: r, .. }
        | LirInst::Ld16Mem { dst: r, .. }
        | LirInst::St16Mem { src: r, .. }
        | LirInst::Inc16(r)
        | LirInst::Dec16(r) => fp_r16(*r),
        LirInst::LdSp(r) => FP_SP | fp_r16(*r),
        LirInst::Alu8 { src, .. } => FP_A | FP_F | fp_op8(src),
        LirInst::Add16 { dst, src } => fp_r16(*dst) | fp_r16(*src) | FP_F,
        LirInst::SbcHl { src } | LirInst::AdcHl { src } => FP_H | FP_L | fp_r16(*src) | FP_F,
        LirInst::Inc8(op)
        | LirInst::Dec8(op)
        | LirInst::Shift8 { target: op, .. }
        | LirInst::Bit { target: op, .. } => fp_op8(op) | FP_F,
        LirInst::Set { target: op, .. } | LirInst::Res { target: op, .. } => fp_op8(op),
        LirInst::Neg
        | LirInst::Cpl
        | LirInst::Rla
        | LirInst::Rra
        | LirInst::Rlca
        | LirInst::Rrca => FP_A | FP_F,
        LirInst::Ccf | LirInst::Scf => FP_F,
        LirInst::Nop => 0,
        LirInst::Ldir | LirInst::Lddr => {
            FP_B | FP_C | FP_D | FP_E | FP_H | FP_L | FP_F
        }
        LirInst::ExDeHl => FP_D | FP_E | FP_H | FP_L,
        LirInst::Push(r) | LirInst::Pop(r) => fp_r16(*r) | FP_SP,
        _ => FP_ALL,
    }
}

/// Destination registers of an immediate load that may become a helper parameter.
fn imm_load_dst(inst: &LirInst) -> Option<u16> {
    match inst {
        LirInst::Ld8 {
            dst,
            src: crate::lir::Op8::Imm(_),
        } => Some(fp_r8(*dst)),
        LirInst::Ld16Imm { dst, .. } if *dst != Reg16::SP => Some(fp_r16(*dst)),
        _ => None,
    }
}

/// Parameterized-outlining view of a window: immediate loads that can be hoisted to the
/// window start (no earlier non-hoisted instruction touches their destination) are left at
/// the call site, so occurrences that differ only in those immediates share one helper.
/// Returns the hoisted offsets and the window key with their values zeroed, or `None` when
/// hoisting would not differ from outlining an exact sub-window (nothing hoisted past a
/// non-hoisted instruction).
fn param_window_key(slice: &[LirInst]) -> Option<(Vec<usize>, Vec<LirInst>)> {
    let mut hoist: Vec<usize> = Vec::new();
    let mut prefix_fp = 0u16;
    let mut crosses = false;
    for (j, inst) in slice.iter().enumerate() {
        if let Some(dst) = imm_load_dst(inst)
            && prefix_fp & dst == 0
        {
            if j != hoist.len() {
                crosses = true;
            }
            hoist.push(j);
        } else {
            prefix_fp |= reg_footprint(inst);
        }
    }
    if !crosses || slice.len() - hoist.len() < 2 {
        return None;
    }
    let key = slice
        .iter()
        .enumerate()
        .map(|(j, inst)| match inst {
            LirInst::Ld8 { dst, .. } if hoist.contains(&j) => LirInst::Ld8 {
                dst: *dst,
                src: crate::lir::Op8::Imm(0),
            },
            LirInst::Ld16Imm { dst, .. } if hoist.contains(&j) => LirInst::Ld16Imm {
                dst: *dst,
                val: crate::lir::SymExpr::Addr(0),
            },
            _ => inst.clone(),
        })
        .collect();
    Some((hoist, key))
}

fn is_stack_balanced(slice: &[LirInst]) -> bool {
    let mut depth: i32 = 0;
    for inst in slice {
        match inst {
            LirInst::Push(_) => depth += 1,
            LirInst::Pop(_) => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0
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
    mut annots: Option<&mut Vec<crate::superopt::Annot>>,
) -> usize {
    if let Some(a) = annots.as_deref_mut() {
        a.resize(items.len(), crate::superopt::Annot::default());
    }
    debug_assert!(helper_prefix.starts_with("__aun_out_"));
    const MIN_LEN: usize = 2;
    const MAX_LEN: usize = 16;
    const MAX_ITERS: usize = 128;

    let mut helpers: Vec<LirItem> = Vec::new();
    let mut helper_id = 0usize;

    for _ in 0..MAX_ITERS {
        let hot = analyze_hotness(items);
        // Partition `items` into contiguous runs of outlinable `LirItem::Inst` elements.
        let mut runs: Vec<(usize, Vec<LirInst>)> = Vec::new();
        let mut idx = 0usize;
        let mut in_inline_asm = false;
        while idx < items.len() {
            if let LirItem::Comment(c) = &items[idx] {
                let t = c.trim();
                if t == "; @aun:asm_begin" {
                    in_inline_asm = true;
                } else if t == "; @aun:asm_end" {
                    in_inline_asm = false;
                }
                idx += 1;
            } else if !in_inline_asm
                && let LirItem::Inst(inst) = &items[idx]
                && is_outlinable(inst, forbidden_calls)
            {
                let start = idx;
                let mut seq = Vec::new();
                while idx < items.len()
                    && let LirItem::Inst(i2) = &items[idx]
                    && is_outlinable(i2, forbidden_calls)
                {
                    seq.push(i2.clone());
                    idx += 1;
                }
                if seq.len() >= MIN_LEN {
                    runs.push((start, seq));
                }
            } else {
                idx += 1;
            }
        }

        if runs.is_empty() {
            break;
        }

        // Count non-overlapping occurrences of each sub-slice of length `MIN_LEN..=MAX_LEN`.
        let mut occs: HashMap<&[LirInst], Vec<usize>> = HashMap::new();
        // Parameterized windows: normalized key -> (hoisted offsets, positions).
        let mut pocc: HashMap<Vec<LirInst>, (Vec<usize>, Vec<usize>)> = HashMap::new();
        for (run_start, run_insts) in &runs {
            let rlen = run_insts.len();
            let max_w = MAX_LEN.min(rlen);
            for w in MIN_LEN..=max_w {
                for off in 0..=(rlen - w) {
                    let slice = &run_insts[off..(off + w)];
                    if !is_stack_balanced(slice) {
                        continue;
                    }
                    let item_pos = *run_start + off;
                    let entry = occs.entry(slice).or_default();
                    if entry.last().is_none_or(|&prev| prev + w <= item_pos) {
                        entry.push(item_pos);
                    }
                    if let Some((hoist, key)) = param_window_key(slice) {
                        let entry = pocc.entry(key).or_insert_with(|| (hoist, Vec::new()));
                        if entry.1.last().is_none_or(|&prev| prev + w <= item_pos) {
                            entry.1.push(item_pos);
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
            /// Window offsets that stay at each call site (hoisted immediate loads).
            hoist: Vec<usize>,
            /// Helper body (the window minus `hoist`).
            seq: Vec<LirInst>,
        }
        let mut best: Option<BestCand> = None;

        let exact = occs
            .into_iter()
            .map(|(slice, positions)| (slice.to_vec(), Vec::new(), positions));
        let param = pocc
            .into_iter()
            .map(|(key, (hoist, positions))| (key, hoist, positions));
        for (window, hoist, positions) in exact.chain(param) {
            let len = window.len();
            let slice: Vec<LirInst> = window
                .into_iter()
                .enumerate()
                .filter(|(j, _)| !hoist.contains(j))
                .map(|(_, inst)| inst)
                .collect();
            // Never outline occurrences inside detected loops or inside loop-hot callees
            // reachable from a loop (avoid +27T call/ret per iteration).
            let positions: Vec<usize> = positions
                .into_iter()
                .filter(|&p| {
                    let end = (p + len).min(hot.in_loop.len());
                    !(p..end).any(|i| hot.is_hot(i))
                })
                .collect();
            if positions.len() < 2 {
                continue;
            }
            let seq_bytes: usize = slice.iter().map(LirInst::byte_len).sum();
            // Suppress tiny <= 5 B fragments even in cold code; require >= 3B net savings for 6..=9B.
            if seq_bytes < 6 {
                continue;
            }
            let ends_with_call = matches!(slice.last(), Some(LirInst::Call { cond: None, .. }));
            let helper_bytes = if ends_with_call {
                seq_bytes
            } else {
                seq_bytes + 1
            };
            let count = positions.len();
            let savings = (count * seq_bytes) as isize - (count * 3 + helper_bytes) as isize;
            let min_savings = if seq_bytes < 10 { 3 } else { 2 };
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
                        std::cmp::Reverse(hoist.len()),
                        len,
                    ) > (
                        b.savings,
                        b.seq_bytes,
                        std::cmp::Reverse(b.positions[0]),
                        std::cmp::Reverse(b.hoist.len()),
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
                    seq: slice,
                });
            }
        }

        let Some(chosen) = best else {
            break;
        };

        let helper_name = format!("{helper_prefix}{helper_id}");
        helper_id += 1;
        let len = chosen.len;

        // Replace non-overlapping occurrences in `items`, keeping hoisted immediate loads
        // (with each occurrence's own values) in front of the call.
        let mut next_items: Vec<LirItem> = Vec::with_capacity(items.len());
        let mut next_annots: Option<Vec<crate::superopt::Annot>> = annots
            .as_deref()
            .map(|_| Vec::with_capacity(items.len()));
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

        // Emit outlined helper body.
        helpers.push(LirItem::Blank);
        helpers.push(LirItem::Label(helper_name));
        if let Some(LirInst::Call {
            cond: None,
            target,
        }) = chosen.seq.last()
        {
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

    if !helpers.is_empty() {
        items.extend(helpers);
        if let Some(a) = annots.as_deref_mut() {
            a.resize(items.len(), crate::superopt::Annot::default());
        }
    }

    // Collapse trailing `call target; ret` -> `jp target`.
    collapse_tail_calls_lir(items, forbidden_calls, annots.as_deref_mut());

    // Share identical `ret` / `jp` tails across blocks and functions (cross-jumping).
    merge_shared_tails(items, annots);

    helper_id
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
                    LirItem::Blank => {}
                    LirItem::Comment(c) => match c.trim() {
                        "; @aun:asm_begin" => {
                            in_inline_asm = true;
                            poisoned = true;
                        }
                        "; @aun:asm_end" => {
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
                    LirItem::Org(_) => {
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

        // (savings, victim run, keeper run, common instruction count)
        let mut best: Option<(usize, usize, usize, usize)> = None;
        for a in 0..runs.len() {
            for b in (a + 1)..runs.len() {
                if runs[a].segment != runs[b].segment {
                    continue;
                }
                let (ra, rb) = (&runs[a].insts, &runs[b].insts);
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
                if best.is_none_or(|(s, ..)| savings > s) {
                    best = Some((savings, victim, keeper, k));
                }
            }
        }

        let Some((_, victim, keeper, k)) = best else {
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
                let base = hot.fn_names[fid].strip_suffix("__ix").unwrap_or(&hot.fn_names[fid]);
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

/// Computes the worst-case additional stack bytes (2 per nested `call __aun_out_*` return
/// address, counting `jp __aun_out_*` tail calls as +0) introduced by outlining.
pub fn max_outlined_stack_bytes(items: &[LirItem]) -> u16 {
    let mut helper_depth: std::collections::HashMap<String, u16> = std::collections::HashMap::new();

    // Pass 1 (fixed point): compute max stack depth within each `__aun_out_*` helper body
    // (note that helpers are appended at the end of `items`, after user functions).
    let mut changed = true;
    while changed {
        changed = false;
        let mut cur_helper: Option<String> = None;
        let mut cur_max: u16 = 0;
        let flush = |h: Option<String>,
                     mx: u16,
                     map: &mut std::collections::HashMap<String, u16>,
                     ch: &mut bool| {
            if let Some(name) = h
                && map.get(&name).copied().unwrap_or(0) < mx
            {
                map.insert(name, mx);
                *ch = true;
            }
        };
        for it in items {
            match it {
                LirItem::Label(l) => {
                    flush(cur_helper.take(), cur_max, &mut helper_depth, &mut changed);
                    if l.starts_with("__aun_out_") {
                        cur_helper = Some(l.clone());
                        cur_max = helper_depth.get(l).copied().unwrap_or(0);
                    }
                }
                LirItem::Inst(LirInst::Call { target, .. }) if cur_helper.is_some() => {
                    let sub = if target.starts_with("__aun_out_") {
                        helper_depth.get(target).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    cur_max = cur_max.max(2u16.saturating_add(sub));
                }
                LirItem::Inst(LirInst::Jp { target, .. })
                    if cur_helper.is_some() && target.starts_with("__aun_out_") =>
                {
                    let sub = helper_depth.get(target).copied().unwrap_or(0);
                    cur_max = cur_max.max(sub);
                }
                _ => {}
            }
        }
        flush(cur_helper, cur_max, &mut helper_depth, &mut changed);
    }

    // Pass 2: compute max outlined stack depth reachable from non-helper functions.
    let mut top_max: u16 = 0;
    let mut in_helper = false;
    for it in items {
        match it {
            LirItem::Label(l) => in_helper = l.starts_with("__aun_out_"),
            LirItem::Inst(LirInst::Call { target, .. })
                if !in_helper && target.starts_with("__aun_out_") =>
            {
                let d = 2u16.saturating_add(helper_depth.get(target).copied().unwrap_or(0));
                top_max = top_max.max(d);
            }
            LirItem::Inst(LirInst::Jp { target, .. })
                if !in_helper && target.starts_with("__aun_out_") =>
            {
                top_max = top_max.max(helper_depth.get(target).copied().unwrap_or(0));
            }
            _ => {}
        }
    }
    top_max
}

fn update_sp_state_lir(inst: &LirInst, sp_depth: &mut isize, sp_unknown: &mut bool) {
    match inst {
        LirInst::Push(_) => *sp_depth += 1,
        LirInst::Pop(_) => *sp_depth -= 1,
        LirInst::LdSp(_) | LirInst::Raw(_) => *sp_unknown = true,
        LirInst::Inc16(r)
        | LirInst::Dec16(r)
        | LirInst::Ld16Imm { dst: r, .. }
        | LirInst::Ld16Mem { dst: r, .. }
        | LirInst::Add16 { dst: r, .. }
            if *r == Reg16::SP =>
        {
            *sp_unknown = true;
        }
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
            LirItem::Comment(c) => {
                let t = c.trim();
                if t == "; @aun:asm_begin" {
                    in_inline_asm = true;
                } else if t == "; @aun:asm_end" {
                    in_inline_asm = false;
                }
                continue;
            }
            LirItem::Label(_)
            | LirItem::Org(_)
            | LirItem::Equ(_, _)
            | LirItem::DataBytes(_)
            | LirItem::DataWords(_) => {
                if !in_inline_asm {
                    sp_depth = 0;
                    sp_unknown = false;
                }
                continue;
            }
            LirItem::Blank => continue,
            LirItem::Inst(_) => {}
        }
        if !in_inline_asm
            && !sp_unknown
            && sp_depth == 0
            && let LirItem::Inst(LirInst::Call {
                cond: None,
                target,
            }) = &items[i]
            && !forbidden_calls.contains(target.as_str())
        {
            let target = target.clone();
            let mut j = i + 1;
            let mut crosses_asm = false;
            while j < items.len() {
                match &items[j] {
                    LirItem::Blank => j += 1,
                    LirItem::Comment(c) => {
                        if matches!(c.trim(), "; @aun:asm_begin" | "; @aun:asm_end") {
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
                items[i] = LirItem::Inst(LirInst::Jp {
                    cond: None,
                    target,
                });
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
            update_sp_state_lir(inst, &mut sp_depth, &mut sp_unknown);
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
mod tests {
    use super::*;
    use crate::lir::{parse_zilog_to_lir, LirItem};

    #[test]
    fn outlines_repeated_sequences_and_tail_calls_helpers() {
        let asm = "\
fn_a:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ret
fn_b:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ld a, 5
    ret
";
        let mut items = parse_zilog_to_lir(asm);
        let helpers = outline_lir(&mut items);
        assert!(helpers >= 1);
        assert!(items.iter().any(|it| matches!(it, LirItem::Label(l) if l == "__aun_out_0")));
        // fn_a's trailing `call __aun_out_0; ret` collapses into `jp __aun_out_0`!
        assert!(items.iter().any(|it| matches!(
            it,
            LirItem::Inst(LirInst::Jp { cond: None, target }) if target == "__aun_out_0"
        )));
    }

    #[test]
    fn never_outlines_push_pop_branches_or_port_io() {
        let asm = "\
fn_a:
    push hl
    ld a, 1
    out (0x44), a
    pop hl
    ret
fn_b:
    push hl
    ld a, 1
    out (0x44), a
    pop hl
    ret
";
        let mut items = parse_zilog_to_lir(asm);
        let helpers = outline_lir(&mut items);
        assert_eq!(helpers, 0);
    }

    #[test]
    fn outlines_balanced_push_pop_and_rejects_unbalanced() {
        let balanced = "\
fn_a:
    push ix
    pop de
    add hl, de
    ld a, (hl)
    or a
    ld d, a
    ld e, 0x10
    add hl, de
    ld b, a
    ret
fn_b:
    push ix
    pop de
    add hl, de
    ld a, (hl)
    or a
    ld d, a
    ld e, 0x10
    add hl, de
    inc (hl)
    ret
fn_c:
    push ix
    pop de
    add hl, de
    ld a, (hl)
    or a
    ld d, a
    ld e, 0x10
    add hl, de
    ld (hl), 1
    ret
";
        let mut items = parse_zilog_to_lir(balanced);
        let helpers = outline_lir(&mut items);
        assert!(helpers >= 1, "balanced push/pop sequence should outline:\n{items:?}");

        let unbalanced = "\
fn_a:
    push hl
    ld a, 1
    di
    pop hl
    ret
fn_b:
    push hl
    ld a, 1
    ei
    pop hl
    ret
";
        let mut items_u = parse_zilog_to_lir(unbalanced);
        let helpers_u = outline_lir(&mut items_u);
        assert_eq!(helpers_u, 0, "unbalanced push/pop run must not outline:\n{items_u:?}");
    }

    #[test]
    fn collapse_tail_calls_respects_inline_asm_and_unbalanced_stack() {
        let src = "\
f_unbal:
    push hl
    call _callee
    ret
f_asm:
; @aun:asm_begin
    push hl
    call _callee2
; @aun:asm_end
    ret
f_ok:
    call _callee3
    ret
";
        let mut items = parse_zilog_to_lir(src);
        let helpers = outline_lir(&mut items);
        assert_eq!(helpers, 0);
        collapse_tail_calls_lir(&mut items, &HashSet::new(), None);
        let formatted: Vec<String> = items
            .iter()
            .filter_map(|it| match it {
                LirItem::Inst(i) => Some(i.format_zilog()),
                _ => None,
            })
            .collect();
        let joined = formatted.join("\n");
        assert!(joined.contains("call _callee\n"), "unbalanced call preserved:\n{joined}");
        assert!(joined.contains("call _callee2\n"), "inline asm call preserved:\n{joined}");
        assert!(joined.contains("jp _callee3\n") || joined.ends_with("jp _callee3"), "normal call folded:\n{joined}");
    }

    #[test]
    fn skips_tiny_loop_sequences_and_never_nests_outlined_calls() {
        // Repeated 4-byte pair inside a backward-branched loop (savings = 3*4 - (3*3 + 5) ...
        // wait: 3 occurrences * 4B = 12B vs 3*3 + 5 = 14B; test 4 occurrences * 4B = 16B -> savings = 4 < 6).
        // Outside a loop, savings = 4 >= 2 outlines cleanly; inside a loop, it must NOT outline.
        let loop_asm = "\
hot_fn:
hot_fn_bb0:
    ld l, (ix + 2)
    ld e, (ix + 3)
    ld l, (ix + 2)
    ld e, (ix + 3)
    ld l, (ix + 2)
    ld e, (ix + 3)
    ld l, (ix + 2)
    ld e, (ix + 3)
    djnz hot_fn_bb0
    ret
";
        let mut loop_items = parse_zilog_to_lir(loop_asm);
        assert_eq!(
            outline_lir(&mut loop_items),
            0,
            "small sequence saving < 6B inside loop should not pay +27T call overhead"
        );

        let cold_asm = "\
cold_a:
    ld l, (ix + 2)
    ld e, (ix + 3)
    ld h, (ix + 4)
    ld d, (ix + 5)
    ret
cold_b:
    ld l, (ix + 2)
    ld e, (ix + 3)
    ld h, (ix + 4)
    ld d, (ix + 5)
    ret
cold_c:
    ld l, (ix + 2)
    ld e, (ix + 3)
    ld h, (ix + 4)
    ld d, (ix + 5)
    ret
cold_d:
    ld l, (ix + 2)
    ld e, (ix + 3)
    ld h, (ix + 4)
    ld d, (ix + 5)
    ret
";
        let mut cold_items = parse_zilog_to_lir(cold_asm);
        assert_eq!(outline_lir(&mut cold_items), 1);

        // Cold 9B snippets now outline cleanly with >= 3B net savings, whereas <= 5B snippets do not.
        let small_cold_asm = "\
cold_9a:
    ld l, (ix + 2)
    ld h, (ix + 3)
    ld a, (ix + 4)
    ret
cold_9b:
    ld l, (ix + 2)
    ld h, (ix + 3)
    ld a, (ix + 4)
    ret
cold_9c:
    ld l, (ix + 2)
    ld h, (ix + 3)
    ld a, (ix + 4)
    ret
cold_9d:
    ld l, (ix + 2)
    ld h, (ix + 3)
    ld a, (ix + 4)
    ret
";
        let mut small_cold_items = parse_zilog_to_lir(small_cold_asm);
        assert_eq!(
            outline_lir(&mut small_cold_items),
            1,
            "repeated 9B cold fragments should outline cleanly"
        );

        let tiny_5b_asm = "\
cold_5a:
    ld l, (ix + 2)
    ld h, l
    xor a
    ret
cold_5b:
    ld l, (ix + 2)
    ld h, l
    xor a
    ret
cold_5c:
    ld l, (ix + 2)
    ld h, l
    xor a
    ret
cold_5d:
    ld l, (ix + 2)
    ld h, l
    xor a
    ret
";
        let mut tiny_5b_items = parse_zilog_to_lir(tiny_5b_asm);
        assert_eq!(
            outline_lir(&mut tiny_5b_items),
            0,
            "trivial <= 5B fragments should not be outlined even in cold code"
        );

        // Even with larger repeated blocks containing an earlier `__aun_out_0` call, a second
        // outline pass must never pull `call __aun_out_0` inside another `__aun_out_*` helper.
        let nested_asm = "\
f1:
    ld a, (0xC000)
    add a, 0x05
    ld d, a
    ld e, 0x01
    call _ext_a
    ld (0xC001), a
    add a, 0x02
    ld (0xC002), a
    ret
f2:
    ld a, (0xC000)
    add a, 0x05
    ld d, a
    ld e, 0x01
    call _ext_a
    ld (0xC001), a
    add a, 0x02
    ld (0xC002), a
    ret
f3:
    ld a, (0xC000)
    add a, 0x05
    ld d, a
    ld e, 0x01
    call _ext_a
    ld (0xC001), a
    add a, 0x02
    ld (0xC002), a
    ret
";
        let mut nested_items = parse_zilog_to_lir(nested_asm);
        outline_lir(&mut nested_items);
        let mut in_helper = false;
        for it in &nested_items {
            match it {
                LirItem::Label(l) => in_helper = l.starts_with("__aun_out_"),
                LirItem::Inst(LirInst::Call { target, .. }) if in_helper => {
                    assert!(
                        !target.starts_with("__aun_out_"),
                        "outlined helper must not call another __aun_out_* helper: {target}"
                    );
                }
                _ => {}
            }
        }
    }

    #[test]
    fn skips_large_loops_across_intra_fn_labels_outlines_only_cold_and_skips_4b_pairs() {
        // Large repeated sequence inside a loop containing intra-function `_cmp_0` / `_sk_0`
        // labels must NOT be outlined, while cold occurrences in separate functions outline cleanly.
        let mixed_asm = "\
hot_loop:
hot_loop_bb0:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
hot_loop_cmp_0:
    ld (ix + 1), l
    ld (ix + 2), h
hot_loop_sk_0:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    djnz hot_loop_bb0
    ret
cold_x:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ret
cold_y:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ld a, 1
    ret
";
        let mut mixed_items = parse_zilog_to_lir(mixed_asm);
        let helpers = outline_lir(&mut mixed_items);
        assert_eq!(helpers, 1);
        let outlined_calls: usize = mixed_items
            .iter()
            .filter(|it| matches!(it, LirItem::Inst(LirInst::Call { target, .. } | LirInst::Jp { target, .. }) if target == "__aun_out_0"))
            .count();
        assert_eq!(
            outlined_calls, 2,
            "only cold occurrences (cold_x, cold_y) should be outlined; loop body untouched:\n{mixed_items:?}"
        );

        // Tiny 4-byte `srl h; rr l` repeated outside any loop must NOT be outlined.
        let mut tiny_asm = String::from("shifts:\n");
        for sep in ["inc a", "inc b", "inc c", "inc d", "inc e", "dec a"] {
            tiny_asm.push_str("    srl h\n    rr l\n");
            tiny_asm.push_str(&format!("    {sep}\n"));
        }
        tiny_asm.push_str("    ret\n");
        let mut tiny_items = parse_zilog_to_lir(&tiny_asm);
        assert_eq!(
            outline_lir(&mut tiny_items),
            0,
            "tiny <= 9B fragments should never be outlined"
        );
    }

    #[test]
    fn propagates_loop_hot_along_call_and_tail_jp_edges_while_outlining_cold() {
        let asm = "\
physics_step_frame:
    ld b, 4
physics_step_frame_bb0:
    call step_ball_substep
    djnz physics_step_frame_bb0
    ret
step_ball_substep:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    call sync_ball_px
    jp collide_hull
sync_ball_px:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ret
collide_hull:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ret
cold_init_a:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ret
cold_init_b:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ld a, 1
    ret
";
        let mut items = parse_zilog_to_lir(asm);
        let helpers = outline_lir(&mut items);
        assert_eq!(helpers, 1, "only cold duplicates should outline");
        let outlined_calls: usize = items
            .iter()
            .filter(|it| {
                matches!(
                    it,
                    LirItem::Inst(LirInst::Call { target, .. } | LirInst::Jp { target, .. })
                        if target == "__aun_out_0"
                )
            })
            .count();
        assert_eq!(
            outlined_calls, 2,
            "loop-hot callees must not outline, only cold_init_a/b:\n{items:?}"
        );
    }

    #[test]
    fn forbidden_calls_prevents_outlining_and_tail_collapsing_stack_arg_extern() {
        let asm = "\
stage_a:
    ld a, 5
    push af
    inc sp
    ld hl, 0xEC00
    call _stack_callee
    ld a, (0xC000)
    or a
    ld b, 1
    ld c, 2
    ld d, 3
    ret
stage_b:
    ld a, 5
    push af
    inc sp
    ld hl, 0xEC00
    call _stack_callee
    ld a, (0xC000)
    or a
    ld b, 1
    ld c, 2
    ld d, 3
    ret
tail_caller:
    call _stack_callee
    ret
";
        let mut items = parse_zilog_to_lir(asm);
        let mut forbidden = HashSet::new();
        forbidden.insert("_stack_callee".to_string());
        outline_lir_with_forbidden_calls(&mut items, &forbidden);
        let in_helper = items
            .iter()
            .skip_while(|it| !matches!(it, LirItem::Label(l) if l.starts_with("__aun_out_")))
            .any(|it| {
                matches!(
                    it,
                    LirItem::Inst(LirInst::Call { target, .. } | LirInst::Jp { target, .. })
                        if target == "_stack_callee"
                )
            });
        assert!(
            !in_helper,
            "outlined helpers must not contain call/jp to stack-arg callee:\n{items:?}"
        );
        let tail_preserved = items
            .windows(2)
            .any(|w| {
                matches!(
                    (&w[0], &w[1]),
                    (
                        LirItem::Inst(LirInst::Call { target, .. }),
                        LirItem::Inst(LirInst::Ret(None))
                    ) if target == "_stack_callee"
                )
            });
        assert!(
            tail_preserved,
            "stack-arg call followed by ret must not tail-collapse to jp:\n{items:?}"
        );
    }

    #[test]
    fn main_event_loop_retains_cold_outlining_while_inner_loop_stays_hot() {
        let asm = "\
main:
    jr main_loop
main_loop:
    call _hw_vsync
    ld b, 4
main_inner:
    call inner_hot
    djnz main_inner
    call ui_screen_a
    call ui_screen_b
    jp main_loop
inner_hot:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ret
ui_screen_a:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ret
ui_screen_b:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ld a, 1
    ret
";
        let mut items = parse_zilog_to_lir(asm);
        let helpers = outline_lir(&mut items);
        assert_eq!(helpers, 1, "cold ui handlers must outline even from main event loop");
        let outlined_calls: usize = items
            .iter()
            .filter(|it| {
                matches!(
                    it,
                    LirItem::Inst(LirInst::Call { target, .. } | LirInst::Jp { target, .. })
                        if target == "__aun_out_0"
                )
            })
            .count();
        assert_eq!(
            outlined_calls, 2,
            "only ui_screen_a and ui_screen_b should outline; inner_hot stays hot:\n{items:?}"
        );
    }

    #[test]
    fn issue60_backward_tail_ret_jump_does_not_mark_cold_branches_in_loop() {
        // A shared early-return label (`fn_ret_0`) placed before cold branches (from
        // `merge_ret_tails`) creates a backward `jp fn_ret_0` with no path back to the jump,
        // so intervening cold branches must remain outlinable.
        let asm = "\
fn_tail:
    ld a, (0xC000)
    or a
    jr z, fn_tail_branch_b
fn_tail_ret:
    ret
fn_tail_branch_b:
    ld l, (ix + 2)
    ld h, (ix + 3)
    ld a, (ix + 4)
    ld b, 0x55
    ld (0xC001), a
    jp fn_tail_ret
other_cold:
    ld l, (ix + 2)
    ld h, (ix + 3)
    ld a, (ix + 4)
    ld b, 0x55
    ld (0xC002), a
    ret
";
        let mut items = parse_zilog_to_lir(asm);
        let helpers = outline_lir(&mut items);
        assert_eq!(
            helpers, 1,
            "backward jump to shared ret must not poison cold outliner:\n{items:?}"
        );
    }

    #[test]
    fn shares_identical_cold_epilogue_across_functions() {
        let asm = "\
fn_a:
    ld a, (0xC000)
    ld (0xC010), a
    call leave_crit
    pop ix
    ret
fn_b:
    ld a, (0xC001)
    ld (0xC011), a
    call leave_crit
    pop ix
    ret
";
        let mut items = parse_zilog_to_lir(asm);
        let merged = merge_shared_tails(&mut items, None);
        assert_eq!(merged, 1, "{items:?}");
        let text = crate::lir::format_zilog_lir(&items);
        assert!(text.contains("jp fn_b_tail9500"), "{text}");
        assert_eq!(text.matches("call leave_crit").count(), 1, "{text}");
        let bytes: usize = items.iter().map(LirItem::byte_len).sum();
        let orig: usize = parse_zilog_to_lir(asm).iter().map(LirItem::byte_len).sum();
        assert_eq!(orig - bytes, 3, "6B epilogue replaced by a 3B jp:\n{text}");
    }

    #[test]
    fn keeps_shared_tail_copies_in_hot_code() {
        // `hot_fn` is called from a loop, so rewriting its copy would add a `jp` per call;
        // `cold_fn`'s copy is the one rewritten instead.
        let asm = "\
main_like:
    ld b, 4
main_like_bb1:
    call hot_fn
    djnz main_like_bb1
    ret
hot_fn:
    ld a, (0xC000)
    ld (0xC010), a
    call leave_crit
    pop ix
    ret
cold_fn:
    ld a, (0xC001)
    ld (0xC011), a
    call leave_crit
    pop ix
    ret
";
        let mut items = parse_zilog_to_lir(asm);
        assert_eq!(merge_shared_tails(&mut items, None), 1);
        let text = crate::lir::format_zilog_lir(&items);
        assert!(text.contains("jp hot_fn_tail9500"), "{text}");

        // With both copies hot, nothing is rewritten.
        let asm_hot = asm.replace("    ret\ncold_fn:", "    call cold_fn\n    ret\ncold_fn:")
            .replace("    call hot_fn\n", "    call hot_fn\n    call cold_fn\n");
        let mut items = parse_zilog_to_lir(&asm_hot);
        assert_eq!(merge_shared_tails(&mut items, None), 0, "{items:?}");
    }

    #[test]
    fn event_loop_with_out_of_line_branch_keeps_only_inner_loop_hot() {
        // The outer back edge is laid out before a scene-transition branch.
        // The inner loop must not absorb that outer cycle when walking the CFG.
        let src = r#"main:
main_bb0:
 call tick
 ld a, (0x9000)
 or a
 jp z, main_bb4
 ld b, 4
main_bb1:
 call compute
 djnz main_bb1
main_bb2:
 jp main_bb0
main_bb4:
 call reset
 jp main_bb2
tick:
 ret
reset:
 ret
compute:
 ret
"#;
        let items = parse_zilog_to_lir(src);
        let hot = analyze_hotness(&items);
        for name in ["tick", "reset"] {
            let f = hot.fn_names.iter().position(|n| n == name).unwrap();
            assert!(
                !hot.loop_hot[f],
                "{name} is an event-loop callee, not an inner-loop callee"
            );
        }
        let f = hot.fn_names.iter().position(|n| n == "compute").unwrap();
        assert!(hot.loop_hot[f], "inner counted loop must stay hot");
    }

    #[test]
    fn bounded_main_loop_with_external_call_stays_hot() {
        let src = r#"main:
 ld b, 4
main_bb0:
 call _write_pixel
 call compute
 djnz main_bb0
 ret
compute:
 ret
"#;
        let items = parse_zilog_to_lir(src);
        let hot = analyze_hotness(&items);
        let f = hot.fn_names.iter().position(|n| n == "compute").unwrap();
        assert!(
            hot.loop_hot[f],
            "an external call does not make a bounded loop an event loop"
        );
    }

    #[test]
    fn header_tested_main_loop_with_external_call_stays_hot() {
        let src = r#"main:
main_bb0:
 ld a, (0x9000)
 or a
 jp z, main_bb2
 call _write_pixel
 call compute
 jp main_bb0
main_bb2:
 ret
compute:
 ret
"#;
        let items = parse_zilog_to_lir(src);
        let hot = analyze_hotness(&items);
        let f = hot.fn_names.iter().position(|n| n == "compute").unwrap();
        assert!(hot.loop_hot[f], "header-tested computation must stay hot");
    }

    #[test]
    fn computation_loop_header_can_be_laid_out_after_its_latch() {
        let src = r#"main:
 ld b, 4
 jp main_bb2
main_bb1:
 call compute
 djnz main_bb2
 ret
main_bb2:
 ld a, (0x9000)
 or a
 jp nz, main_bb1
 ret
compute:
 ret
"#;
        let items = parse_zilog_to_lir(src);
        let hot = analyze_hotness(&items);
        let f = hot.fn_names.iter().position(|n| n == "compute").unwrap();
        assert!(
            hot.loop_hot[f],
            "natural back edges need not be textual backward branches"
        );
    }

    #[test]
    fn event_loop_continue_edges_share_one_region() {
        let src = r#"main:
main_bb0:
    call tick
    ld a, (0x9000)
    or a
    jp z, main_bb2
    call reset
    jp main_bb0
main_bb2:
    call scene
    jp main_bb0
tick:
    ret
reset:
    ret
scene:
    ret
"#;
        let items = parse_zilog_to_lir(src);
        let hot = analyze_hotness(&items);
        for name in ["tick", "reset", "scene"] {
            let f = hot.fn_names.iter().position(|n| n == name).unwrap();
            assert!(!hot.loop_hot[f], "{name}: continue arms belong to one event loop");
        }
    }

    #[test]
    fn out_of_line_loop_stub_marks_callee_loop_hot() {
        // The call sits in a stub laid out after the loop's `djnz` that jumps back into the
        // loop; its callee must count as loop-hot even though the call is outside the
        // textual `[header, back edge]` span.
        let asm = "\
isr:
    ld b, 9
isr_bb1:
    ld a, (hl)
    or a
    jp nz, __scan_cold_save_isr_1
isr_bb2:
    inc hl
    djnz isr_bb1
    jr isr_bb3
__scan_cold_save_isr_1:
    push bc
    call step
    pop bc
__scan_reenter_isr_1:
    jr isr_bb2
isr_bb3:
    ret
step:
    ld a, 1
    ret
";
        let items = parse_zilog_to_lir(asm);
        let hot = analyze_hotness(&items);
        let step = hot.fn_names.iter().position(|n| n == "step").unwrap();
        assert!(hot.loop_hot[step], "callee of out-of-line loop stub must be loop-hot");
    }

    #[test]
    fn parameterized_outlining_hoists_differing_immediate_loads() {
        // The three copies differ only in the immediate loaded into A mid-sequence. A is not
        // touched before that load, so it stays at each call site and one helper is shared.
        let body = |imm: &str| {
            format!(
                "    ld e, (hl)\n    inc hl\n    ld a, {imm}\n    add a, e\n    ld (0xC000), a\n    ld (0xC002), hl\n    ret\n"
            )
        };
        let asm = format!(
            "fn_a:\n{}fn_b:\n{}fn_c:\n{}",
            body("0x11"),
            body("0x22"),
            body("0x33")
        );
        let mut items = parse_zilog_to_lir(&asm);
        let orig: usize = items.iter().map(LirItem::byte_len).sum();
        assert_eq!(outline_lir(&mut items), 1);
        let text = crate::lir::format_zilog_lir(&items);
        for imm in ["0x11", "0x22", "0x33"] {
            assert!(text.contains(&format!("ld a, {imm}")), "{imm} must stay at its call site:\n{text}");
        }
        let helper = text.split("__aun_out_0:").nth(1).expect("helper emitted");
        assert!(!helper.contains("ld a,"), "hoisted loads must not be in the helper:\n{text}");
        assert!(helper.contains("ld e, (hl)") && helper.contains("add a, e"), "{text}");
        let now: usize = items.iter().map(LirItem::byte_len).sum();
        assert!(now < orig, "expected a size win ({orig} -> {now}):\n{text}");
    }

    #[test]
    fn param_window_key_refuses_hoisting_past_a_use_of_the_register() {
        // `ld e, a` reads A before `ld a, 0x05`, so the load cannot move to the window start.
        let items = parse_zilog_to_lir("    ld e, a\n    ld a, 0x05\n    add a, e\n");
        let insts: Vec<LirInst> = items
            .into_iter()
            .filter_map(|it| match it {
                LirItem::Inst(i) => Some(i),
                _ => None,
            })
            .collect();
        assert!(param_window_key(&insts).is_none());
        // A leading immediate load is just an exact sub-window; nothing to parameterize.
        let items = parse_zilog_to_lir("    ld a, 0x05\n    add a, e\n    ld (0xC000), a\n");
        let insts: Vec<LirInst> = items
            .into_iter()
            .filter_map(|it| match it {
                LirItem::Inst(i) => Some(i),
                _ => None,
            })
            .collect();
        assert!(param_window_key(&insts).is_none());
    }

    #[test]
    fn issue92_superopt_after_outliner_preserves_cross_site_outlining() {
        // Both functions share an identical 11-byte sequence, but `d` is dead after `fn_a`
        // and live after `fn_b`. Running superopt first rewrites only `fn_a` (`ld d, c; ld a, 3;
        // sub d` -> `ld a, 3; sub c`), breaking sequence identity for the outliner. Running
        // outliner first keeps the helper and shrinks total size.
        let asm = "\
fn_a:
    ld d, c
    ld a, 0x03
    sub d
    ld (0xC000), a
    ld a, 0x05
    ld (0xC001), a
    ld (0xC002), a
    ret ; @live=a
fn_b:
    ld d, c
    ld a, 0x03
    sub d
    ld (0xC000), a
    ld a, 0x05
    ld (0xC001), a
    ld (0xC003), a
    ret ; @live=a,d
";
        let mut items_before = parse_zilog_to_lir(asm);
        let mut annots_before = crate::superopt::parse_annotations(asm);
        crate::superopt::optimize_lir(&mut items_before, &mut annots_before);
        let helpers_before = outline_lir(&mut items_before);

        let mut items_after = parse_zilog_to_lir(asm);
        let mut annots_after = crate::superopt::parse_annotations(asm);
        let helpers_after = outline_lir_with_options_and_annots(
            &mut items_after,
            &HashSet::new(),
            "__aun_out_",
            Some(&mut annots_after),
        );
        crate::superopt::optimize_lir(&mut items_after, &mut annots_after);

        assert_eq!(helpers_before, 0, "superopt-first diverges the two sites");
        assert_eq!(helpers_after, 1, "outliner-first preserves cross-site outlining");
        let bytes_before: usize = items_before.iter().map(LirItem::byte_len).sum();
        let bytes_after: usize = items_after.iter().map(LirItem::byte_len).sum();
        assert!(
            bytes_after < bytes_before,
            "expected outliner-first ({bytes_after} B) < superopt-first ({bytes_before} B)"
        );
    }

    #[test]
    fn issue92_merge_shared_tails_merges_live_annotations_for_superopt() {
        // `fn_a` leaves `d` dead on return, while `fn_b` keeps `d` live. After cross-jumping
        // merges their identical tails, the kept `ret` must carry the union `@live=a,d` so
        // superopt does not drop `ld d, c` and corrupt `fn_b`'s return state.
        let asm = "\
fn_a:
    ld b, 0x01
    ld d, c
    ld a, 0x03
    sub d
    ld (0xC000), a
    ret ; @live=a
fn_b:
    ld b, 0x02
    ld d, c
    ld a, 0x03
    sub d
    ld (0xC000), a
    ret ; @live=a,d
";
        let mut items = parse_zilog_to_lir(asm);
        let mut annots = crate::superopt::parse_annotations(asm);
        let merged = merge_shared_tails(&mut items, Some(&mut annots));
        assert_eq!(merged, 1);
        let rewrites = crate::superopt::optimize_lir(&mut items, &mut annots);
        let text = crate::lir::format_zilog_lir(&items);
        assert_eq!(
            rewrites, 0,
            "superopt must not clobber D live in fn_b across shared tail:\n{text}"
        );
        assert!(text.contains("ld d, c"), "ld d, c must be preserved:\n{text}");
    }
}
