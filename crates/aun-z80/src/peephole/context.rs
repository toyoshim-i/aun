//! Shared inter-procedural callee summaries and per-chunk analysis context for Z80 peepholes.
//!
//! Consolidates the whole-module callee summaries (previously split across `size_peep.rs` and
//! `hal_cleanups_ext.rs`) and caches per-chunk `RuleKind` views, function spans, and Uchiguri
//! base resolution in [`PeepholeFnContext`] so passes avoid repeated `rule_view` / span scans.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use super::index_copy::{collect_fn_spans, known_runtime_call_abi};
use super::liveness::{build_label_pos, is_overwritten_on_entry};
use super::{RuleKind, detect_uchiguri_base, rule_view};
use crate::lir::{
    ControlFlow, InstEffects, LirInst, LirItem, LirLine, LirRegion, MemoryAddress, MemoryKind,
    Reg8, Reg16, RegSet, SymExpr,
};

/// Whole-module callee clobber, register-preservation, and entry-dead-register summaries
/// precomputed before per-function parallel peephole splits the LIR stream (#732, #775).
#[derive(Debug, Clone, Default)]
pub(crate) struct ModuleCalleeSummaries {
    pub fn_clobbers: HashMap<String, RegSet>,
    pub fn_kills_a: HashSet<String>,
    /// Registers preserved (neither read, written, nor live-out on `ret`) by local leaf callees.
    pub fn_preserves_regs: HashMap<String, RegSet>,
    /// Local functions that provably never read `H` or `L` as an entry input (#742 C4/C1).
    pub fn_no_hl_input: HashSet<String>,
    /// Local functions that transitively perform zero non-stack memory writes (#742 A3/A1).
    pub fn_no_mem_write: HashSet<String>,
    /// Per-callee entry dead-register bitmasks (`a=1, b=2, c=4, d=8, e=16, h=32, l=64`).
    pub fn_entry_dead_mask: HashMap<String, u8>,
    /// `true` when full post-Stage-1 summaries (`fn_clobbers`/`fn_preserves_regs`/etc.) are
    /// populated; `false` during Stage 1 when only `fn_entry_dead_mask` is precomputed.
    pub has_full_summaries: bool,
}

/// Incremental callee summary extracted from a single Stage-1-optimized function for
/// wave-parallel `VmirCostProbe` propagation without appending raw callee bodies (#1016).
#[derive(Debug, Clone, Default)]
pub(crate) struct SingleFnSummary {
    pub clobbers: Vec<(String, RegSet)>,
    pub kills_a: Vec<String>,
    pub preserves_regs: Vec<(String, RegSet)>,
    pub no_hl_input: Vec<String>,
    pub no_mem_write: Vec<String>,
    pub entry_dead_mask: Vec<(String, u8)>,
}

impl ModuleCalleeSummaries {
    /// Creates an empty full-summary table ready for incremental bottom-up wave merges (#1016).
    pub(crate) fn new_full() -> Self {
        Self {
            has_full_summaries: true,
            ..Self::default()
        }
    }

    /// Builds a Stage-1 summary carrying only per-callee entry dead-register bitmasks.
    pub(crate) fn entry_dead_only(fn_entry_dead_mask: HashMap<String, u8>) -> Arc<Self> {
        Arc::new(Self {
            fn_entry_dead_mask,
            has_full_summaries: false,
            ..Self::default()
        })
    }

    /// Merges a single finalized function's post-Stage-1 summary into the shared table.
    pub(crate) fn merge(&mut self, s: SingleFnSummary) {
        self.has_full_summaries = true;
        for (name, mask) in s.clobbers {
            self.fn_clobbers.insert(name, mask);
        }
        for name in s.kills_a {
            self.fn_kills_a.insert(name);
        }
        for (name, mask) in s.preserves_regs {
            self.fn_preserves_regs.insert(name, mask);
        }
        for name in s.no_hl_input {
            self.fn_no_hl_input.insert(name);
        }
        for name in s.no_mem_write {
            self.fn_no_mem_write.insert(name);
        }
        for (name, mask) in s.entry_dead_mask {
            self.fn_entry_dead_mask.insert(name, mask);
        }
    }
}

thread_local! {
    /// Active whole-module summaries scoped across a parallel Stage-1 or Stage-2 chunk run.
    /// The boolean tracks whether full post-Stage-1 summaries are exposed (`true` in Stage 2,
    /// `false` in Stage 1 where only `fn_entry_dead_mask` is visible).
    static ACTIVE_MODULE_SUMMARIES: RefCell<Option<(Arc<ModuleCalleeSummaries>, bool)>> =
        const { RefCell::new(None) };
}

fn with_module_callee_summaries_mode<R>(
    summaries: Arc<ModuleCalleeSummaries>,
    allow_full: bool,
    f: impl FnOnce() -> R,
) -> R {
    struct Reset(Option<(Arc<ModuleCalleeSummaries>, bool)>);
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE_MODULE_SUMMARIES.with(|c| *c.borrow_mut() = self.0.take());
        }
    }
    let prev = ACTIVE_MODULE_SUMMARIES.with(|c| c.borrow_mut().replace((summaries, allow_full)));
    let _guard = Reset(prev);
    f()
}

pub(super) fn with_module_callee_summaries<R>(
    summaries: Arc<ModuleCalleeSummaries>,
    f: impl FnOnce() -> R,
) -> R {
    with_module_callee_summaries_mode(summaries, true, f)
}

pub(super) fn with_module_callee_summaries_entry_dead_only<R>(
    summaries: Arc<ModuleCalleeSummaries>,
    f: impl FnOnce() -> R,
) -> R {
    with_module_callee_summaries_mode(summaries, false, f)
}

pub(super) fn active_module_summaries() -> Option<Arc<ModuleCalleeSummaries>> {
    ACTIVE_MODULE_SUMMARIES.with(|c| c.borrow().as_ref().map(|(ms, _)| Arc::clone(ms)))
}

fn active_full_module_summaries() -> Option<Arc<ModuleCalleeSummaries>> {
    ACTIVE_MODULE_SUMMARIES.with(|c| {
        c.borrow()
            .as_ref()
            .filter(|(ms, allow_full)| *allow_full && ms.has_full_summaries)
            .map(|(ms, _)| Arc::clone(ms))
    })
}

pub(super) fn callee_preserves_reg(target: &str, reg: Reg16) -> bool {
    let mask = RegSet::r16(reg);
    ACTIVE_MODULE_SUMMARIES.with(|c| {
        c.borrow()
            .as_ref()
            .filter(|(ms, allow_full)| *allow_full && ms.has_full_summaries)
            .and_then(|(ms, _)| ms.fn_preserves_regs.get(target))
            .is_some_and(|p| p.contains(mask))
    })
}

pub(super) fn callee_entry_dead_mask(target: &str) -> Option<u8> {
    ACTIVE_MODULE_SUMMARIES.with(|c| {
        c.borrow()
            .as_ref()
            .and_then(|(ms, _)| ms.fn_entry_dead_mask.get(target).copied())
    })
}

pub(super) fn callee_kills_a(target: &str) -> bool {
    ACTIVE_MODULE_SUMMARIES.with(|c| {
        c.borrow()
            .as_ref()
            .filter(|(ms, allow_full)| *allow_full && ms.has_full_summaries)
            .is_some_and(|(ms, _)| ms.fn_kills_a.contains(target))
    })
}

pub(super) fn has_full_module_summaries() -> bool {
    ACTIVE_MODULE_SUMMARIES.with(|c| {
        c.borrow()
            .as_ref()
            .is_some_and(|(ms, allow_full)| *allow_full && ms.has_full_summaries)
    })
}

pub(super) fn callee_clobbers(target: &str) -> Option<RegSet> {
    ACTIVE_MODULE_SUMMARIES.with(|c| {
        c.borrow()
            .as_ref()
            .filter(|(ms, allow_full)| *allow_full && ms.has_full_summaries)
            .and_then(|(ms, _)| ms.fn_clobbers.get(target).copied())
    })
}

/// Cached per-chunk structural context shared by peephole passes so `rule_view`, function spans,
/// Uchiguri base detection, and active whole-module summaries are computed once per pass.
pub(super) struct PeepholeFnContext<'a> {
    pub lines: &'a [LirLine],
    pub kinds: Vec<RuleKind>,
    pub fn_spans: Vec<(usize, usize)>,
    pub uchiguri_base: Option<u16>,
    pub module_summaries: Option<Arc<ModuleCalleeSummaries>>,
}

impl<'a> PeepholeFnContext<'a> {
    pub(super) fn build(lines: &'a [LirLine]) -> Self {
        let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
        let fn_spans = collect_fn_spans(lines, &kinds);
        let uchiguri_base = detect_uchiguri_base(lines);
        let module_summaries = active_full_module_summaries();
        Self {
            lines,
            kinds,
            fn_spans,
            uchiguri_base,
            module_summaries,
        }
    }

    pub(super) fn label_pos(&self, start: usize, end: usize) -> HashMap<&'a str, usize> {
        let mut map = HashMap::new();
        for (idx, line) in self.lines.iter().enumerate().take(end).skip(start) {
            if let LirItem::Label(lbl) = &line.item {
                map.insert(lbl.as_str(), idx);
            }
        }
        map
    }
}

/// Fast single-pass structural feature summary of a LIR chunk so inter-block peephole passes
/// skip non-applicable chunks in $O(1)$ without cloning `LineBuffer` or rebuilding `rule_view`.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ChunkFeatures {
    pub has_backedge: bool,
    pub has_index_reg: bool,
    pub has_ldir: bool,
    pub has_ex_de_hl: bool,
}

impl ChunkFeatures {
    pub(super) fn scan(lines: &[LirLine]) -> Self {
        let mut f = Self::default();
        let ix_iy = RegSet::r16(Reg16::IX) | RegSet::r16(Reg16::IY);
        let mut seen_labels: HashSet<&str> = HashSet::new();
        for line in lines {
            match &line.item {
                LirItem::Label(lbl) => {
                    seen_labels.insert(lbl.as_str());
                }
                LirItem::Inst(inst) => {
                    match inst {
                        LirInst::Raw(_) => {
                            return Self {
                                has_backedge: true,
                                has_index_reg: true,
                                has_ldir: true,
                                has_ex_de_hl: true,
                            };
                        }
                        LirInst::Ldi | LirInst::Ldd | LirInst::Ldir | LirInst::Lddr => {
                            f.has_ldir = true;
                        }
                        LirInst::ExDeHl => f.has_ex_de_hl = true,
                        LirInst::Djnz(t)
                        | LirInst::Jr { target: t, .. }
                        | LirInst::Jp { target: t, .. } => {
                            if seen_labels.contains(t.as_str()) {
                                f.has_backedge = true;
                            }
                        }
                        _ => {}
                    }
                    if !f.has_index_reg {
                        let eff = inst.effects();
                        if eff.reads.intersects(ix_iy) || eff.writes.intersects(ix_iy) {
                            f.has_index_reg = true;
                        }
                    }
                }
                _ => {}
            }
        }
        f
    }
}

/// Returns `true` for peephole barriers other than `VolatileBegin`/`VolatileEnd` markers.
pub(super) fn is_non_volatile_barrier(line: &LirLine) -> bool {
    line.is_barrier()
        && !matches!(
            line.annotations.region,
            Some(LirRegion::VolatileBegin | LirRegion::VolatileEnd)
        )
}

/// Returns the first instruction index in `from..=end_incl` before any label or directive.
pub(super) fn next_code_in_block(
    kinds: &[RuleKind],
    from: usize,
    end_incl: usize,
) -> Option<usize> {
    let mut i = from;
    while i <= end_incl {
        match &kinds[i] {
            RuleKind::EmptyOrComment => i += 1,
            RuleKind::Inst { .. } => return Some(i),
            _ => return None,
        }
    }
    None
}

/// Returns `true` if control can fall through from immediately before loop header `hdr`.
pub(super) fn has_fallthrough_into(kinds: &[RuleKind], start: usize, hdr: usize) -> bool {
    let mut prev = hdr;
    while prev > start {
        prev -= 1;
        match &kinds[prev] {
            RuleKind::EmptyOrComment => continue,
            RuleKind::Label(_) => return true,
            RuleKind::Directive => return false,
            RuleKind::Inst { inst, .. } => {
                return !matches!(
                    inst,
                    LirInst::Jr { cond: None, .. }
                        | LirInst::Jp { cond: None, .. }
                        | LirInst::JpInd(_)
                        | LirInst::Ret(None)
                        | LirInst::Reti
                        | LirInst::Retn
                        | LirInst::Halt
                );
            }
        }
    }
    false
}

/// Returns `true` if any branch outside `hdr..=be` jumps into `hdr..=be`.
pub(super) fn has_external_entry(
    kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    start: usize,
    end: usize,
    hdr: usize,
    be: usize,
) -> bool {
    kinds
        .iter()
        .enumerate()
        .take(end)
        .skip(start)
        .any(|(idx, k)| {
            if idx >= hdr && idx <= be {
                return false;
            }
            let RuleKind::Inst { inst, .. } = k else {
                return false;
            };
            let tgt = match inst {
                LirInst::Djnz(t)
                | LirInst::Jr { target: t, .. }
                | LirInst::Jp { target: t, .. } => Some(t.as_str()),
                _ => None,
            };
            tgt.and_then(|t| label_pos.get(t))
                .is_some_and(|&tp| tp >= hdr && tp <= be)
        })
}

pub(super) fn is_private_aun_ram(
    addr: &SymExpr,
    uchiguri_base: u16,
    priv_ranges: &[(u16, u16)],
) -> bool {
    super::is_private_ram_span(addr, 1, Some(uchiguri_base), priv_ranges, None)
}

pub(super) fn sym_overlaps_word(line: &LirLine, sym: &SymExpr) -> bool {
    super::line_overlaps_ram_span(line, sym, 2, None)
}

/// Verifies that `lines[fn_start..fn_end]` is provably bank-balanced along every intra-function
/// control-flow path and returns the pre-instruction `(af_swapped, gpr_swapped)` parity state for
/// each line in `fn_start..fn_end` (indexed by `idx - fn_start`).
///
/// Returns `None` conservatively if the function contains `Raw`/inline assembly/directives,
/// conflicting bank parity at any CFG merge, or any `call`/`ret`/`reti`/`retn`/`jp (rr)`/external
/// jump/fallthrough with either bank swapped.
fn verify_fn_bank_parity(
    lines: &[LirLine],
    fn_start: usize,
    fn_end: usize,
) -> Option<Vec<(bool, bool)>> {
    if fn_start >= fn_end {
        return Some(Vec::new());
    }
    let n = fn_end - fn_start;
    let mut has_bank_switch = false;
    for line in &lines[fn_start..fn_end] {
        if line.inline_asm
            || matches!(line.annotations.region, Some(LirRegion::AsmBegin))
            || matches!(line.item, LirItem::Region(LirRegion::AsmBegin))
        {
            return None;
        }
        match &line.item {
            LirItem::Inst(LirInst::Raw(_))
            | LirItem::DataBytes(_)
            | LirItem::DataWords(_)
            | LirItem::Org(_)
            | LirItem::Bndry(_)
            | LirItem::Equ(_, _) => return None,
            LirItem::Inst(LirInst::ExAf | LirInst::Exx) => has_bank_switch = true,
            _ => {}
        }
    }
    if !has_bank_switch {
        return Some(vec![(false, false); n]);
    }

    let mut label_pos: HashMap<&str, usize> = HashMap::new();
    let mut n_blocks = 1usize;
    for (r, line) in lines[fn_start..fn_end].iter().enumerate() {
        match &line.item {
            LirItem::Label(lbl) => {
                label_pos.insert(lbl.as_str(), r);
                n_blocks += 1;
            }
            LirItem::Inst(
                LirInst::Jp { .. }
                | LirInst::Jr { .. }
                | LirInst::Djnz(_)
                | LirInst::Ret(_)
                | LirInst::Reti
                | LirInst::Retn
                | LirInst::JpInd(_)
                | LirInst::Halt,
            ) => {
                n_blocks += 1;
            }
            _ => {}
        }
    }

    let max_iters = n_blocks.saturating_mul(8);
    let mut visited: Vec<Option<(bool, bool)>> = vec![None; n];
    let mut worklist: VecDeque<usize> = VecDeque::new();
    let mut iters = 0usize;

    let run_worklist = |seed_r: usize,
                        visited: &mut [Option<(bool, bool)>],
                        worklist: &mut VecDeque<usize>,
                        iters: &mut usize|
     -> bool {
        visited[seed_r] = Some((false, false));
        worklist.push_back(seed_r);
        while let Some(mut r) = worklist.pop_front() {
            *iters += 1;
            if *iters > max_iters {
                return false;
            }
            let mut state = visited[r].expect("worklist entry must be initialized");
            loop {
                let line = &lines[fn_start + r];
                let mut falls_through = true;
                match &line.item {
                    LirItem::Blank
                    | LirItem::Comment(_)
                    | LirItem::Label(_)
                    | LirItem::Region(_) => {}
                    LirItem::Inst(inst) => match inst {
                        LirInst::Raw(_) => return false,
                        LirInst::ExAf => state.0 = !state.0,
                        LirInst::Exx => state.1 = !state.1,
                        LirInst::Call { .. } => {
                            if state.0 || state.1 {
                                return false;
                            }
                        }
                        LirInst::Ret(cond) => {
                            if state.0 || state.1 {
                                return false;
                            }
                            if cond.is_none() {
                                falls_through = false;
                            }
                        }
                        LirInst::Reti | LirInst::Retn | LirInst::JpInd(_) | LirInst::Halt => {
                            if state.0 || state.1 {
                                return false;
                            }
                            falls_through = false;
                        }
                        LirInst::Jp { cond, target } | LirInst::Jr { cond, target } => {
                            if let Some(&t_r) = label_pos.get(target.as_str()) {
                                match visited[t_r] {
                                    None => {
                                        visited[t_r] = Some(state);
                                        worklist.push_back(t_r);
                                    }
                                    Some(prev) if prev != state => return false,
                                    Some(_) => {}
                                }
                            } else if state.0 || state.1 {
                                return false;
                            }
                            if cond.is_none() {
                                falls_through = false;
                            }
                        }
                        LirInst::Djnz(target) => {
                            if let Some(&t_r) = label_pos.get(target.as_str()) {
                                match visited[t_r] {
                                    None => {
                                        visited[t_r] = Some(state);
                                        worklist.push_back(t_r);
                                    }
                                    Some(prev) if prev != state => return false,
                                    Some(_) => {}
                                }
                            } else if state.0 || state.1 {
                                return false;
                            }
                        }
                        _ => {}
                    },
                    _ => return false,
                }

                if !falls_through {
                    break;
                }
                let next_r = r + 1;
                if next_r == n {
                    if state.0 || state.1 {
                        return false;
                    }
                    break;
                }
                match visited[next_r] {
                    None => {
                        visited[next_r] = Some(state);
                        r = next_r;
                    }
                    Some(prev) if prev != state => return false,
                    Some(_) => break,
                }
            }
        }
        true
    };

    if !run_worklist(0, &mut visited, &mut worklist, &mut iters) {
        return None;
    }
    // Also verify any unvisited intra-function labels (e.g. jump-table targets) from the
    // ABI-balanced `(false, false)` state, and reject any remaining unvisited bank switches.
    for r in 0..n {
        if visited[r].is_none()
            && matches!(lines[fn_start + r].item, LirItem::Label(_))
            && !run_worklist(r, &mut visited, &mut worklist, &mut iters)
        {
            return None;
        }
    }
    for (r, line) in lines[fn_start..fn_end].iter().enumerate() {
        if visited[r].is_none() && matches!(line.item, LirItem::Inst(LirInst::ExAf | LirInst::Exx))
        {
            return None;
        }
    }

    Some(
        visited
            .into_iter()
            .map(|s| s.unwrap_or((false, false)))
            .collect(),
    )
}

/// Projects instruction register reads/writes onto the caller-visible Main register bank under a
/// proven balanced `(af_swapped, gpr_swapped)` parity state. `IX`, `IY`, and `SP` are shared
/// across both banks and are never masked.
fn main_bank_reads_writes(
    eff: InstEffects<'_>,
    af_swapped: bool,
    gpr_swapped: bool,
) -> (RegSet, RegSet) {
    if eff.is_bank_switch() {
        return (RegSet::NONE, RegSet::NONE);
    }
    let mut reads = eff.reads;
    let mut writes = eff.writes;
    if gpr_swapped {
        let gpr = RegSet::r16(Reg16::BC) | RegSet::r16(Reg16::DE) | RegSet::r16(Reg16::HL);
        reads = reads.without(gpr);
        writes = writes.without(gpr);
    }
    if af_swapped {
        let af = RegSet::r8(Reg8::A);
        reads = reads.without(af);
        writes = writes.without(af);
    }
    (reads, writes)
}

/// Axis-specific bank preservation predicate used when whole-function bank parity is unknown.
fn inst_preserves_reg_axis(eff: InstEffects<'_>, reg: Reg16) -> bool {
    match reg {
        Reg16::IX | Reg16::IY | Reg16::SP => eff.preserves_shared_regs(),
        Reg16::BC | Reg16::DE | Reg16::HL => eff.preserves_gpr_axis(),
        Reg16::AF => eff.preserves_af_axis(),
    }
}

/// Returns `true` if `lines[s..e]` performs an unbalanced indirect tail-call / dispatch via
/// `push <rp>; ret` (such as table-driven `emit_dispatch_stub` `Actor_disp_step`), where `ret`
/// pops a synthesized target address instead of returning directly to the caller.
fn fn_has_unbalanced_ret_dispatch(lines: &[LirLine], s: usize, e: usize) -> bool {
    let mut prev_is_push = false;
    let mut straight_line = true;
    let mut sp_delta: i32 = 0;
    for line in lines.iter().take(e).skip(s + 1) {
        if line.inline_asm {
            prev_is_push = false;
            straight_line = false;
            continue;
        }
        match &line.item {
            LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => continue,
            LirItem::Label(_) => {
                prev_is_push = false;
                straight_line = false;
            }
            LirItem::Inst(inst) => match inst {
                LirInst::Push(_) => {
                    prev_is_push = true;
                    sp_delta += 1;
                }
                LirInst::Pop(_) => {
                    prev_is_push = false;
                    sp_delta -= 1;
                }
                LirInst::Ret(_) => {
                    if prev_is_push || (straight_line && sp_delta > 0) {
                        return true;
                    }
                    prev_is_push = false;
                }
                LirInst::Jp { .. }
                | LirInst::Jr { .. }
                | LirInst::Djnz(_)
                | LirInst::Inc16(Reg16::SP)
                | LirInst::Dec16(Reg16::SP)
                | LirInst::LdSp(_)
                | LirInst::Ld16Imm { dst: Reg16::SP, .. }
                | LirInst::Ld16Mem { dst: Reg16::SP, .. }
                | LirInst::ExSpHl
                | LirInst::ExSpIndex(_)
                | LirInst::Raw(_) => {
                    prev_is_push = false;
                    straight_line = false;
                }
                _ => {
                    prev_is_push = false;
                }
            },
            _ => {
                prev_is_push = false;
                straight_line = false;
            }
        }
    }
    false
}

/// Returns `true` if `target` (looked up in the current chunk or active whole-module summaries)
/// provably preserves 16-bit register `reg`.
pub(super) fn local_fn_preserves_reg(
    lines: &[LirLine],
    kinds: &[RuleKind],
    fn_span_map: &HashMap<&str, (usize, usize)>,
    target: &str,
    reg: Reg16,
) -> bool {
    let Some(&(fs, fe)) = fn_span_map.get(target) else {
        return callee_preserves_reg(target, reg);
    };
    if fn_has_unbalanced_ret_dispatch(lines, fs, fe) {
        return false;
    }
    let mask = RegSet::r16(reg);
    let parity = verify_fn_bank_parity(lines, fs, fe);
    for idx in (fs + 1)..fe {
        if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
            return false;
        }
        match &kinds[idx] {
            RuleKind::EmptyOrComment | RuleKind::Label(_) => continue,
            RuleKind::Directive => return false,
            RuleKind::Inst { inst, .. } => {
                if matches!(inst, LirInst::Ret(_)) {
                    if reg == Reg16::HL
                        && lines[idx]
                            .annotations
                            .live
                            .as_ref()
                            .is_none_or(|l| l.iter().any(|r| matches!(r, Reg8::H | Reg8::L)))
                    {
                        return false;
                    }
                    continue;
                }
                let eff = inst.effects();
                if !matches!(eff.flow, ControlFlow::Next | ControlFlow::Branch { .. }) {
                    return false;
                }
                let (reads, writes) = if let Some(states) = &parity {
                    if eff.is_truly_opaque() {
                        return false;
                    }
                    let (af_sw, gpr_sw) = states[idx - fs];
                    main_bank_reads_writes(eff, af_sw, gpr_sw)
                } else {
                    if !inst_preserves_reg_axis(eff, reg) {
                        return false;
                    }
                    (eff.reads, eff.writes)
                };
                if reads.intersects(mask) || writes.intersects(mask) {
                    return false;
                }
            }
        }
    }
    true
}

pub(super) fn dead_reg_mask_bit(reg: &str) -> u8 {
    match reg {
        "a" => 1 << 0,
        "b" => 1 << 1,
        "c" => 1 << 2,
        "d" => 1 << 3,
        "e" => 1 << 4,
        "h" => 1 << 5,
        "l" => 1 << 6,
        _ => 0,
    }
}

fn compute_entry_dead_regs_for_spans(
    lines: &[LirLine],
    kinds: &[RuleKind],
    fn_spans: &[(usize, usize)],
    called_targets: Option<&HashSet<&str>>,
) -> HashMap<String, u8> {
    let mut map: HashMap<String, u8> = HashMap::new();
    for &(fn_s, fn_e) in fn_spans {
        let RuleKind::Label(lbl) = &kinds[fn_s] else {
            continue;
        };
        if let Some(filter) = called_targets
            && !filter.contains(lbl.as_str())
        {
            continue;
        }
        let label_pos = build_label_pos(kinds, fn_s, fn_e);
        let mut mask = 0u8;
        for (reg_name, r8) in [
            ("a", Reg8::A),
            ("b", Reg8::B),
            ("c", Reg8::C),
            ("d", Reg8::D),
            ("e", Reg8::E),
            ("h", Reg8::H),
            ("l", Reg8::L),
        ] {
            if is_overwritten_on_entry(lines, kinds, fn_e, &label_pos, fn_s + 1, RegSet::r8(r8)) {
                mask |= dead_reg_mask_bit(reg_name);
            }
        }
        if mask != 0 {
            map.insert(lbl.clone(), mask);
        }
    }
    map
}

pub(super) fn compute_callee_entry_dead_regs(lines: &[LirLine]) -> Arc<HashMap<String, u8>> {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let mut called_targets: HashSet<&str> = HashSet::new();
    for k in &kinds {
        if let RuleKind::Inst {
            inst: LirInst::Call { target, .. },
            ..
        } = k
        {
            called_targets.insert(target.as_str());
        }
    }
    let fn_spans = collect_fn_spans(lines, &kinds);
    Arc::new(compute_entry_dead_regs_for_spans(
        lines,
        &kinds,
        &fn_spans,
        Some(&called_targets),
    ))
}

pub(super) fn all_gpr_mask() -> RegSet {
    RegSet::r8(Reg8::A)
        | RegSet::r16(Reg16::BC)
        | RegSet::r16(Reg16::DE)
        | RegSet::r16(Reg16::HL)
        | RegSet::r16(Reg16::IX)
        | RegSet::r16(Reg16::IY)
}

fn compute_fn_preserves_regs(
    lines: &[LirLine],
    kinds: &[RuleKind],
    fn_spans: &[(usize, usize)],
) -> HashMap<String, RegSet> {
    let mut fn_preserves_regs: HashMap<String, RegSet> = HashMap::new();
    let check_regs = [Reg16::HL, Reg16::IX, Reg16::IY];
    for (fi, &(fs, fe)) in fn_spans.iter().enumerate() {
        let LirItem::Label(name) = &lines[fs].item else {
            continue;
        };
        if fn_has_unbalanced_ret_dispatch(lines, fs, fe) {
            continue;
        }
        let local_labels: HashSet<&str> = lines[fs..fe]
            .iter()
            .filter_map(|l| match &l.item {
                LirItem::Label(lbl) => Some(lbl.as_str()),
                _ => None,
            })
            .collect();
        let last_inst_terminates = lines[(fs + 1)..fe]
            .iter()
            .rev()
            .find_map(|l| match &l.item {
                LirItem::Inst(inst) => Some(matches!(
                    inst,
                    LirInst::Ret(None)
                        | LirInst::Reti
                        | LirInst::Retn
                        | LirInst::Jp { cond: None, .. }
                        | LirInst::Jr { cond: None, .. }
                        | LirInst::JpInd(_)
                        | LirInst::Halt
                )),
                _ => None,
            })
            == Some(true);
        if !last_inst_terminates && fi + 1 < fn_spans.len() {
            continue;
        }
        let parity = verify_fn_bank_parity(lines, fs, fe);
        let mut preserved = RegSet::NONE;
        for reg in check_regs {
            let mask = RegSet::r16(reg);
            let mut ok = true;
            for idx in (fs + 1)..fe {
                if lines[idx].is_barrier() || lines[idx].inline_asm {
                    ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment | RuleKind::Label(_) => continue,
                    RuleKind::Directive => {
                        ok = false;
                        break;
                    }
                    RuleKind::Inst { inst, .. } => {
                        if matches!(inst, LirInst::Ret(_)) {
                            if reg == Reg16::HL
                                && lines[idx].annotations.live.as_ref().is_none_or(|l| {
                                    l.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                })
                            {
                                ok = false;
                                break;
                            }
                            continue;
                        }
                        if matches!(
                            inst,
                            LirInst::Call { .. }
                                | LirInst::JpInd(_)
                                | LirInst::Reti
                                | LirInst::Retn
                        ) {
                            ok = false;
                            break;
                        }
                        if let LirInst::Jp { target, .. }
                        | LirInst::Jr { target, .. }
                        | LirInst::Djnz(target) = inst
                            && !local_labels.contains(target.as_str())
                        {
                            ok = false;
                            break;
                        }
                        let eff = inst.effects();
                        let (reads, writes) = if let Some(states) = &parity {
                            if eff.is_truly_opaque() {
                                ok = false;
                                break;
                            }
                            let (af_sw, gpr_sw) = states[idx - fs];
                            main_bank_reads_writes(eff, af_sw, gpr_sw)
                        } else {
                            if !inst_preserves_reg_axis(eff, reg) {
                                ok = false;
                                break;
                            }
                            (eff.reads, eff.writes)
                        };
                        if reads.intersects(mask) || writes.intersects(mask) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if ok {
                preserved |= mask;
            }
        }
        if preserved != RegSet::NONE {
            fn_preserves_regs.insert(name.clone(), preserved);
        }
    }
    fn_preserves_regs
}

pub(super) fn compute_module_callee_summaries(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> Arc<ModuleCalleeSummaries> {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let fn_clobbers = compute_lir_fn_clobbers_with_base(lines, &kinds, &fn_spans, None)
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    let fn_kills_a = compute_fn_kills_a_on_entry(lines, &fn_spans)
        .into_iter()
        .map(str::to_string)
        .collect();
    let fn_preserves_regs = compute_fn_preserves_regs(lines, &kinds, &fn_spans);
    let fn_no_hl_input = compute_fn_no_hl_input(lines, &fn_spans)
        .into_iter()
        .map(str::to_string)
        .collect();
    let fn_no_mem_write =
        compute_fn_no_mem_write_with_base(lines, &kinds, &fn_spans, fn_private_ranges, None)
            .into_iter()
            .map(str::to_string)
            .collect();
    let fn_entry_dead_mask = Arc::unwrap_or_clone(compute_callee_entry_dead_regs(lines));
    Arc::new(ModuleCalleeSummaries {
        fn_clobbers,
        fn_kills_a,
        fn_preserves_regs,
        fn_no_hl_input,
        fn_no_mem_write,
        fn_entry_dead_mask,
        has_full_summaries: true,
    })
}

/// Extracts an incremental [`SingleFnSummary`] for the single function in `lines` (already
/// post-Stage-1), consulting `base` for transitive clobber and no-memory-write properties of
/// previously finalized callees (#1016).
pub(crate) fn summarize_single_fn(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    base: &ModuleCalleeSummaries,
) -> SingleFnSummary {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let clobbers = compute_lir_fn_clobbers_with_base(lines, &kinds, &fn_spans, Some(base))
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    let kills_a = compute_fn_kills_a_on_entry(lines, &fn_spans)
        .into_iter()
        .map(str::to_string)
        .collect();
    let preserves_regs = compute_fn_preserves_regs(lines, &kinds, &fn_spans)
        .into_iter()
        .collect();
    let no_hl_input = compute_fn_no_hl_input(lines, &fn_spans)
        .into_iter()
        .map(str::to_string)
        .collect();
    let no_mem_write =
        compute_fn_no_mem_write_with_base(lines, &kinds, &fn_spans, fn_private_ranges, Some(base))
            .into_iter()
            .map(str::to_string)
            .collect();
    let entry_dead_mask = compute_entry_dead_regs_for_spans(lines, &kinds, &fn_spans, None)
        .into_iter()
        .collect();
    SingleFnSummary {
        clobbers,
        kills_a,
        preserves_regs,
        no_hl_input,
        no_mem_write,
        entry_dead_mask,
    }
}

/// Computes conservative transitive register clobber sets for every local function in `lines`
/// using fixed-point propagation over `Call` / cross-function `Jp` targets and
/// `known_runtime_call_abi` (#714).
pub(super) fn compute_lir_fn_clobbers<'a>(
    lines: &'a [LirLine],
    kinds: &[RuleKind],
    fn_spans: &[(usize, usize)],
) -> HashMap<&'a str, RegSet> {
    compute_lir_fn_clobbers_with_base(lines, kinds, fn_spans, None)
}

fn compute_lir_fn_clobbers_with_base<'a>(
    lines: &'a [LirLine],
    kinds: &[RuleKind],
    fn_spans: &[(usize, usize)],
    base: Option<&ModuleCalleeSummaries>,
) -> HashMap<&'a str, RegSet> {
    let all_regs = all_gpr_mask();
    let mut fn_names: Vec<Option<&'a str>> = Vec::with_capacity(fn_spans.len());
    let mut direct: Vec<RegSet> = Vec::with_capacity(fn_spans.len());
    let mut callees: Vec<Vec<&'a str>> = Vec::with_capacity(fn_spans.len());
    let mut name_to_idx: HashMap<&'a str, usize> = HashMap::new();

    for (fi, &(s, e)) in fn_spans.iter().enumerate() {
        let name = match &lines[s].item {
            LirItem::Label(lbl) => Some(lbl.as_str()),
            _ => None,
        };
        if let Some(n) = name {
            name_to_idx.insert(n, fi);
        }
        fn_names.push(name);

        if fn_has_unbalanced_ret_dispatch(lines, s, e) {
            direct.push(all_regs);
            callees.push(Vec::new());
            continue;
        }

        let mut local_labels: HashSet<&'a str> = HashSet::new();
        for l in &lines[s..e] {
            if let LirItem::Label(lbl) = &l.item {
                local_labels.insert(lbl.as_str());
            }
        }

        let parity = verify_fn_bank_parity(lines, s, e);
        let mut clob = RegSet::NONE;
        let mut calls: Vec<&'a str> = Vec::new();
        let mut in_asm = false;
        for idx in s..e {
            if let Some(reg) = lines[idx].annotations.region {
                match reg {
                    LirRegion::AsmBegin => {
                        in_asm = true;
                        clob = all_regs;
                    }
                    LirRegion::AsmEnd => in_asm = false,
                    _ => {}
                }
            }
            if in_asm {
                continue;
            }
            if let LirItem::Inst(inst) = &lines[idx].item {
                match inst {
                    LirInst::Call { target, .. } => {
                        if let Some((_, c)) = known_runtime_call_abi(target) {
                            clob |= c;
                        } else {
                            calls.push(target.as_str());
                        }
                    }
                    LirInst::Jp { target, .. } | LirInst::Jr { target, .. }
                        if !local_labels.contains(target.as_str()) =>
                    {
                        if let Some((_, c)) = known_runtime_call_abi(target) {
                            clob |= c;
                        } else {
                            calls.push(target.as_str());
                        }
                    }
                    LirInst::Djnz(target) if !local_labels.contains(target.as_str()) => {
                        clob |= RegSet::r8(Reg8::B);
                        if let Some((_, c)) = known_runtime_call_abi(target) {
                            clob |= c;
                        } else {
                            calls.push(target.as_str());
                        }
                    }
                    LirInst::JpInd(_) => clob = all_regs,
                    _ => {
                        let eff = inst.effects();
                        clob |= match &parity {
                            Some(states) => {
                                let (af_sw, gpr_sw) = states[idx - s];
                                main_bank_reads_writes(eff, af_sw, gpr_sw).1
                            }
                            None => eff.writes,
                        };
                    }
                }
            } else if matches!(kinds[idx], RuleKind::Directive) {
                clob = all_regs;
            }
        }
        let ends_uncond = lines[s..e].iter().rev().find_map(|l| match &l.item {
            LirItem::Inst(inst) => Some(matches!(
                inst,
                LirInst::Ret(None)
                    | LirInst::Reti
                    | LirInst::Retn
                    | LirInst::Jp { cond: None, .. }
                    | LirInst::Jr { cond: None, .. }
                    | LirInst::JpInd(_)
                    | LirInst::Halt
            )),
            _ => None,
        }) == Some(true);
        if !ends_uncond && fi + 1 < fn_spans.len() {
            if let LirItem::Label(next_lbl) = &lines[fn_spans[fi + 1].0].item {
                calls.push(next_lbl.as_str());
            } else {
                clob = all_regs;
            }
        }
        direct.push(clob);
        callees.push(calls);
    }

    let mut summary = direct;
    for _ in 0..fn_spans.len().max(16) {
        let mut changed = false;
        for fi in 0..fn_spans.len() {
            let mut cur = summary[fi];
            for &tgt in &callees[fi] {
                let add = name_to_idx
                    .get(tgt)
                    .map(|&ti| summary[ti])
                    .or_else(|| base.and_then(|b| b.fn_clobbers.get(tgt).copied()))
                    .unwrap_or(all_regs);
                cur |= add;
            }
            if cur != summary[fi] {
                summary[fi] = cur;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut map = HashMap::new();
    for (fi, name) in fn_names.into_iter().enumerate() {
        if let Some(n) = name {
            map.insert(n, summary[fi]);
        }
    }
    map
}

/// Returns the set of local functions whose entry block unconditionally kills `A`.
pub(super) fn compute_fn_kills_a_on_entry<'a>(
    lines: &'a [LirLine],
    fn_spans: &[(usize, usize)],
) -> HashSet<&'a str> {
    let a_mask = RegSet::r8(Reg8::A);
    let mut kills = HashSet::new();
    for &(s, e) in fn_spans {
        let LirItem::Label(name) = &lines[s].item else {
            continue;
        };
        for line in &lines[(s + 1)..e] {
            if matches!(line.annotations.region, Some(LirRegion::AsmBegin)) {
                break;
            }
            match &line.item {
                LirItem::Blank
                | LirItem::Comment(_)
                | LirItem::Label(_)
                | LirItem::Region(LirRegion::VolatileBegin | LirRegion::VolatileEnd) => continue,
                LirItem::Inst(inst) => {
                    if matches!(
                        inst,
                        LirInst::Call { .. }
                            | LirInst::Jp { .. }
                            | LirInst::Jr { .. }
                            | LirInst::Djnz(_)
                            | LirInst::JpInd(_)
                            | LirInst::Ret(_)
                            | LirInst::Reti
                            | LirInst::Retn
                    ) {
                        break;
                    }
                    if matches!(inst, LirInst::InAImm(_)) {
                        kills.insert(name.as_str());
                        break;
                    }
                    let eff = inst.effects();
                    if eff.reads.intersects(a_mask) {
                        break;
                    }
                    if eff.writes.intersects(a_mask) {
                        kills.insert(name.as_str());
                        break;
                    }
                }
                _ => break,
            }
        }
    }
    kills
}

/// Returns the set of local functions whose entry block provably never reads `H` or `L`.
pub(super) fn compute_fn_no_hl_input<'a>(
    lines: &'a [LirLine],
    fn_spans: &[(usize, usize)],
) -> HashSet<&'a str> {
    let h_mask = RegSet::r8(Reg8::H);
    let l_mask = RegSet::r8(Reg8::L);
    let mut no_hl = HashSet::new();
    for &(s, e) in fn_spans {
        let LirItem::Label(name) = &lines[s].item else {
            continue;
        };
        if fn_has_unbalanced_ret_dispatch(lines, s, e) {
            continue;
        }
        let mut killed_h = false;
        let mut killed_l = false;
        let mut entry_resolved = false;
        for line in &lines[(s + 1)..e] {
            if matches!(line.annotations.region, Some(LirRegion::AsmBegin)) {
                break;
            }
            match &line.item {
                LirItem::Blank
                | LirItem::Comment(_)
                | LirItem::Label(_)
                | LirItem::Region(LirRegion::VolatileBegin | LirRegion::VolatileEnd) => continue,
                LirItem::Inst(inst) => {
                    if matches!(inst, LirInst::Ret(None)) {
                        no_hl.insert(name.as_str());
                        entry_resolved = true;
                        break;
                    }
                    if let LirInst::Call { cond: None, target } = inst
                        && let Some((reads, writes)) = known_runtime_call_abi(target)
                    {
                        if (!killed_h && reads.intersects(h_mask))
                            || (!killed_l && reads.intersects(l_mask))
                        {
                            break;
                        }
                        if writes.intersects(h_mask) {
                            killed_h = true;
                        }
                        if writes.intersects(l_mask) {
                            killed_l = true;
                        }
                        if killed_h && killed_l {
                            no_hl.insert(name.as_str());
                            entry_resolved = true;
                            break;
                        }
                        continue;
                    }
                    if matches!(
                        inst,
                        LirInst::Call { .. }
                            | LirInst::Jp { .. }
                            | LirInst::Jr { .. }
                            | LirInst::Djnz(_)
                            | LirInst::JpInd(_)
                            | LirInst::Ret(_)
                            | LirInst::Reti
                            | LirInst::Retn
                    ) {
                        break;
                    }
                    let eff = inst.effects();
                    if !eff.preserves_gpr_axis() {
                        break;
                    }
                    if (!killed_h && eff.reads.intersects(h_mask))
                        || (!killed_l && eff.reads.intersects(l_mask))
                    {
                        break;
                    }
                    if eff.writes.intersects(h_mask) {
                        killed_h = true;
                    }
                    if eff.writes.intersects(l_mask) {
                        killed_l = true;
                    }
                    if killed_h && killed_l {
                        no_hl.insert(name.as_str());
                        entry_resolved = true;
                        break;
                    }
                }
                _ => break,
            }
        }
        if !entry_resolved {
            let parity = verify_fn_bank_parity(lines, s, e);
            let mut never_reads_hl = true;
            for (offset, line) in lines[(s + 1)..e].iter().enumerate() {
                let idx = s + 1 + offset;
                if matches!(line.annotations.region, Some(LirRegion::AsmBegin)) {
                    never_reads_hl = false;
                    break;
                }
                match &line.item {
                    LirItem::Blank
                    | LirItem::Comment(_)
                    | LirItem::Label(_)
                    | LirItem::Region(LirRegion::VolatileBegin | LirRegion::VolatileEnd) => {}
                    LirItem::Inst(LirInst::Call { target, .. }) => {
                        if let Some((reads, _)) = known_runtime_call_abi(target) {
                            if reads.intersects(h_mask | l_mask) {
                                never_reads_hl = false;
                                break;
                            }
                        } else {
                            never_reads_hl = false;
                            break;
                        }
                    }
                    LirItem::Inst(LirInst::JpInd(_) | LirInst::Reti | LirInst::Retn) => {
                        never_reads_hl = false;
                        break;
                    }
                    LirItem::Inst(inst) => {
                        let eff = inst.effects();
                        let reads = if let Some(states) = &parity {
                            if eff.is_truly_opaque() {
                                never_reads_hl = false;
                                break;
                            }
                            let (af_sw, gpr_sw) = states[idx - s];
                            main_bank_reads_writes(eff, af_sw, gpr_sw).0
                        } else {
                            if !eff.preserves_gpr_axis() {
                                never_reads_hl = false;
                                break;
                            }
                            eff.reads
                        };
                        if reads.intersects(h_mask | l_mask) {
                            never_reads_hl = false;
                            break;
                        }
                    }
                    _ => {
                        never_reads_hl = false;
                        break;
                    }
                }
            }
            if never_reads_hl {
                no_hl.insert(name.as_str());
            }
        }
    }
    no_hl
}

/// Returns the set of local functions that transitively perform zero caller-visible (non-stack,
/// non-own-private-spill) memory writes (#742).
pub(super) fn compute_fn_no_mem_write<'a>(
    lines: &'a [LirLine],
    kinds: &[RuleKind],
    fn_spans: &[(usize, usize)],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> HashSet<&'a str> {
    compute_fn_no_mem_write_with_base(lines, kinds, fn_spans, fn_private_ranges, None)
}

fn compute_fn_no_mem_write_with_base<'a>(
    lines: &'a [LirLine],
    kinds: &[RuleKind],
    fn_spans: &[(usize, usize)],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    base: Option<&ModuleCalleeSummaries>,
) -> HashSet<&'a str> {
    let uchiguri_base = detect_uchiguri_base(lines).unwrap_or(0);
    let mut fn_names: Vec<Option<&'a str>> = Vec::with_capacity(fn_spans.len());
    let mut writes_mem: Vec<bool> = Vec::with_capacity(fn_spans.len());
    let mut callees: Vec<Vec<&'a str>> = Vec::with_capacity(fn_spans.len());
    let mut name_to_idx: HashMap<&'a str, usize> = HashMap::new();

    for (fi, &(s, e)) in fn_spans.iter().enumerate() {
        let name = match &lines[s].item {
            LirItem::Label(lbl) => Some(lbl.as_str()),
            _ => None,
        };
        if let Some(n) = name {
            name_to_idx.insert(n, fi);
        }
        fn_names.push(name);
        if fn_has_unbalanced_ret_dispatch(lines, s, e) {
            writes_mem.push(true);
            callees.push(Vec::new());
            continue;
        }
        let own_priv = name.and_then(|n| fn_private_ranges.get(n).map(Vec::as_slice));

        let mut local_labels: HashSet<&'a str> = HashSet::new();
        for l in &lines[s..e] {
            if let LirItem::Label(lbl) = &l.item {
                local_labels.insert(lbl.as_str());
            }
        }

        let mut w = false;
        let mut calls: Vec<&'a str> = Vec::new();
        let mut in_asm = false;
        for idx in s..e {
            if let Some(reg) = lines[idx].annotations.region {
                match reg {
                    LirRegion::AsmBegin => {
                        in_asm = true;
                        w = true;
                    }
                    LirRegion::AsmEnd => in_asm = false,
                    _ => {}
                }
            }
            if in_asm {
                continue;
            }
            if let LirItem::Inst(inst) = &lines[idx].item {
                match inst {
                    LirInst::Call { target, .. } => {
                        if known_runtime_call_abi(target).is_none() {
                            calls.push(target.as_str());
                        }
                    }
                    LirInst::Jp { target, .. } if !local_labels.contains(target.as_str()) => {
                        if known_runtime_call_abi(target).is_none() {
                            calls.push(target.as_str());
                        }
                    }
                    LirInst::JpInd(_) => w = true,
                    _ => {
                        let eff = inst.effects();
                        if eff.is_truly_opaque() {
                            w = true;
                        }
                        for mem in eff.memory.into_iter().flatten() {
                            let is_write =
                                matches!(mem.kind, MemoryKind::Write | MemoryKind::ReadWrite);
                            let is_stack = matches!(
                                mem.address,
                                MemoryAddress::Indirect {
                                    base: Reg16::SP,
                                    ..
                                }
                            );
                            let is_own_spill = matches!(
                                mem.address,
                                MemoryAddress::Fixed(addr)
                                    if own_priv.is_some_and(|ranges| {
                                        super::is_private_ram_span(
                                            addr,
                                            1,
                                            Some(uchiguri_base),
                                            ranges,
                                            None,
                                        )
                                    })
                            );
                            if is_write && !is_stack && !is_own_spill {
                                w = true;
                            }
                        }
                    }
                }
            } else if matches!(kinds[idx], RuleKind::Directive) {
                w = true;
            }
        }
        writes_mem.push(w);
        callees.push(calls);
    }

    for _ in 0..8 {
        let mut changed = false;
        for fi in 0..fn_spans.len() {
            if writes_mem[fi] {
                continue;
            }
            for &tgt in &callees[fi] {
                let callee_writes = name_to_idx
                    .get(tgt)
                    .map(|&ti| writes_mem[ti])
                    .unwrap_or_else(|| !base.is_some_and(|b| b.fn_no_mem_write.contains(tgt)));
                if callee_writes {
                    writes_mem[fi] = true;
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut clean = HashSet::new();
    for (fi, name) in fn_names.into_iter().enumerate() {
        if let Some(n) = name
            && !writes_mem[fi]
        {
            clean.insert(n);
        }
    }
    clean
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_lines(src: &str) -> Vec<LirLine> {
        let raw: Vec<String> = src.lines().map(str::to_string).collect();
        LirLine::parse_legacy_lines(&raw)
    }

    fn fn_span_map<'a>(
        lines: &'a [LirLine],
        kinds: &[RuleKind],
    ) -> HashMap<&'a str, (usize, usize)> {
        collect_fn_spans(lines, kinds)
            .into_iter()
            .filter_map(|(s, e)| match &lines[s].item {
                LirItem::Label(lbl) => Some((lbl.as_str(), (s, e))),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn balanced_exx_callee_preserves_main_bank_and_avoids_false_clobbers() {
        let lines = parse_lines(
            "\
bal_exx:
    exx
    ld hl, 0x1234
    exx
    ret ; @live=-
bal_exx_ix:
    exx
    ld hl, 0x1234
    ld ix, 0x5678
    exx
    ret ; @live=-
unbal_exx:
    exx
    ret ; @live=-
",
        );
        let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
        let spans = fn_span_map(&lines, &kinds);
        let summaries = compute_module_callee_summaries(&lines, &HashMap::new());

        // Balanced `exx; ld hl, 0x1234; exx; ret` must NOT mark Main BC/DE/HL as clobbered.
        let main_gpr = RegSet::r16(Reg16::BC) | RegSet::r16(Reg16::DE) | RegSet::r16(Reg16::HL);
        let clob = summaries.fn_clobbers["bal_exx"];
        assert!(
            !clob.intersects(main_gpr | RegSet::r8(Reg8::A)),
            "balanced exx must not falsely clobber Main BC/DE/HL/A: {clob:?}"
        );
        let pres = summaries.fn_preserves_regs["bal_exx"];
        assert!(pres.contains(RegSet::r16(Reg16::HL)));
        assert!(pres.contains(RegSet::r16(Reg16::IX)));
        assert!(pres.contains(RegSet::r16(Reg16::IY)));
        assert!(local_fn_preserves_reg(
            &lines,
            &kinds,
            &spans,
            "bal_exx",
            Reg16::HL
        ));
        assert!(local_fn_preserves_reg(
            &lines,
            &kinds,
            &spans,
            "bal_exx",
            Reg16::IX
        ));
        assert!(local_fn_preserves_reg(
            &lines,
            &kinds,
            &spans,
            "bal_exx",
            Reg16::IY
        ));
        assert!(summaries.fn_no_hl_input.contains("bal_exx"));
        assert!(summaries.fn_no_mem_write.contains("bal_exx"));

        // Shared `IX` written inside balanced `exx` is still clobbered while Main `HL`/`IY` stay preserved.
        let clob_ix = summaries.fn_clobbers["bal_exx_ix"];
        assert!(!clob_ix.intersects(main_gpr));
        assert!(clob_ix.contains(RegSet::r16(Reg16::IX)));
        let pres_ix = summaries.fn_preserves_regs["bal_exx_ix"];
        assert!(pres_ix.contains(RegSet::r16(Reg16::HL)));
        assert!(!pres_ix.contains(RegSet::r16(Reg16::IX)));
        assert!(pres_ix.contains(RegSet::r16(Reg16::IY)));

        // Unbalanced `exx; ret` stays conservatively treated as clobbering Main BC/DE/HL
        // and not preserving Main HL, while still preserving shared IX/IY and performing no mem write.
        let (us, ue) = spans["unbal_exx"];
        assert!(verify_fn_bank_parity(&lines, us, ue).is_none());
        let uclob = summaries.fn_clobbers["unbal_exx"];
        assert!(uclob.contains(main_gpr));
        let upres = summaries
            .fn_preserves_regs
            .get("unbal_exx")
            .copied()
            .unwrap_or(RegSet::NONE);
        assert!(!upres.contains(RegSet::r16(Reg16::HL)));
        assert!(upres.contains(RegSet::r16(Reg16::IX)));
        assert!(upres.contains(RegSet::r16(Reg16::IY)));
        assert!(!local_fn_preserves_reg(
            &lines,
            &kinds,
            &spans,
            "unbal_exx",
            Reg16::HL
        ));
        assert!(local_fn_preserves_reg(
            &lines,
            &kinds,
            &spans,
            "unbal_exx",
            Reg16::AF
        ));
        assert!(!summaries.fn_no_hl_input.contains("unbal_exx"));
        assert!(summaries.fn_no_mem_write.contains("unbal_exx"));
    }

    #[test]
    fn balanced_ex_af_and_cfg_parity_rejections() {
        let lines = parse_lines(
            "\
bal_af:
    ex af, af'
    ld a, 0x42
    ex af, af'
    ret ; @live=-
unbal_af:
    ex af, af'
    ret ; @live=-
bad_merge:
    jr z, bad_merge_m
    exx
bad_merge_m:
    exx
    ret ; @live=-
bad_call:
    exx
    call ext_helper
    exx
    ret ; @live=-
",
        );
        let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
        let spans = fn_span_map(&lines, &kinds);
        let summaries = compute_module_callee_summaries(&lines, &HashMap::new());

        assert!(!summaries.fn_clobbers["bal_af"].intersects(RegSet::r8(Reg8::A)));
        assert!(
            summaries.fn_preserves_regs["bal_af"]
                .contains(RegSet::r16(Reg16::HL) | RegSet::r16(Reg16::IX) | RegSet::r16(Reg16::IY))
        );
        assert!(local_fn_preserves_reg(
            &lines,
            &kinds,
            &spans,
            "bal_af",
            Reg16::AF
        ));
        assert!(summaries.fn_no_hl_input.contains("bal_af"));
        assert!(summaries.fn_no_mem_write.contains("bal_af"));

        // Unbalanced `ex af, af'` clobbers A but still preserves GPR axis (HL/IX/IY) and no-HL-input.
        assert!(summaries.fn_clobbers["unbal_af"].contains(RegSet::r8(Reg8::A)));
        assert!(summaries.fn_preserves_regs["unbal_af"].contains(RegSet::r16(Reg16::HL)));
        assert!(!local_fn_preserves_reg(
            &lines,
            &kinds,
            &spans,
            "unbal_af",
            Reg16::AF
        ));
        assert!(summaries.fn_no_hl_input.contains("unbal_af"));
        assert!(summaries.fn_no_mem_write.contains("unbal_af"));

        // Conflicting CFG merge and `call` while swapped must reject bank parity.
        let (ms, me) = spans["bad_merge"];
        assert!(verify_fn_bank_parity(&lines, ms, me).is_none());
        let (cs, ce) = spans["bad_call"];
        assert!(verify_fn_bank_parity(&lines, cs, ce).is_none());
    }

    #[test]
    fn unbalanced_push_ret_dispatch_stub_treated_as_indirect_jump() {
        let lines = parse_lines(
            "\
Actor_disp_step:
    push hl
    ld a, (hl)
    add a, a
    ld e, a
    ld d, 0
    ld hl, Actor_vtbl_step
    add hl, de
    ld e, (hl)
    inc hl
    ld d, (hl)
    pop hl
    push de
    ret
no_hl_push_ret:
    ld de, 0x1234
    push de
    ret
balanced_push_pop:
    push ix
    ld a, 1
    pop ix
    ret ; @live=-
",
        );
        let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
        let spans = fn_span_map(&lines, &kinds);
        let summaries = compute_module_callee_summaries(&lines, &HashMap::new());
        let all = all_gpr_mask();

        for stub in ["Actor_disp_step", "no_hl_push_ret"] {
            assert_eq!(summaries.fn_clobbers[stub], all, "{stub} must clobber all");
            assert!(
                !summaries.fn_preserves_regs.contains_key(stub),
                "{stub} must preserve no regs"
            );
            for reg in [Reg16::HL, Reg16::IX, Reg16::IY, Reg16::BC] {
                assert!(
                    !local_fn_preserves_reg(&lines, &kinds, &spans, stub, reg),
                    "{stub} must not locally preserve {reg:?}"
                );
            }
            assert!(
                !summaries.fn_no_hl_input.contains(stub),
                "{stub} must be excluded from no_hl_input"
            );
            assert!(
                !summaries.fn_no_mem_write.contains(stub),
                "{stub} must be excluded from no_mem_write"
            );
        }

        // Balanced `push ix; ...; pop ix; ret` must NOT trigger the dispatch detector.
        assert_ne!(summaries.fn_clobbers["balanced_push_pop"], all);
        assert!(summaries.fn_preserves_regs["balanced_push_pop"].contains(RegSet::r16(Reg16::HL)));
        assert!(summaries.fn_no_hl_input.contains("balanced_push_pop"));
        assert!(summaries.fn_no_mem_write.contains("balanced_push_pop"));
    }
}
