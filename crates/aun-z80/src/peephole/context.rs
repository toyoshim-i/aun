//! Shared inter-procedural callee summaries and per-chunk analysis context for Z80 peepholes.
//!
//! Consolidates the whole-module callee summaries (previously split across `size_peep.rs` and
//! `hal_cleanups_ext.rs`) and caches per-chunk `RuleKind` views, function spans, and Uchiguri
//! base resolution in [`PeepholeFnContext`] so passes avoid repeated `rule_view` / span scans.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::index_copy::{collect_fn_spans, known_runtime_call_abi};
use super::liveness::{build_label_pos, is_overwritten_on_entry};
use super::{RuleKind, detect_uchiguri_base, rule_view};
use crate::lir::{
    ControlFlow, LirInst, LirItem, LirLine, LirRegion, MemoryAddress, MemoryKind, Reg8, Reg16,
    RegSet, SymExpr,
};

/// Whole-module callee clobber, register-preservation, and entry-dead-register summaries
/// precomputed before per-function parallel peephole splits the LIR stream (#732, #775).
#[derive(Debug, Default)]
pub(super) struct ModuleCalleeSummaries {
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

impl ModuleCalleeSummaries {
    /// Builds a Stage-1 summary carrying only per-callee entry dead-register bitmasks.
    pub(super) fn entry_dead_only(fn_entry_dead_mask: HashMap<String, u8>) -> Arc<Self> {
        Arc::new(Self {
            fn_entry_dead_mask,
            has_full_summaries: false,
            ..Self::default()
        })
    }
}

thread_local! {
    /// Active whole-module summaries scoped across a parallel Stage-1 or Stage-2 chunk run.
    static ACTIVE_MODULE_SUMMARIES: RefCell<Option<Arc<ModuleCalleeSummaries>>> =
        const { RefCell::new(None) };
}

pub(super) fn with_module_callee_summaries<R>(
    summaries: Arc<ModuleCalleeSummaries>,
    f: impl FnOnce() -> R,
) -> R {
    struct Reset(Option<Arc<ModuleCalleeSummaries>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE_MODULE_SUMMARIES.with(|c| *c.borrow_mut() = self.0.take());
        }
    }
    let prev = ACTIVE_MODULE_SUMMARIES.with(|c| c.borrow_mut().replace(summaries));
    let _guard = Reset(prev);
    f()
}

pub(super) fn active_module_summaries() -> Option<Arc<ModuleCalleeSummaries>> {
    ACTIVE_MODULE_SUMMARIES.with(|c| c.borrow().clone())
}

pub(super) fn callee_preserves_reg(target: &str, reg: Reg16) -> bool {
    let mask = RegSet::r16(reg);
    ACTIVE_MODULE_SUMMARIES.with(|c| {
        c.borrow()
            .as_ref()
            .filter(|ms| ms.has_full_summaries)
            .and_then(|ms| ms.fn_preserves_regs.get(target))
            .is_some_and(|p| p.contains(mask))
    })
}

pub(super) fn callee_entry_dead_mask(target: &str) -> Option<u8> {
    ACTIVE_MODULE_SUMMARIES.with(|c| {
        c.borrow()
            .as_ref()
            .and_then(|ms| ms.fn_entry_dead_mask.get(target).copied())
    })
}

pub(super) fn callee_kills_a(target: &str) -> bool {
    ACTIVE_MODULE_SUMMARIES.with(|c| {
        c.borrow()
            .as_ref()
            .filter(|ms| ms.has_full_summaries)
            .is_some_and(|ms| ms.fn_kills_a.contains(target))
    })
}

pub(super) fn has_full_module_summaries() -> bool {
    ACTIVE_MODULE_SUMMARIES.with(|c| c.borrow().as_ref().is_some_and(|ms| ms.has_full_summaries))
}

pub(super) fn callee_clobbers(target: &str) -> Option<RegSet> {
    ACTIVE_MODULE_SUMMARIES.with(|c| {
        c.borrow()
            .as_ref()
            .filter(|ms| ms.has_full_summaries)
            .and_then(|ms| ms.fn_clobbers.get(target).copied())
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
        let module_summaries = active_module_summaries();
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
    let mask = RegSet::r16(reg);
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
                if eff.is_reg_opaque()
                    || !matches!(eff.flow, ControlFlow::Next | ControlFlow::Branch { .. })
                    || eff.reads.intersects(mask)
                    || eff.writes.intersects(mask)
                {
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
    let mut map: HashMap<String, u8> = HashMap::new();
    for (fn_s, fn_e) in fn_spans {
        let RuleKind::Label(lbl) = &kinds[fn_s] else {
            continue;
        };
        if !called_targets.contains(lbl.as_str()) {
            continue;
        }
        let label_pos = build_label_pos(&kinds, fn_s, fn_e);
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
            if is_overwritten_on_entry(lines, &kinds, fn_e, &label_pos, fn_s + 1, RegSet::r8(r8)) {
                mask |= dead_reg_mask_bit(reg_name);
            }
        }
        if mask != 0 {
            map.insert(lbl.clone(), mask);
        }
    }
    Arc::new(map)
}

pub(super) fn all_gpr_mask() -> RegSet {
    RegSet::r8(Reg8::A)
        | RegSet::r16(Reg16::BC)
        | RegSet::r16(Reg16::DE)
        | RegSet::r16(Reg16::HL)
        | RegSet::r16(Reg16::IX)
        | RegSet::r16(Reg16::IY)
}

pub(super) fn compute_module_callee_summaries(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> Arc<ModuleCalleeSummaries> {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let fn_clobbers = compute_lir_fn_clobbers(lines, &kinds, &fn_spans)
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    let fn_kills_a = compute_fn_kills_a_on_entry(lines, &fn_spans)
        .into_iter()
        .map(str::to_string)
        .collect();
    let mut fn_preserves_regs: HashMap<String, RegSet> = HashMap::new();
    let check_regs = [Reg16::HL, Reg16::IX, Reg16::IY];
    for (fi, &(fs, fe)) in fn_spans.iter().enumerate() {
        let LirItem::Label(name) = &lines[fs].item else {
            continue;
        };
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
                        if eff.is_reg_opaque()
                            || eff.reads.intersects(mask)
                            || eff.writes.intersects(mask)
                        {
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
    let fn_no_hl_input = compute_fn_no_hl_input(lines, &fn_spans)
        .into_iter()
        .map(str::to_string)
        .collect();
    let fn_no_mem_write = compute_fn_no_mem_write(lines, &kinds, &fn_spans, fn_private_ranges)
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

/// Computes conservative transitive register clobber sets for every local function in `lines`
/// using fixed-point propagation over `Call` / cross-function `Jp` targets and
/// `known_runtime_call_abi` (#714).
pub(super) fn compute_lir_fn_clobbers<'a>(
    lines: &'a [LirLine],
    kinds: &[RuleKind],
    fn_spans: &[(usize, usize)],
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

        let mut local_labels: HashSet<&'a str> = HashSet::new();
        for l in &lines[s..e] {
            if let LirItem::Label(lbl) = &l.item {
                local_labels.insert(lbl.as_str());
            }
        }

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
                    _ => clob |= inst.effects().writes,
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
                let add = name_to_idx.get(tgt).map_or(all_regs, |&ti| summary[ti]);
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
                    if eff.is_reg_opaque() {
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
            let mut never_reads_hl = true;
            for line in &lines[(s + 1)..e] {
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
                        if eff.is_reg_opaque() || eff.reads.intersects(h_mask | l_mask) {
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
                        if eff.is_reg_opaque() {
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
                let callee_writes = name_to_idx.get(tgt).is_none_or(|&ti| writes_mem[ti]);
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
