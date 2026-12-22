//! Extended HAL / I/O peephole cleanups (#714):
//! 1. `inc/dec r; ld a, r; or a; jr/jp z|nz, L` -> `inc/dec r; jr/jp z|nz, L`.
//! 2. `ld hi_dst, hi_src; ld lo_dst, lo_src; ld a, hi_dst` (dead `hi_dst`) -> `ld lo_dst, lo_src; ld a, hi_src`.
//! 3. Hoist `ld a, (addr); ld arg, a` before a pure `A`-computing chain to drop `ld tmp, a` / `ld a, tmp`.
//! 4. Strip redundant `ld a, r; push af; ...; pop af; ld r, a` saves when `r` is preserved across the BB span.
//! 5. Demote `push hl; pop iy` cursor (`ld 0(iy), r` / `ld r, 0(iy)` / `inc/dec iy`) to `HL` when
//!    `HL` is unused and preserved by all callees in the tail region, and drop unused `push/pop iy`.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::buffer::LineBuffer;
use super::hal_cleanups::{is_private_ram, rewrite_inst_unit_to_hl};
use super::index_copy::{collect_fn_spans, is_dead_at, known_runtime_call_abi};
use super::{RuleKind, rule_view};
use crate::lir::{
    AluOp8, Cond, FlagSet, IndexReg, LirInst, LirItem, LirLine, LirRegion, MemoryAddress,
    MemoryKind, Op8, Reg8, Reg16, RegSet, SymExpr,
};

/// Whole-module callee clobber, register-preservation, and entry-`A`-kill summaries
/// precomputed before per-function parallel peephole splits the LIR stream (#732).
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
}

thread_local! {
    static MODULE_CALLEE_SUMMARIES: RefCell<Option<Arc<ModuleCalleeSummaries>>> =
        const { RefCell::new(None) };
}

pub(super) fn module_callee_preserves_reg(target: &str, reg: Reg16) -> bool {
    let mask = RegSet::r16(reg);
    MODULE_CALLEE_SUMMARIES.with(|c| {
        c.borrow()
            .as_ref()
            .and_then(|ms| ms.fn_preserves_regs.get(target))
            .is_some_and(|p| p.contains(mask))
    })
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
                        if eff.unknown || eff.reads.intersects(mask) || eff.writes.intersects(mask)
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
    Arc::new(ModuleCalleeSummaries {
        fn_clobbers,
        fn_kills_a,
        fn_preserves_regs,
        fn_no_hl_input,
        fn_no_mem_write,
    })
}

pub(super) fn with_module_callee_summaries<R>(
    summaries: Arc<ModuleCalleeSummaries>,
    f: impl FnOnce() -> R,
) -> R {
    struct Reset(Option<Arc<ModuleCalleeSummaries>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            MODULE_CALLEE_SUMMARIES.with(|c| *c.borrow_mut() = self.0.take());
        }
    }
    let prev = MODULE_CALLEE_SUMMARIES.with(|c| c.borrow_mut().replace(summaries));
    let _guard = Reset(prev);
    f()
}

pub(super) fn all_gpr_mask() -> RegSet {
    RegSet::r8(Reg8::A)
        | RegSet::r16(Reg16::BC)
        | RegSet::r16(Reg16::DE)
        | RegSet::r16(Reg16::HL)
        | RegSet::r16(Reg16::IX)
        | RegSet::r16(Reg16::IY)
}

/// Computes conservative transitive register clobber sets for every local function in `lines`
/// using fixed-point propagation over `Call` / cross-function `Jp` targets and
/// `known_runtime_call_abi` (#714).
fn compute_lir_fn_clobbers<'a>(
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
        // #790: Runtime helpers and shared tails can be split across adjacent spans by
        // `collect_fn_spans`; propagate clobbers across fallthrough when this span does not
        // end in an unconditional control transfer.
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

/// Returns the set of local functions whose entry block unconditionally kills `A` (writes `A`
/// before any read of `A`, branch, call, or inline asm), such as `stream_get` (`in a, (n); ret`).
fn compute_fn_kills_a_on_entry<'a>(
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

/// Returns the set of local functions whose entry block provably never reads `H` or `L` as an
/// input (either both `H` and `L` are overwritten before any read, or the function returns
/// without reading `H`/`L` or taking any branch/call/asm) (#742).
fn compute_fn_no_hl_input<'a>(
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
                    if eff.unknown {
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
        // Fallback: if the entire function body never reads `H` or `L` (and has no unknown
        // calls/asm), it cannot take `HL` as an input parameter even if it contains branches.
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
                        if eff.unknown || eff.reads.intersects(h_mask | l_mask) {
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
/// non-own-private-spill) memory writes (e.g. `scale`, `wait_vsync_now`, `__aun_mul8`) (#742).
fn compute_fn_no_mem_write<'a>(
    lines: &'a [LirLine],
    kinds: &[RuleKind],
    fn_spans: &[(usize, usize)],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> HashSet<&'a str> {
    let uchiguri_base = super::detect_uchiguri_base(lines).unwrap_or(0);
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
        let is_own_priv = |addr: &crate::lir::SymExpr| -> bool {
            let Some(ranges) = own_priv else {
                return false;
            };
            let abs = match addr {
                crate::lir::SymExpr::Sym(s) if s == "__aun_ram" => Some(uchiguri_base),
                crate::lir::SymExpr::SymOffset(s, off) if s == "__aun_ram" && *off >= 0 => {
                    Some(uchiguri_base.wrapping_add(*off as u16))
                }
                _ => None,
            };
            abs.is_some_and(|a| ranges.iter().any(|&(lo, hi)| a >= lo && a < hi))
        };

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
                        if eff.unknown {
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
                                MemoryAddress::Fixed(addr) if is_own_priv(addr)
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

/// Local CFG deadness check for #714 Sub-passes 1 & 2, aware that:
/// - Unconditional `call` ignores flags and kills `A` when the callee kills `A` on entry.
/// - `djnz` reads/writes only `B` (never flags or `A`).
/// - Unannotated `ret` in Aun Z80 ABI can return `A`/`DE`/`HL` (never `B`/`C` or flags).
#[allow(clippy::too_many_arguments)]
pub(super) fn is_dead_714(
    lines: &[LirLine],
    end: usize,
    label_pos: &HashMap<&str, usize>,
    fn_kills_a: &HashSet<&str>,
    from_idx: usize,
    reg_mask: RegSet,
    flag_mask: FlagSet,
    deleting_write: bool,
) -> bool {
    let a_mask = RegSet::r8(Reg8::A);
    let abi_ret_mask = a_mask | RegSet::r16(Reg16::DE) | RegSet::r16(Reg16::HL);
    let bc_mask = RegSet::r16(Reg16::BC);
    let mut visited: HashSet<(usize, u16, u8)> = HashSet::new();
    let mut work: Vec<(usize, RegSet, FlagSet)> = vec![(from_idx, reg_mask, flag_mask)];
    while let Some((mut cur, mut rem_regs, mut rem_flags)) = work.pop() {
        while cur < end {
            if rem_regs == RegSet::NONE && rem_flags == FlagSet::NONE {
                break;
            }
            if !visited.insert((cur, rem_regs.bits(), rem_flags.bits())) {
                break;
            }
            if visited.len() > 256 {
                return false;
            }
            if matches!(lines[cur].annotations.region, Some(LirRegion::AsmBegin)) {
                return false;
            }
            match &lines[cur].item {
                LirItem::Blank
                | LirItem::Comment(_)
                | LirItem::Label(_)
                | LirItem::Region(LirRegion::VolatileBegin | LirRegion::VolatileEnd) => {
                    cur += 1;
                }
                LirItem::Inst(inst) => match inst {
                    LirInst::Call {
                        cond: None, target, ..
                    } => {
                        if rem_regs == a_mask && fn_kills_a.contains(target.as_str()) {
                            rem_regs = RegSet::NONE;
                        }
                        if rem_regs != RegSet::NONE {
                            return false;
                        }
                        break;
                    }
                    LirInst::Ret(None) => {
                        let mut live = lines[cur]
                            .annotations
                            .live
                            .as_ref()
                            .map_or(abi_ret_mask, |r| {
                                r.iter().fold(RegSet::NONE, |acc, &x| acc | RegSet::r8(x))
                            });
                        if deleting_write {
                            // `B`/`C` are never Z80 ABI return registers (only IPRA-preserved);
                            // deleting a write to `B`/`C` cannot violate IPRA preservation.
                            live = live.without(bc_mask);
                        }
                        if live.intersects(rem_regs) {
                            return false;
                        }
                        break;
                    }
                    LirInst::Djnz(target) => {
                        if rem_regs.intersects(RegSet::r8(Reg8::B)) {
                            return false;
                        }
                        let Some(&tp) = label_pos.get(target.as_str()) else {
                            return false;
                        };
                        work.push((tp, rem_regs, rem_flags));
                        cur += 1;
                    }
                    LirInst::Jr { cond: None, target } | LirInst::Jp { cond: None, target } => {
                        let Some(&tp) = label_pos.get(target.as_str()) else {
                            return false;
                        };
                        work.push((tp, rem_regs, rem_flags));
                        break;
                    }
                    LirInst::Jr {
                        cond: Some(_),
                        target,
                    }
                    | LirInst::Jp {
                        cond: Some(_),
                        target,
                    } => {
                        let eff = inst.effects();
                        if eff.flags_read.intersects(rem_flags) {
                            return false;
                        }
                        let Some(&tp) = label_pos.get(target.as_str()) else {
                            return false;
                        };
                        work.push((tp, rem_regs, rem_flags));
                        cur += 1;
                    }
                    LirInst::Call { cond: Some(_), .. }
                    | LirInst::Ret(Some(_))
                    | LirInst::Reti
                    | LirInst::Retn
                    | LirInst::JpInd(_)
                    | LirInst::Halt => return false,
                    _ => {
                        let eff = inst.effects();
                        if eff.reads.intersects(rem_regs) || eff.flags_read.intersects(rem_flags) {
                            return false;
                        }
                        rem_regs = rem_regs.without(eff.writes);
                        rem_flags = rem_flags.without(eff.flags_written);
                        cur += 1;
                    }
                },
                _ => return false,
            }
        }
    }
    true
}

pub(super) fn cleanup_hal_714_patterns(
    lines: &[LirLine],
    no_bc_fns: &HashSet<String>,
    size_mode: bool,
) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let module_summaries = MODULE_CALLEE_SUMMARIES.with(|c| c.borrow().clone());
    let mut fn_clobbers = compute_lir_fn_clobbers(lines, &kinds, &fn_spans);
    let mut fn_kills_a = compute_fn_kills_a_on_entry(lines, &fn_spans);
    let mut fn_no_hl_input = compute_fn_no_hl_input(lines, &fn_spans);
    let empty_priv: HashMap<String, Vec<(u16, u16)>> = HashMap::new();
    let mut fn_no_mem_write = compute_fn_no_mem_write(lines, &kinds, &fn_spans, &empty_priv);
    if let Some(ref ms) = module_summaries {
        for (k, &v) in &ms.fn_clobbers {
            fn_clobbers.entry(k.as_str()).or_insert(v);
        }
        for k in &ms.fn_kills_a {
            fn_kills_a.insert(k.as_str());
        }
        for k in &ms.fn_no_hl_input {
            fn_no_hl_input.insert(k.as_str());
        }
        for k in &ms.fn_no_mem_write {
            fn_no_mem_write.insert(k.as_str());
        }
    }
    let all_regs = all_gpr_mask();

    let mut external_targets: HashMap<&str, usize> = HashMap::new();
    for (fi, &(s, e)) in fn_spans.iter().enumerate() {
        for line in &lines[s..e] {
            if let LirItem::Inst(
                LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target),
            ) = &line.item
            {
                let entry = external_targets.entry(target.as_str()).or_insert(fi);
                if *entry != fi {
                    *entry = usize::MAX;
                }
            }
        }
    }

    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;

    for (fi, &(start, end)) in fn_spans.iter().enumerate() {
        while cursor < start {
            out.push(lines[cursor].clone());
            cursor += 1;
        }
        cursor = end;

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut delete: HashSet<usize> = HashSet::new();

        let next_in_bb = |mut idx: usize, del: &HashSet<usize>, fl: &[LirLine]| -> Option<usize> {
            while idx < end {
                if del.contains(&idx) {
                    idx += 1;
                    continue;
                }
                if fl[idx - start].annotations.region.is_some() {
                    return None;
                }
                match &fl[idx - start].item {
                    LirItem::Blank | LirItem::Comment(_) => idx += 1,
                    LirItem::Inst(_) => return Some(idx),
                    _ => return None,
                }
            }
            None
        };

        // Sub-pass 1: `inc/dec r; ld a, r; or a; jr/jp z|nz, L` -> `inc/dec r; jr/jp z|nz, L`.
        for i in start..end {
            if delete.contains(&i) {
                continue;
            }
            let r = match &fn_lines[i - start].item {
                LirItem::Inst(LirInst::Inc8(Op8::Reg(r)) | LirInst::Dec8(Op8::Reg(r))) => *r,
                _ => continue,
            };
            let Some(i1) = next_in_bb(i + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i2) = next_in_bb(i1 + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i3) = next_in_bb(i2 + 1, &delete, &fn_lines) else {
                continue;
            };
            let is_ld_or = matches!(
                &fn_lines[i1 - start].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(r2),
                }) if *r2 == r
            ) && matches!(
                &fn_lines[i2 - start].item,
                LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::A),
                })
            );
            if !is_ld_or {
                continue;
            }
            let tgt = match &fn_lines[i3 - start].item {
                LirItem::Inst(
                    LirInst::Jr {
                        cond: Some(Cond::Z | Cond::NZ),
                        target,
                    }
                    | LirInst::Jp {
                        cond: Some(Cond::Z | Cond::NZ),
                        target,
                    },
                ) => target.as_str(),
                _ => continue,
            };
            let Some(&tgt_pos) = label_pos.get(tgt) else {
                continue;
            };
            if is_dead_714(
                lines,
                end,
                &label_pos,
                &fn_kills_a,
                i3,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
                false,
            ) && is_dead_714(
                lines,
                end,
                &label_pos,
                &fn_kills_a,
                i3 + 1,
                RegSet::NONE,
                FlagSet::ALL,
                false,
            ) && is_dead_714(
                lines,
                end,
                &label_pos,
                &fn_kills_a,
                tgt_pos,
                RegSet::NONE,
                FlagSet::ALL,
                false,
            ) {
                delete.insert(i1);
                delete.insert(i2);
            }
        }

        // Sub-pass 2: `ld hi_dst, hi_src; ld lo_dst, lo_src; ld a, hi_dst` (dead `hi_dst`).
        for i in start..end {
            if delete.contains(&i) {
                continue;
            }
            let (hi_dst, hi_src) = match &fn_lines[i - start].item {
                LirItem::Inst(LirInst::Ld8 {
                    dst,
                    src: Op8::Reg(src),
                }) if *dst != Reg8::A && *dst != *src => (*dst, *src),
                _ => continue,
            };
            let Some(i1) = next_in_bb(i + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i2) = next_in_bb(i1 + 1, &delete, &fn_lines) else {
                continue;
            };
            let ok_mid = matches!(
                &fn_lines[i1 - start].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: lo_dst,
                    src: Op8::Reg(lo_src),
                }) if *lo_dst != hi_src && *lo_dst != hi_dst && *lo_src != hi_dst
            );
            let ok_end = matches!(
                &fn_lines[i2 - start].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(r),
                }) if *r == hi_dst
            );
            if ok_mid
                && ok_end
                && is_dead_714(
                    lines,
                    end,
                    &label_pos,
                    &fn_kills_a,
                    i2 + 1,
                    RegSet::r8(hi_dst),
                    FlagSet::NONE,
                    true,
                )
            {
                delete.insert(i);
                fn_lines[i2 - start] = LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(hi_src),
                });
            }
        }

        // Sub-pass 3: hoist `ld a, (addr); ld arg, a` before a pure `A`-computing chain.
        for k0 in start..end {
            if delete.contains(&k0) {
                continue;
            }
            let tmp = match &fn_lines[k0 - start].item {
                LirItem::Inst(LirInst::Ld8 {
                    dst,
                    src: Op8::Reg(Reg8::A),
                }) if *dst != Reg8::A => *dst,
                _ => continue,
            };
            let Some(k1) = next_in_bb(k0 + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(k2) = next_in_bb(k1 + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(k3) = next_in_bb(k2 + 1, &delete, &fn_lines) else {
                continue;
            };
            let LirItem::Inst(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: ref mem_addr,
            }) = fn_lines[k1 - start].item
            else {
                continue;
            };
            if !is_private_ram(mem_addr) {
                continue;
            }
            let arg = match &fn_lines[k2 - start].item {
                LirItem::Inst(LirInst::Ld8 {
                    dst,
                    src: Op8::Reg(Reg8::A),
                }) if *dst != Reg8::A && *dst != tmp => *dst,
                _ => continue,
            };
            if !matches!(
                &fn_lines[k3 - start].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(t),
                }) if *t == tmp
            ) || !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                k3 + 1,
                RegSet::r8(tmp),
                FlagSet::NONE,
            ) {
                continue;
            }
            let mut chain_indices: Vec<usize> = Vec::new();
            let mut scan = k0;
            let mut found_head = false;
            while scan > start {
                scan -= 1;
                if delete.contains(&scan) {
                    continue;
                }
                if fn_lines[scan - start].annotations.region.is_some() {
                    break;
                }
                match &fn_lines[scan - start].item {
                    LirItem::Blank | LirItem::Comment(_) => continue,
                    LirItem::Inst(inst) => match inst {
                        LirInst::Alu8 {
                            op: AluOp8::And | AluOp8::Or | AluOp8::Xor | AluOp8::Add | AluOp8::Sub,
                            src: Op8::Imm(_),
                        }
                        | LirInst::Alu8 {
                            op: AluOp8::Add,
                            src: Op8::Reg(Reg8::A),
                        }
                        | LirInst::Rrca
                        | LirInst::Rlca
                        | LirInst::Rra
                        | LirInst::Rla
                        | LirInst::Cpl => chain_indices.push(scan),
                        LirInst::Ld8 {
                            dst: Reg8::A,
                            src: src_op,
                        } => {
                            let src_ok = match src_op {
                                Op8::Reg(r) => *r != Reg8::A && *r != arg,
                                Op8::Indexed(_, _) => true,
                                Op8::HlInd => arg != Reg8::H && arg != Reg8::L,
                                _ => false,
                            };
                            if src_ok {
                                chain_indices.push(scan);
                                found_head = true;
                            }
                            break;
                        }
                        _ => break,
                    },
                    _ => break,
                }
            }
            if !found_head {
                continue;
            }
            chain_indices.reverse();
            let ld_mem_line = fn_lines[k1 - start].clone();
            let ld_arg_line = fn_lines[k2 - start].clone();
            let saved_chain: Vec<LirLine> = chain_indices
                .iter()
                .map(|&idx| fn_lines[idx - start].clone())
                .collect();
            let mut slots = chain_indices;
            slots.push(k0);
            slots.push(k1);
            fn_lines[slots[0] - start] = ld_mem_line;
            fn_lines[slots[1] - start] = ld_arg_line;
            for (slot, line) in slots[2..].iter().zip(saved_chain) {
                fn_lines[*slot - start] = line;
            }
            delete.insert(k2);
            delete.insert(k3);
        }

        // Sub-pass 4: strip redundant `ld a, r; push af; ...; pop af; ld r, a`.
        for i in start..end {
            if delete.contains(&i) {
                continue;
            }
            let saved_r = match &fn_lines[i - start].item {
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(r),
                }) if *r != Reg8::A => *r,
                _ => continue,
            };
            let Some(i_push) = next_in_bb(i + 1, &delete, &fn_lines) else {
                continue;
            };
            if !matches!(
                &fn_lines[i_push - start].item,
                LirItem::Inst(LirInst::Push(Reg16::AF))
            ) {
                continue;
            }
            let Some(after_push) = next_in_bb(i_push + 1, &delete, &fn_lines) else {
                continue;
            };
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                after_push,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
            ) {
                continue;
            }
            let saved_mask = RegSet::r8(saved_r);
            let mut depth = 1i32;
            let mut cur = after_push;
            let mut matched_pop = None;
            let mut clobbered = false;
            while cur < end {
                if delete.contains(&cur) {
                    cur += 1;
                    continue;
                }
                if fn_lines[cur - start].annotations.region.is_some() {
                    clobbered = true;
                    break;
                }
                match &fn_lines[cur - start].item {
                    LirItem::Blank | LirItem::Comment(_) => {
                        cur += 1;
                        continue;
                    }
                    LirItem::Inst(inst) => match inst {
                        LirInst::Push(_) => depth += 1,
                        LirInst::Pop(rr) => {
                            depth -= 1;
                            if depth == 0 {
                                if *rr == Reg16::AF {
                                    matched_pop = Some(cur);
                                }
                                break;
                            }
                            if RegSet::r16(*rr).intersects(saved_mask) {
                                clobbered = true;
                                break;
                            }
                        }
                        LirInst::Call { target, .. } => {
                            let c = known_runtime_call_abi(target)
                                .map(|(_, cl)| cl)
                                .or_else(|| fn_clobbers.get(target.as_str()).copied())
                                .unwrap_or(all_regs);
                            if c.intersects(saved_mask) {
                                clobbered = true;
                                break;
                            }
                        }
                        LirInst::Jp { .. }
                        | LirInst::Jr { .. }
                        | LirInst::Djnz(_)
                        | LirInst::JpInd(_)
                        | LirInst::Ret(_)
                        | LirInst::Reti
                        | LirInst::Retn => {
                            clobbered = true;
                            break;
                        }
                        _ => {
                            if inst.effects().writes.intersects(saved_mask) {
                                clobbered = true;
                                break;
                            }
                        }
                    },
                    _ => {
                        clobbered = true;
                        break;
                    }
                }
                cur += 1;
            }
            let Some(i_pop) = (!clobbered).then_some(matched_pop).flatten() else {
                continue;
            };
            let Some(i_restore) = next_in_bb(i_pop + 1, &delete, &fn_lines) else {
                continue;
            };
            if !matches!(
                &fn_lines[i_restore - start].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst,
                    src: Op8::Reg(Reg8::A),
                }) if *dst == saved_r
            ) || !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                i_restore + 1,
                RegSet::r8(Reg8::A),
                FlagSet::ALL,
            ) {
                continue;
            }
            delete.insert(i);
            delete.insert(i_push);
            delete.insert(i_pop);
            delete.insert(i_restore);
            let mut prev_inst = None;
            let mut p = i_pop;
            while p > after_push {
                p -= 1;
                if !delete.contains(&p) && matches!(fn_lines[p - start].item, LirItem::Inst(_)) {
                    prev_inst = Some(p);
                    break;
                }
            }
            if let Some(i_pre) = prev_inst
                && let Some(i_post) = next_in_bb(i_restore + 1, &delete, &fn_lines)
                && let LirItem::Inst(LirInst::Ld8 {
                    dst: tmp_e,
                    src: Op8::Reg(Reg8::A),
                }) = fn_lines[i_pre - start].item
                && matches!(
                    fn_lines[i_post - start].item,
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(t2),
                    }) if t2 == tmp_e
                )
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    i_post + 1,
                    RegSet::r8(tmp_e),
                    FlagSet::NONE,
                )
            {
                delete.insert(i_pre);
                delete.insert(i_post);
            }
        }

        // Sub-pass 5: demote `push hl; pop iy` cursor to `HL` when `HL` is unused and preserved.
        let hl_mask = RegSet::r16(Reg16::HL);
        let iy_mask = RegSet::r16(Reg16::IY);
        let mut init_pair: Option<(usize, usize)> = None;
        let mut multiple_iy_init = false;
        for idx in start..end {
            if delete.contains(&idx) {
                continue;
            }
            if matches!(
                fn_lines[idx - start].item,
                LirItem::Inst(LirInst::Push(Reg16::HL))
            ) && let Some(next_i) = next_in_bb(idx + 1, &delete, &fn_lines)
                && matches!(
                    fn_lines[next_i - start].item,
                    LirItem::Inst(LirInst::Pop(Reg16::IY))
                )
            {
                if init_pair.is_some() {
                    multiple_iy_init = true;
                } else {
                    init_pair = Some((idx, next_i));
                }
            }
        }
        if !multiple_iy_init && let Some((p_hl, p_iy)) = init_pair {
            let mut can_demote = true;
            let mut push_iy_positions: Vec<usize> = Vec::new();
            let mut pop_iy_positions: Vec<usize> = Vec::new();
            for idx in start..p_hl {
                if delete.contains(&idx) {
                    continue;
                }
                if fn_lines[idx - start].annotations.region.is_some() {
                    can_demote = false;
                    break;
                }
                if let LirItem::Inst(inst) = &fn_lines[idx - start].item {
                    if matches!(inst, LirInst::Push(Reg16::IY)) {
                        push_iy_positions.push(idx);
                    } else if inst.effects().reads.intersects(iy_mask)
                        || inst.effects().writes.intersects(iy_mask)
                    {
                        can_demote = false;
                        break;
                    }
                    if let LirInst::Jp { target, .. }
                    | LirInst::Jr { target, .. }
                    | LirInst::Djnz(target) = inst
                        && let Some(&tp) = label_pos.get(target.as_str())
                        && tp > p_hl
                    {
                        can_demote = false;
                        break;
                    }
                }
            }
            let mut rewrites: Vec<(usize, LirInst)> = Vec::new();
            let mut clobbering_calls: HashSet<usize> = HashSet::new();
            let mut has_call = false;
            if can_demote {
                for idx in (p_iy + 1)..end {
                    if delete.contains(&idx) {
                        continue;
                    }
                    if fn_lines[idx - start].annotations.region.is_some() {
                        can_demote = false;
                        break;
                    }
                    if let LirItem::Inst(inst) = &fn_lines[idx - start].item {
                        match inst {
                            LirInst::Pop(Reg16::IY) => pop_iy_positions.push(idx),
                            LirInst::Push(Reg16::IY) | LirInst::JpInd(_) => {
                                can_demote = false;
                                break;
                            }
                            LirInst::Call { cond, target } => {
                                has_call = true;
                                let c = known_runtime_call_abi(target)
                                    .map(|(_, cl)| cl)
                                    .or_else(|| fn_clobbers.get(target.as_str()).copied())
                                    .unwrap_or(all_regs);
                                if c.intersects(hl_mask) {
                                    // #742 C4: wrap HL-clobbering calls that do not take HL as
                                    // input with `push hl; call; pop hl` when strictly smaller.
                                    if cond.is_none() && fn_no_hl_input.contains(target.as_str()) {
                                        clobbering_calls.insert(idx);
                                    } else {
                                        can_demote = false;
                                        break;
                                    }
                                }
                            }
                            LirInst::Jp { target, .. }
                            | LirInst::Jr { target, .. }
                            | LirInst::Djnz(target) => {
                                if label_pos.get(target.as_str()).is_none_or(|&tp| tp <= p_iy) {
                                    can_demote = false;
                                    break;
                                }
                            }
                            _ => {
                                let eff = inst.effects();
                                if eff.reads.intersects(hl_mask) || eff.writes.intersects(hl_mask) {
                                    can_demote = false;
                                    break;
                                }
                                if eff.reads.intersects(iy_mask) || eff.writes.intersects(iy_mask) {
                                    if let Some(rw) = rewrite_inst_unit_to_hl(inst, IndexReg::IY) {
                                        rewrites.push((idx, rw));
                                    } else {
                                        can_demote = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let has_external_label = (start..end).any(|idx| {
                matches!(&fn_lines[idx - start].item, LirItem::Label(lbl)
                    if idx > start
                        && external_targets
                            .get(lbl.as_str())
                            .is_some_and(|&owner| owner != fi))
            });
            let can_strip_iy_save =
                !has_external_label && push_iy_positions.len() == 1 && !pop_iy_positions.is_empty();
            let wrap_profitable = if clobbering_calls.is_empty() {
                true
            } else if !can_strip_iy_save {
                false
            } else {
                let rewrite_savings: usize = rewrites
                    .iter()
                    .map(|(_, rw)| match rw {
                        LirInst::Inc16(_) | LirInst::Dec16(_) => 1,
                        _ => 2,
                    })
                    .sum();
                let total_savings = 3 + 2 + 2 * pop_iy_positions.len() + rewrite_savings;
                total_savings > 2 * clobbering_calls.len()
            };
            let mut wrapped_calls: HashSet<usize> = HashSet::new();
            if can_demote && has_call && !rewrites.is_empty() && wrap_profitable {
                delete.insert(p_hl);
                delete.insert(p_iy);
                for (idx, rw) in rewrites {
                    fn_lines[idx - start] = LirLine::from(rw);
                }
                wrapped_calls = clobbering_calls;
                if can_strip_iy_save {
                    delete.insert(push_iy_positions[0]);
                    for p in pop_iy_positions {
                        delete.insert(p);
                    }
                }
            }

            for (offset, line) in fn_lines.into_iter().enumerate() {
                let abs = start + offset;
                if !delete.contains(&abs) {
                    if wrapped_calls.contains(&abs) {
                        out.push(LirLine::from(LirInst::Push(Reg16::HL)));
                        out.push(line);
                        out.push(LirLine::from(LirInst::Pop(Reg16::HL)));
                    } else {
                        out.push(line);
                    }
                }
            }
            continue;
        }

        for (offset, line) in fn_lines.into_iter().enumerate() {
            if !delete.contains(&(start + offset)) {
                out.push(line);
            }
        }
    }
    while cursor < lines.len() {
        out.push(lines[cursor].clone());
        cursor += 1;
    }
    let out = super::hal_cleanups_742::demote_sequential_ix_reads_to_hl(
        &out,
        size_mode,
        &fn_clobbers,
        &fn_no_hl_input,
    );
    let out = super::hal_cleanups_742::hoist_invariant_ram_byte_in_call_loop(
        &out,
        &fn_clobbers,
        &fn_kills_a,
        &fn_no_hl_input,
        &fn_no_mem_write,
    );
    let out = super::hal_cleanups_742::keep_outer_loop_idx_cursor_via_push_pop(
        &out,
        &fn_clobbers,
        &fn_kills_a,
        &fn_no_hl_input,
        &fn_no_mem_write,
    );
    super::hal_cleanups_742::eliminate_leaf_ram_word_spills(&out, no_bc_fns)
}

/// Issue #721: sinks a redundant `ld (M), hl` store after a zero-guarded `u16` decrement
/// (`ld hl, (M); ld a, h; or l; jr/jp z, L; <pure non-branching arm>; L: ld (M), hl`)
/// above `L:` so the saturated zero path skips the no-op store and `optimize_cfg` can fold
/// `jr z, L; ...; L: ret` into `ret z`.
pub(super) fn sink_sat16_store_above_zero_join(lines: &[LirLine]) -> (LineBuffer, bool) {
    // Count all references to every label across the module so we only sink past a label
    // targeted exclusively by the zero-check branch.
    let mut label_refs: HashMap<&str, usize> = HashMap::new();
    for line in lines {
        if let LirItem::Inst(
            LirInst::Jp { target, .. }
            | LirInst::Jr { target, .. }
            | LirInst::Djnz(target)
            | LirInst::Call { target, .. },
        ) = &line.item
        {
            *label_refs.entry(target.as_str()).or_default() += 1;
        }
    }

    let n = lines.len();
    let mut out_lines: Vec<LirLine> = lines.to_vec();
    let mut changed = false;
    let mut in_guarded = false;

    let next_code = |mut idx: usize, buf: &[LirLine]| -> Option<usize> {
        while idx < n {
            if buf[idx].annotations.region.is_some() {
                return None;
            }
            match &buf[idx].item {
                LirItem::Blank | LirItem::Comment(_) => idx += 1,
                LirItem::Inst(_) => return Some(idx),
                _ => return None,
            }
        }
        None
    };

    let mut i = 0usize;
    while i < n {
        match out_lines[i].annotations.region {
            Some(LirRegion::VolatileBegin | LirRegion::AsmBegin) => {
                in_guarded = true;
                i += 1;
                continue;
            }
            Some(LirRegion::VolatileEnd | LirRegion::AsmEnd) => {
                in_guarded = false;
                i += 1;
                continue;
            }
            _ => {}
        }
        if in_guarded {
            i += 1;
            continue;
        }
        let LirItem::Inst(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: ref load_addr,
        }) = out_lines[i].item
        else {
            i += 1;
            continue;
        };
        let load_addr = load_addr.clone();
        let Some(i1) = next_code(i + 1, &out_lines) else {
            i += 1;
            continue;
        };
        let Some(i2) = next_code(i1 + 1, &out_lines) else {
            i += 1;
            continue;
        };
        let Some(i3) = next_code(i2 + 1, &out_lines) else {
            i += 1;
            continue;
        };
        let is_hl_zero_test = matches!(
            (&out_lines[i1].item, &out_lines[i2].item),
            (
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::H),
                }),
                LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::L),
                })
            ) | (
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::L),
                }),
                LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::H),
                })
            )
        );
        if !is_hl_zero_test {
            i += 1;
            continue;
        }
        let target_lbl = match &out_lines[i3].item {
            LirItem::Inst(
                LirInst::Jr {
                    cond: Some(Cond::Z),
                    target,
                }
                | LirInst::Jp {
                    cond: Some(Cond::Z),
                    target,
                },
            ) => target.clone(),
            _ => {
                i += 1;
                continue;
            }
        };
        if label_refs.get(target_lbl.as_str()).copied() != Some(1) {
            i += 1;
            continue;
        }
        // Scan the non-zero arm until `target_lbl:`, ensuring no branches/calls/guarded regions.
        let mut scan = i3 + 1;
        let mut lbl_idx = None;
        while scan < n {
            if out_lines[scan].annotations.region.is_some() {
                break;
            }
            match &out_lines[scan].item {
                LirItem::Blank | LirItem::Comment(_) => {
                    scan += 1;
                }
                LirItem::Label(lbl) if *lbl == target_lbl => {
                    lbl_idx = Some(scan);
                    break;
                }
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
                            | LirInst::Halt
                    ) {
                        break;
                    }
                    scan += 1;
                }
                _ => break,
            }
        }
        let Some(i_lbl) = lbl_idx else {
            i += 1;
            continue;
        };
        let Some(i_st) = next_code(i_lbl + 1, &out_lines) else {
            i += 1;
            continue;
        };
        let is_matching_store = matches!(
            &out_lines[i_st].item,
            LirItem::Inst(LirInst::St16Mem {
                addr,
                src: Reg16::HL,
            }) if *addr == load_addr
        );
        if !is_matching_store {
            i += 1;
            continue;
        }
        // Move `ld (M), hl` immediately before `target_lbl:`.
        let store_line = out_lines.remove(i_st);
        out_lines.insert(i_lbl, store_line);
        changed = true;
        i = i_st + 1;
    }

    (LineBuffer::from(out_lines), changed)
}

/// #858 / #860: Late peephole for redundant `ld a, (m1); ld d, a; ld a, src2; cp d` operand swaps
/// and page-aligned `ld de, (K << 8); add hl, de` high-byte lowering.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_fold_cmp_swap_or_page_add(
    lines: &[LirLine],
    kinds: &[super::RuleKind],
    i: usize,
    fn_e: usize,
    label_pos: &HashMap<&str, usize>,
    in_asm: bool,
    in_volatile: bool,
    out: &mut LineBuffer,
) -> Option<usize> {
    use super::index_copy::is_dead_at;
    use super::opt_wave::{inst_of, is_barrier_comment, next_inst_idx};
    use crate::lir::{FlagSet, RegSet, SymExpr};

    if !in_asm
        && !in_volatile
        && let Some(LirInst::LdMem8 {
            dst: Reg8::A,
            addr: addr1,
        }) = inst_of(&lines[i])
        && let Some(ld_d_idx) = next_inst_idx(lines, kinds, i + 1, fn_e)
        && !((i + 1)..ld_d_idx).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            inst_of(&lines[ld_d_idx]),
            Some(LirInst::Ld8 {
                dst: Reg8::D,
                src: Op8::Reg(Reg8::A),
            })
        )
        && let Some(ld_a2_idx) = next_inst_idx(lines, kinds, ld_d_idx + 1, fn_e)
        && !((ld_d_idx + 1)..ld_a2_idx).any(|k| is_barrier_comment(&lines[k]))
        && let Some(cp_idx) = next_inst_idx(lines, kinds, ld_a2_idx + 1, fn_e)
        && !((ld_a2_idx + 1)..cp_idx).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            inst_of(&lines[cp_idx]),
            Some(LirInst::Alu8 {
                op: AluOp8::Cp,
                src: Op8::Reg(Reg8::D),
            })
        )
        && is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            cp_idx + 1,
            RegSet::r8(Reg8::D),
            FlagSet::NONE,
        )
    {
        if let Some(LirInst::Ld8 {
            dst: Reg8::A,
            src: src2,
        }) = inst_of(&lines[ld_a2_idx])
            && !matches!(src2, Op8::Reg(Reg8::A | Reg8::D))
            && is_dead_at(
                lines,
                kinds,
                fn_e,
                label_pos,
                cp_idx + 1,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
            )
            && let Some(br_idx) = next_inst_idx(lines, kinds, cp_idx + 1, fn_e)
            && matches!(
                inst_of(&lines[br_idx]),
                Some(
                    LirInst::Jr {
                        cond: Some(crate::lir::Cond::Z | crate::lir::Cond::NZ),
                        ..
                    } | LirInst::Jp {
                        cond: Some(crate::lir::Cond::Z | crate::lir::Cond::NZ),
                        ..
                    } | LirInst::Ret(Some(crate::lir::Cond::Z | crate::lir::Cond::NZ))
                )
            )
        {
            out.push(lines[i].clone());
            out.push(LirLine::from(LirInst::Alu8 {
                op: AluOp8::Cp,
                src: *src2,
            }));
            return Some(cp_idx + 1);
        }
        // #864: Non-equality (and equality) `ld a, (addr1); ld d, a; ld a, r; cp d` (6 B, 25 T)
        // -> `ld hl, addr1; ld a, r; cp (hl)` (5 B, 21 T, preserves D, identical flags & A).
        if let Some(LirInst::Ld8 {
            dst: Reg8::A,
            src: src2 @ Op8::Reg(Reg8::B | Reg8::C | Reg8::E),
        }) = inst_of(&lines[ld_a2_idx])
            && is_dead_at(
                lines,
                kinds,
                fn_e,
                label_pos,
                cp_idx + 1,
                RegSet::r16(Reg16::HL),
                FlagSet::NONE,
            )
        {
            out.push(LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: addr1.clone(),
            }));
            out.push(LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: *src2,
            }));
            out.push(LirLine::from(LirInst::Alu8 {
                op: AluOp8::Cp,
                src: Op8::HlInd,
            }));
            return Some(cp_idx + 1);
        }
        if let Some(LirInst::LdMem8 {
            dst: Reg8::A,
            addr: addr2,
        }) = inst_of(&lines[ld_a2_idx])
            && is_dead_at(
                lines,
                kinds,
                fn_e,
                label_pos,
                cp_idx + 1,
                RegSet::r16(Reg16::HL),
                FlagSet::NONE,
            )
        {
            out.push(LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: addr1.clone(),
            }));
            out.push(LirLine::from(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: addr2.clone(),
            }));
            out.push(LirLine::from(LirInst::Alu8 {
                op: AluOp8::Cp,
                src: Op8::HlInd,
            }));
            return Some(cp_idx + 1);
        }
    }

    if !in_asm
        && let Some(LirInst::Ld16Imm {
            dst: Reg16::DE,
            val: SymExpr::Addr(imm),
        }) = inst_of(&lines[i])
        && (*imm & 0x00FF) == 0
        && *imm != 0
        && let Some(add_idx) = next_inst_idx(lines, kinds, i + 1, fn_e)
        && !((i + 1)..add_idx).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            inst_of(&lines[add_idx]),
            Some(LirInst::Add16 {
                dst: Reg16::HL,
                src: Reg16::DE,
            })
        )
    {
        let hi = (*imm >> 8) as u8;
        let de_dead = is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            add_idx + 1,
            RegSet::r16(Reg16::DE),
            FlagSet::ALL,
        ) || (is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            add_idx + 1,
            RegSet::NONE,
            FlagSet::ALL,
        ) && {
            // #864: `ex de, hl` immediately after `add hl, de` (optionally after `ld a, r`)
            // only moves `DE` into `HL`; if `HL` is dead after `ex de, hl`, `DE` was dead.
            let n1 = next_inst_idx(lines, kinds, add_idx + 1, fn_e);
            let ex_idx = n1.and_then(|k1| match inst_of(&lines[k1]) {
                Some(LirInst::ExDeHl) => Some(k1),
                Some(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(r),
                }) if !matches!(r, Reg8::D | Reg8::E) => next_inst_idx(lines, kinds, k1 + 1, fn_e)
                    .filter(|&k2| matches!(inst_of(&lines[k2]), Some(LirInst::ExDeHl))),
                _ => None,
            });
            ex_idx.is_some_and(|ex_i| {
                is_dead_at(
                    lines,
                    kinds,
                    fn_e,
                    label_pos,
                    ex_i + 1,
                    RegSet::r16(Reg16::HL),
                    FlagSet::NONE,
                )
            })
        });
        if de_dead {
            if matches!(hi, 1 | 2 | 0xFE | 0xFF) {
                let (is_inc, reps) = match hi {
                    1 => (true, 1),
                    2 => (true, 2),
                    0xFF => (false, 1),
                    _ => (false, 2),
                };
                for line in &lines[(i + 1)..add_idx] {
                    out.push(line.clone());
                }
                for _ in 0..reps {
                    out.push(LirLine::from(if is_inc {
                        LirInst::Inc8(Op8::Reg(Reg8::H))
                    } else {
                        LirInst::Dec8(Op8::Reg(Reg8::H))
                    }));
                }
                return Some(add_idx + 1);
            }
            if is_dead_at(
                lines,
                kinds,
                fn_e,
                label_pos,
                add_idx + 1,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
            ) {
                for line in &lines[(i + 1)..add_idx] {
                    out.push(line.clone());
                }
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::H),
                }));
                out.push(LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Add,
                    src: Op8::Imm(hi),
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Reg(Reg8::A),
                }));
                return Some(add_idx + 1);
            }
        }
    }

    // #865: Direct memory inc/dec: `ld a, (nn); inc/dec a; ld (nn), a` (7 B, 30 T) ->
    // `ld hl, nn; inc/dec (hl)` (4 B, 21 T) when `HL` and `A` are dead after the store.
    if !in_asm
        && !in_volatile
        && let Some(LirInst::LdMem8 { dst: Reg8::A, addr }) = inst_of(&lines[i])
        && let Some(op_idx) = next_inst_idx(lines, kinds, i + 1, fn_e)
        && !((i + 1)..op_idx).any(|k| is_barrier_comment(&lines[k]))
        && let Some(is_inc) = match inst_of(&lines[op_idx]) {
            Some(LirInst::Inc8(Op8::Reg(Reg8::A))) => Some(true),
            Some(LirInst::Dec8(Op8::Reg(Reg8::A))) => Some(false),
            _ => None,
        }
        && let Some(st_idx) = next_inst_idx(lines, kinds, op_idx + 1, fn_e)
        && !((op_idx + 1)..st_idx).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            inst_of(&lines[st_idx]),
            Some(LirInst::StMem8 {
                addr: addr2,
                src: Reg8::A,
            }) if addr2 == addr
        )
        && is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            st_idx + 1,
            RegSet::r16(Reg16::HL) | RegSet::r8(Reg8::A),
            FlagSet::NONE,
        )
    {
        out.push(LirLine::from(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: addr.clone(),
        }));
        out.push(LirLine::from(if is_inc {
            LirInst::Inc8(Op8::HlInd)
        } else {
            LirInst::Dec8(Op8::HlInd)
        }));
        return Some(st_idx + 1);
    }

    // #865: Hoist `push bc` before paired `(hl)` -> RAM spill -> `push bc; ld hl, m1; ld c, (hl);
    // inc hl; ld b, (hl)` so the two bytes load directly into `C`/`B` with zero RAM spill (-14 B).
    if !in_asm
        && !in_volatile
        && matches!(
            inst_of(&lines[i]),
            Some(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::HlInd,
            })
        )
        && let Some(st1_idx) = next_inst_idx(lines, kinds, i + 1, fn_e)
        && let Some(LirInst::StMem8 {
            addr: m1 @ SymExpr::SymOffset(s1, off1),
            src: Reg8::A,
        }) = inst_of(&lines[st1_idx])
        && s1 == "__aun_ram"
        && let Some(inc_idx) = next_inst_idx(lines, kinds, st1_idx + 1, fn_e)
        && matches!(inst_of(&lines[inc_idx]), Some(LirInst::Inc16(Reg16::HL)))
        && let Some(ld2_idx) = next_inst_idx(lines, kinds, inc_idx + 1, fn_e)
        && matches!(
            inst_of(&lines[ld2_idx]),
            Some(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::HlInd,
            })
        )
        && let Some(st2_idx) = next_inst_idx(lines, kinds, ld2_idx + 1, fn_e)
        && let Some(LirInst::StMem8 {
            addr: m2 @ SymExpr::SymOffset(s2, off2),
            src: Reg8::A,
        }) = inst_of(&lines[st2_idx])
        && s2 == "__aun_ram"
        && *off2 == off1.wrapping_add(1)
        && !((i + 1)..st2_idx).any(|k| is_barrier_comment(&lines[k]))
    {
        // Scan up to 8 straight-line instructions after `st2_idx` that don't touch `BC`, `SP`,
        // or `m1`/`m2`, looking for `push bc; ld hl, m1; ld c, (hl); inc hl; ld b, (hl)`.
        let m1_s = m1.format_zilog();
        let m2_s = m2.format_zilog();
        let mut cur = st2_idx + 1;
        let mut mid_ok = true;
        let mut push_bc_idx: Option<usize> = None;
        let mut steps = 0usize;
        while cur < fn_e && steps < 8 {
            if is_barrier_comment(&lines[cur]) {
                mid_ok = false;
                break;
            }
            match &kinds[cur] {
                RuleKind::EmptyOrComment => {
                    cur += 1;
                    continue;
                }
                RuleKind::Label(_) | RuleKind::Directive => {
                    mid_ok = false;
                    break;
                }
                RuleKind::Inst { inst, .. } => {
                    if matches!(inst, LirInst::Push(Reg16::BC)) {
                        push_bc_idx = Some(cur);
                        break;
                    }
                    let eff = inst.effects();
                    if eff.unknown
                        || eff.flow != crate::lir::ControlFlow::Next
                        || eff.stack != crate::lir::StackEffect::Adjust(0)
                        || (eff.reads | eff.writes).intersects(RegSet::r16(Reg16::BC))
                        || lines[cur].contains(&m1_s)
                        || lines[cur].contains(&m2_s)
                    {
                        mid_ok = false;
                        break;
                    }
                    steps += 1;
                    cur += 1;
                }
            }
        }
        if mid_ok
            && let Some(pbc) = push_bc_idx
            && let Some(ldhl_idx) = next_inst_idx(lines, kinds, pbc + 1, fn_e)
            && matches!(
                inst_of(&lines[ldhl_idx]),
                Some(LirInst::Ld16Imm { dst: Reg16::HL, val }) if val == m1
            )
            && let Some(ldc_idx) = next_inst_idx(lines, kinds, ldhl_idx + 1, fn_e)
            && matches!(
                inst_of(&lines[ldc_idx]),
                Some(LirInst::Ld8 {
                    dst: Reg8::C,
                    src: Op8::HlInd,
                })
            )
            && let Some(inc2_idx) = next_inst_idx(lines, kinds, ldc_idx + 1, fn_e)
            && matches!(inst_of(&lines[inc2_idx]), Some(LirInst::Inc16(Reg16::HL)))
            && let Some(ldb_idx) = next_inst_idx(lines, kinds, inc2_idx + 1, fn_e)
            && matches!(
                inst_of(&lines[ldb_idx]),
                Some(LirInst::Ld8 {
                    dst: Reg8::B,
                    src: Op8::HlInd,
                })
            )
            && !((pbc + 1)..ldb_idx).any(|k| is_barrier_comment(&lines[k]))
            && is_dead_at(
                lines,
                kinds,
                fn_e,
                label_pos,
                ldb_idx + 1,
                RegSet::r16(Reg16::HL) | RegSet::r8(Reg8::A),
                FlagSet::NONE,
            )
            && !((ldb_idx + 1)..fn_e).any(|k| lines[k].contains(&m1_s) || lines[k].contains(&m2_s))
        {
            out.push(LirLine::from(LirInst::Push(Reg16::BC)));
            out.push(LirLine::from(LirInst::Ld8 {
                dst: Reg8::C,
                src: Op8::HlInd,
            }));
            out.push(LirLine::from(LirInst::Inc16(Reg16::HL)));
            out.push(LirLine::from(LirInst::Ld8 {
                dst: Reg8::B,
                src: Op8::HlInd,
            }));
            for line in &lines[(st2_idx + 1)..pbc] {
                out.push(line.clone());
            }
            return Some(ldb_idx + 1);
        }
    }

    None
}

/// Returns `true` if `m_s` is a private `__aun_ram` word slot initialized once before `hdr_abs`
/// to the zero-extended value of `u8` slot `m_w` (e.g. `let ss: u16 = w as u16;` after
/// `#[specialize(is_restore)]`), and never modified inside/after the loop (#859).
#[allow(clippy::too_many_arguments)]
pub(super) fn is_ldir_stride_slot_eq_u8_w(
    kinds: &[RuleKind],
    start: usize,
    end: usize,
    hdr_abs: usize,
    be_abs: usize,
    m_s: &SymExpr,
    m_w: &SymExpr,
    m_src: &SymExpr,
    m_dst: &SymExpr,
) -> bool {
    let is_private_aun_ram = |sym: &SymExpr| matches!(sym, SymExpr::SymOffset(s, _) | SymExpr::Sym(s) if s == "__aun_ram");
    if !is_private_aun_ram(m_s) || m_s == m_src || m_s == m_dst {
        return false;
    }
    let overlaps_word_addr = |addr: &SymExpr| -> bool {
        if addr == m_s {
            return true;
        }
        if let (SymExpr::SymOffset(s1, o1), SymExpr::SymOffset(s2, o2)) = (addr, m_s) {
            s1 == s2 && (*o1 == *o2 || *o1 == o2.wrapping_add(1))
        } else {
            false
        }
    };

    let mut store_pos: Option<usize> = None;
    for (idx, k) in kinds.iter().enumerate().take(end).skip(start) {
        if let RuleKind::Inst {
            inst: LirInst::St16Mem { addr, src },
            ..
        } = k
            && addr == m_s
        {
            if store_pos.is_some()
                || idx >= hdr_abs
                || !matches!(src, Reg16::HL | Reg16::DE | Reg16::BC)
            {
                return false;
            }
            store_pos = Some(idx);
        } else if idx >= hdr_abs
            && idx <= be_abs
            && let RuleKind::Inst {
                inst: LirInst::StMem8 { addr, .. },
                ..
            } = k
            && overlaps_word_addr(addr)
        {
            return false;
        }
    }
    let Some(st_idx) = store_pos else {
        return false;
    };
    let RuleKind::Inst {
        inst: LirInst::St16Mem { src: st_reg, .. },
        ..
    } = &kinds[st_idx]
    else {
        return false;
    };
    let (hi_r, lo_r) = match st_reg {
        Reg16::HL => (Reg8::H, Reg8::L),
        Reg16::DE => (Reg8::D, Reg8::E),
        Reg16::BC => (Reg8::B, Reg8::C),
        _ => return false,
    };

    // Helper: if `lbl` has a single incoming branch edge in `start..hdr_abs` and no fallthrough
    // from the immediately preceding instruction, return that branch instruction index.
    let single_branch_pred = |lbl_idx: usize, lbl: &str| -> Option<usize> {
        let mut p = lbl_idx;
        let mut has_fallthrough = true;
        while p > start {
            p -= 1;
            match &kinds[p] {
                RuleKind::EmptyOrComment => continue,
                RuleKind::Inst { inst, .. } => {
                    has_fallthrough = !matches!(
                        inst,
                        LirInst::Ret(None)
                            | LirInst::Jr { cond: None, .. }
                            | LirInst::Jp { cond: None, .. }
                    );
                    break;
                }
                _ => break,
            }
        }
        if has_fallthrough {
            return None;
        }
        let mut pred: Option<usize> = None;
        for (idx, k) in kinds.iter().enumerate().take(hdr_abs).skip(start) {
            if let RuleKind::Inst {
                inst:
                    LirInst::Jr { target, .. } | LirInst::Jp { target, .. } | LirInst::Djnz(target),
                ..
            } = k
                && target == lbl
            {
                if pred.is_some() {
                    return None;
                }
                pred = Some(idx);
            }
        }
        pred
    };

    // Scan backwards from `st_idx`, stepping across at most one single-predecessor branch label,
    // to verify `hi_r == 0` and `lo_r` came from `(m_w)` (either loaded from or stored to `m_w`).
    let mut hi_zero = false;
    let mut lo_from: Option<Reg8> = None;
    let mut q = st_idx;
    let mut steps = 0usize;
    while q > start && steps < 24 {
        q -= 1;
        steps += 1;
        match &kinds[q] {
            RuleKind::EmptyOrComment => continue,
            RuleKind::Directive => break,
            RuleKind::Label(lbl) => {
                if let Some(pred) = single_branch_pred(q, lbl) {
                    q = pred;
                    continue;
                }
                break;
            }
            RuleKind::Inst { inst, .. } => {
                if !hi_zero
                    && matches!(
                        inst,
                        LirInst::Ld8 {
                            dst,
                            src: Op8::Imm(0),
                        } if *dst == hi_r
                    )
                {
                    hi_zero = true;
                    continue;
                }
                if lo_from.is_none()
                    && let LirInst::Ld8 {
                        dst,
                        src: Op8::Reg(r),
                    } = inst
                    && *dst == lo_r
                {
                    lo_from = Some(*r);
                    continue;
                }
                if let Some(lr) = lo_from {
                    if matches!(inst, LirInst::LdMem8 { dst, addr } if *dst == lr && addr == m_w)
                        || matches!(inst, LirInst::StMem8 { addr, src } if *src == lr && addr == m_w)
                    {
                        return hi_zero;
                    }
                    // `or a` / `and a` tests flags without changing `A`.
                    if lr == Reg8::A
                        && matches!(
                            inst,
                            LirInst::Alu8 {
                                op: AluOp8::Or | AluOp8::And,
                                src: Op8::Reg(Reg8::A),
                            }
                        )
                    {
                        continue;
                    }
                    if let LirInst::Ld8 {
                        dst,
                        src: Op8::Reg(r2),
                    } = inst
                        && *dst == lr
                    {
                        lo_from = Some(*r2);
                        continue;
                    }
                }
                if (!hi_zero && inst.effects().writes.contains(RegSet::r8(hi_r)))
                    || lo_from.is_some_and(|r| inst.effects().writes.contains(RegSet::r8(r)))
                {
                    break;
                }
            }
        }
    }
    false
}

/// Emits the preheader calculation of `k - (m_w)` into `adj_slot`, plus initial `HL = (m_src)`
/// and `DE = (m_dst)` loads for `keep_2d_ldir_ptrs_in_hl_de` (#859).
pub(super) fn emit_ldir_hoisted_const_adj_preheader(
    pre: &mut Vec<LirLine>,
    k: u16,
    adj_slot: &SymExpr,
    m_w: &SymExpr,
    m_src: &SymExpr,
    m_dst: &SymExpr,
    save_m_src: bool,
) {
    let k_lo = (k & 0xFF) as u8;
    let k_hi = (k >> 8) as u8;
    if save_m_src {
        pre.push(LirLine::from(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: m_src.clone(),
        }));
        pre.push(LirLine::from(LirInst::Push(Reg16::HL)));
    }
    pre.push(LirLine::from(LirInst::LdMem8 {
        dst: Reg8::A,
        addr: m_w.clone(),
    }));
    pre.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::L,
        src: Op8::Reg(Reg8::A),
    }));
    pre.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::A,
        src: Op8::Imm(k_lo),
    }));
    pre.push(LirLine::from(LirInst::Alu8 {
        op: AluOp8::Sub,
        src: Op8::Reg(Reg8::L),
    }));
    pre.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::L,
        src: Op8::Reg(Reg8::A),
    }));
    if k_hi == 0 {
        pre.push(LirLine::from(LirInst::Alu8 {
            op: AluOp8::Sbc,
            src: Op8::Reg(Reg8::A),
        }));
    } else {
        pre.push(LirLine::from(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Imm(k_hi),
        }));
        pre.push(LirLine::from(LirInst::Alu8 {
            op: AluOp8::Sbc,
            src: Op8::Imm(0),
        }));
    }
    pre.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::H,
        src: Op8::Reg(Reg8::A),
    }));
    pre.push(LirLine::from(LirInst::St16Mem {
        addr: adj_slot.clone(),
        src: Reg16::HL,
    }));
    if save_m_src {
        pre.push(LirLine::from(LirInst::Pop(Reg16::HL)));
    } else {
        pre.push(LirLine::from(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: m_src.clone(),
        }));
    }
    pre.push(LirLine::from(LirInst::Ld16Mem {
        dst: Reg16::DE,
        addr: m_dst.clone(),
    }));
}
