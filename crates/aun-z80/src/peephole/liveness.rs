//! Canonical typed-LIR liveness and function-span analysis shared across Z80 peephole passes.

use std::collections::{HashMap, HashSet};

use super::{RuleKind, is_intra_fn_label};
use crate::lir::{ControlFlow, FlagSet, LirInst, LirItem, LirLine, LirRegion, Reg8, Reg16, RegSet};

/// Optional interprocedural callee summaries supplied by passes that scan whole-module
/// call targets (`hal_cleanups_ext`, `hal_cleanups_742`).
#[derive(Clone, Copy, Default)]
pub(super) struct CalleeLiveness<'a> {
    pub fn_clobbers: Option<&'a HashMap<&'a str, RegSet>>,
    pub fn_kills_a: Option<&'a HashSet<&'a str>>,
    pub fn_no_hl_input: Option<&'a HashSet<&'a str>>,
    pub fn_entry_dead_mask: Option<&'a HashMap<String, u8>>,
}

/// Private abstraction allowing liveness scans to read either `&[LirLine]` or `&[Option<LirLine>]`
/// without cloning deleted/mutable buffers.
trait LirLineView {
    fn line_at(&self, idx: usize) -> Option<&LirLine>;
}

impl LirLineView for [LirLine] {
    #[inline]
    fn line_at(&self, idx: usize) -> Option<&LirLine> {
        Some(&self[idx])
    }
}

impl LirLineView for [Option<LirLine>] {
    #[inline]
    fn line_at(&self, idx: usize) -> Option<&LirLine> {
        self[idx].as_ref()
    }
}

/// Private label lookup abstraction shared by slice-based and cached `OptBufLiveness` queries.
trait LabelLookup {
    fn get_label(&self, name: &str) -> Option<usize>;
}

impl LabelLookup for HashMap<&str, usize> {
    #[inline]
    fn get_label(&self, name: &str) -> Option<usize> {
        self.get(name).copied()
    }
}

/// Scans a straight-line caller-save span `push <pair> ... pop <pair>` starting at `push_idx`,
/// returning `Some(pop_idx)` when the tracked subset `tracked` of `<pair>` is never read inside
/// the span before being overwritten and the span restores `<pair>` with matching `pop <pair>`.
fn match_caller_save_push_pop<L: LirLineView + ?Sized>(
    lines: &L,
    kinds: &[RuleKind],
    end: usize,
    push_idx: usize,
    pair: Reg16,
    mut inner_live: RegSet,
) -> Option<usize> {
    let mut sp_depth: i32 = 1;
    let mut k = push_idx + 1;
    let mut steps = 0usize;
    while k < end && steps < 32 {
        match &kinds[k] {
            RuleKind::EmptyOrComment => {
                if lines
                    .line_at(k)
                    .is_some_and(|l| l.annotations.region == Some(LirRegion::AsmBegin))
                {
                    return None;
                }
                k += 1;
                continue;
            }
            RuleKind::Label(_) | RuleKind::Directive => return None,
            RuleKind::Inst { .. } => {
                steps += 1;
                let line = lines.line_at(k)?;
                let LirItem::Inst(ref inst) = line.item else {
                    return None;
                };
                match inst {
                    LirInst::Pop(p) if sp_depth == 1 => {
                        return (*p == pair).then_some(k);
                    }
                    LirInst::Pop(_) => {
                        sp_depth -= 1;
                        inner_live = inner_live.without(inst.effects().writes);
                    }
                    LirInst::Push(_) => {
                        if inst.effects().reads.intersects(inner_live) {
                            return None;
                        }
                        sp_depth += 1;
                    }
                    LirInst::Call { target, cond: None } => {
                        if line.annotations.stack_args || is_stack_arg_runtime_helper(target) {
                            return None;
                        }
                        if let Some(uses) = &line.annotations.uses {
                            let use_set = uses
                                .iter()
                                .fold(RegSet::NONE, |acc, &r| acc | RegSet::r8(r));
                            if use_set.intersects(inner_live) {
                                return None;
                            }
                        } else if let Some((reads, _)) = known_runtime_call_abi(target) {
                            if reads.intersects(inner_live) {
                                return None;
                            }
                        } else {
                            return None;
                        }
                    }
                    _ => {
                        let eff = inst.effects();
                        if eff.is_reg_opaque()
                            || eff.flow != ControlFlow::Next
                            || eff.reads.intersects(inner_live)
                        {
                            return None;
                        }
                        inner_live = inner_live.without(eff.writes);
                    }
                }
            }
        }
        k += 1;
    }
    None
}

/// Converts a `size_peep` 7-bit entry-dead mask (`a=1,b=2,c=4,d=8,e=16,h=32,l=64`) to `RegSet`.
fn dead_mask_to_regset(mask: u8) -> RegSet {
    let mut set = RegSet::NONE;
    for (bit, r) in [
        (1 << 0, Reg8::A),
        (1 << 1, Reg8::B),
        (1 << 2, Reg8::C),
        (1 << 3, Reg8::D),
        (1 << 4, Reg8::E),
        (1 << 5, Reg8::H),
        (1 << 6, Reg8::L),
    ] {
        if (mask & bit) != 0 {
            set |= RegSet::r8(r);
        }
    }
    set
}

/// Returns `true` for Aun Z80 runtime helpers whose calling convention reads
/// caller-pushed stack arguments (so `push`/`pop` around the call is NOT a dead save).
pub(super) fn is_stack_arg_runtime_helper(target: &str) -> bool {
    (target.starts_with("__aun_bcd_from_")
        && (target.ends_with("_u32") || target.ends_with("_i32")))
        || matches!(
            target,
            "__aun_mul32"
                | "__aun_umulsat32"
                | "__aun_smulsat32"
                | "__aun_udiv32"
                | "__aun_urem32"
                | "__aun_udivrem32"
                | "__aun_udivmod32"
                | "__aun_sdiv32"
                | "__aun_srem32"
                | "__aun_sdivrem32"
                | "__aun_sdivmod32"
                | "__aun_udivrem32_8"
        )
}

/// Returns `(reads, clobbers)` for Aun compiler-emitted arithmetic runtime helpers whose exact
/// register contracts are fixed in `codegen/runtime/{mul,div}.rs` (#567).
pub(super) fn known_runtime_call_abi(target: &str) -> Option<(RegSet, RegSet)> {
    let a = RegSet::r8(Reg8::A);
    let b = RegSet::r8(Reg8::B);
    let d = RegSet::r8(Reg8::D);
    let e = RegSet::r8(Reg8::E);
    let l = RegSet::r8(Reg8::L);
    let bc = RegSet::r16(Reg16::BC);
    let de = RegSet::r16(Reg16::DE);
    let hl = RegSet::r16(Reg16::HL);
    match target {
        "__aun_mul16" => Some((de | hl, a | bc | hl)),
        "__aun_mul16x8" => Some((de | a, a | b | hl)),
        "__aun_udiv16" | "__aun_urem16" | "__aun_sdiv16" | "__aun_srem16" => {
            Some((de | hl, a | bc | de | hl))
        }
        "__aun_sdiv8" | "__aun_srem8" => Some((a | e, a | bc | de)),
        "__aun_udiv8" | "__aun_urem8" | "__aun_mul8" => Some((a | e, a | b | d | e)),
        "__aun_ctz8" | "__aun_ctz8_nz" | "__aun_clz8" | "__aun_clz8_nz" => Some((a, a | l)),
        "__aun_ctz16" | "__aun_ctz16_nz" | "__aun_clz16" | "__aun_clz16_nz" => Some((hl, a | hl)),
        _ => None,
    }
}

/// How `ret` instructions are modeled during liveness analysis.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RetPolicy {
    /// Respect `@live=` on `ret`; unannotated `ret` conservatively assumes all regs live.
    Strict,
    /// Respect `@live=` on `ret`; unannotated `ret` assumes only ABI return regs (`A|DE|HL`) live.
    SummaryAbiRet,
    /// Ignore `BC` in `@live=` on `ret`; unannotated `ret` assumes only ABI return regs live.
    IgnoreRetBc,
    /// Callee-entry overwrite check: any `ret` with remaining regs returns `false`.
    CalleeEntry,
}

/// Returns `true` when every register in `reg_mask` and every flag in `flag_mask` is guaranteed
/// dead (overwritten before read, or reaches a `ret` / external exit not reading it) along all
/// paths starting at `from_idx` inside `..end`.
pub(super) fn is_dead_at(
    lines: &[LirLine],
    kinds: &[RuleKind],
    end: usize,
    label_pos: &HashMap<&str, usize>,
    from_idx: usize,
    reg_mask: RegSet,
    flag_mask: FlagSet,
) -> bool {
    is_dead_at_impl(
        lines,
        kinds,
        end,
        label_pos,
        from_idx,
        reg_mask,
        flag_mask,
        RetPolicy::Strict,
        false,
        None,
    )
}

/// Like [`is_dead_at`], additionally tracking `ex de, hl` as a pure `DE <-> HL` register
/// permutation rather than a conservative read of both pairs.
pub(super) fn is_dead_at_tracking_ex_de_hl(
    lines: &[LirLine],
    kinds: &[RuleKind],
    end: usize,
    label_pos: &HashMap<&str, usize>,
    from_idx: usize,
    reg_mask: RegSet,
    flag_mask: FlagSet,
) -> bool {
    is_dead_at_impl(
        lines,
        kinds,
        end,
        label_pos,
        from_idx,
        reg_mask,
        flag_mask,
        RetPolicy::Strict,
        true,
        None,
    )
}

/// Like [`is_dead_at`], but treats compiler-annotated `ret` instructions as not reading `BC`.
/// Safe when *removing* `BC` writes (e.g. `coalesce_cfg_join_bc_to_hl`), because Aun's Z80 ABI
/// never returns a value in `BC` (`@live=b` only protects callers from newly introduced clobbers).
pub(super) fn is_dead_at_for_bc_removal(
    lines: &[LirLine],
    kinds: &[RuleKind],
    end: usize,
    label_pos: &HashMap<&str, usize>,
    from_idx: usize,
    reg_mask: RegSet,
    flag_mask: FlagSet,
) -> bool {
    is_dead_at_impl(
        lines,
        kinds,
        end,
        label_pos,
        from_idx,
        reg_mask,
        flag_mask,
        RetPolicy::IgnoreRetBc,
        false,
        None,
    )
}

/// Returns `true` if `reg_mask` is definitely overwritten before any read or `ret` starting at
/// `from_idx` (used to build interprocedural callee-entry clobber summaries).
pub(super) fn is_overwritten_on_entry(
    lines: &[LirLine],
    kinds: &[RuleKind],
    end: usize,
    label_pos: &HashMap<&str, usize>,
    from_idx: usize,
    reg_mask: RegSet,
) -> bool {
    is_dead_at_impl(
        lines,
        kinds,
        end,
        label_pos,
        from_idx,
        reg_mask,
        FlagSet::NONE,
        RetPolicy::CalleeEntry,
        false,
        None,
    )
}

/// Like [`is_dead_at`], additionally consulting optional interprocedural callee summaries
/// (`fn_clobbers`, `fn_kills_a`, `fn_no_hl_input`) at direct `call` sites.
#[allow(clippy::too_many_arguments)]
pub(super) fn is_dead_at_with_summary(
    lines: &[LirLine],
    kinds: &[RuleKind],
    end: usize,
    label_pos: &HashMap<&str, usize>,
    from_idx: usize,
    reg_mask: RegSet,
    flag_mask: FlagSet,
    ignore_ret_bc: bool,
    summary: CalleeLiveness<'_>,
) -> bool {
    let policy = if ignore_ret_bc {
        RetPolicy::IgnoreRetBc
    } else {
        RetPolicy::SummaryAbiRet
    };
    is_dead_at_impl(
        lines,
        kinds,
        end,
        label_pos,
        from_idx,
        reg_mask,
        flag_mask,
        policy,
        false,
        Some(summary),
    )
}

/// Convenience wrapper verifying that `pair` is dead at every index in `starts`.
pub(super) fn is_regpair_dead_from(
    lines: &[LirLine],
    kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    end: usize,
    starts: &[usize],
    pair: Reg16,
) -> bool {
    let mask = RegSet::r16(pair);
    starts
        .iter()
        .all(|&s| is_dead_at(lines, kinds, end, label_pos, s, mask, FlagSet::NONE))
}

fn is_block_xfer_raw(inst: &LirInst) -> bool {
    matches!(
        inst,
        LirInst::Ldi | LirInst::Ldd | LirInst::Ldir | LirInst::Lddr
    )
}

fn swap_de_hl_bits(regs: RegSet) -> RegSet {
    let mut out = regs.without(RegSet::r16(Reg16::DE) | RegSet::r16(Reg16::HL));
    if regs.intersects(RegSet::r8(Reg8::D)) {
        out |= RegSet::r8(Reg8::H);
    }
    if regs.intersects(RegSet::r8(Reg8::E)) {
        out |= RegSet::r8(Reg8::L);
    }
    if regs.intersects(RegSet::r8(Reg8::H)) {
        out |= RegSet::r8(Reg8::D);
    }
    if regs.intersects(RegSet::r8(Reg8::L)) {
        out |= RegSet::r8(Reg8::E);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn is_dead_at_impl<L: LirLineView + ?Sized, M: LabelLookup + ?Sized>(
    lines: &L,
    kinds: &[RuleKind],
    end: usize,
    label_pos: &M,
    from_idx: usize,
    reg_mask: RegSet,
    flag_mask: FlagSet,
    ret_policy: RetPolicy,
    track_ex_de_hl: bool,
    summary: Option<CalleeLiveness<'_>>,
) -> bool {
    let all_gpr = RegSet::r8(Reg8::A)
        | RegSet::r16(Reg16::BC)
        | RegSet::r16(Reg16::DE)
        | RegSet::r16(Reg16::HL);
    let mut visited: HashSet<(usize, u16, u8)> = HashSet::new();
    let mut work: Vec<(usize, RegSet, FlagSet)> = vec![(from_idx, reg_mask, flag_mask)];
    while let Some((mut cur, mut rem_regs, mut rem_flags)) = work.pop() {
        while cur < end {
            if rem_regs == RegSet::NONE && rem_flags == FlagSet::NONE {
                break;
            }
            if matches!(&kinds[cur], RuleKind::EmptyOrComment)
                && lines
                    .line_at(cur)
                    .is_none_or(|l| l.annotations.region != Some(LirRegion::AsmBegin))
            {
                cur += 1;
                continue;
            }
            if !visited.insert((cur, rem_regs.bits(), rem_flags.bits())) {
                break;
            }
            if visited.len() > 2048 {
                return false;
            }
            match &kinds[cur] {
                RuleKind::EmptyOrComment => {
                    // #811: `VolatileBegin`/`VolatileEnd` only guard volatile memory ops from
                    // deletion/reordering; register and flag reads/writes inside the region are
                    // still modeled accurately by `LirInst::effects()`.
                    if let Some(cur_line) = lines.line_at(cur)
                        && cur_line.annotations.region == Some(LirRegion::AsmBegin)
                    {
                        // #623 / #884: Allow liveness to see through an annotated `AsmBegin` when
                        // only GPR8/HL/DE/BC/A regs (no IX/IY) are tracked. When flags are also
                        // tracked, require `A` (i.e. `af`) in clobbers and verify no instruction
                        // inside the asm body reads flags before the first flag-writing op.
                        if rem_regs.intersects(RegSet::r16(Reg16::IX) | RegSet::r16(Reg16::IY)) {
                            return false;
                        }
                        let Some(uses) = &cur_line.annotations.uses else {
                            return false;
                        };
                        let use_set = uses
                            .iter()
                            .fold(RegSet::NONE, |acc, &r| acc | RegSet::r8(r));
                        if use_set.intersects(rem_regs) {
                            return false;
                        }
                        if rem_flags != FlagSet::NONE {
                            let clobbers_af = cur_line
                                .annotations
                                .clobbers
                                .as_ref()
                                .is_some_and(|c| c.contains(&Reg8::A));
                            if !clobbers_af {
                                return false;
                            }
                            let mut scan_f = cur + 1;
                            let mut flags_safe = false;
                            while scan_f < end {
                                if let Some(sf_line) = lines.line_at(scan_f) {
                                    if sf_line.annotations.region == Some(LirRegion::AsmEnd) {
                                        flags_safe = true;
                                        break;
                                    }
                                    if let LirItem::Inst(ref inst) = sf_line.item {
                                        if is_block_xfer_raw(inst) {
                                            rem_flags = rem_flags
                                                .without(FlagSet::H | FlagSet::PV | FlagSet::N);
                                            if rem_flags == FlagSet::NONE {
                                                flags_safe = true;
                                                break;
                                            }
                                            scan_f += 1;
                                            continue;
                                        }
                                        let eff = inst.effects();
                                        if !matches!(eff.flow, ControlFlow::Next)
                                            || eff.flags_read.intersects(rem_flags)
                                        {
                                            break;
                                        }
                                        rem_flags = rem_flags.without(eff.flags_written);
                                        if rem_flags == FlagSet::NONE {
                                            flags_safe = true;
                                            break;
                                        }
                                    } else if !matches!(kinds[scan_f], RuleKind::EmptyOrComment) {
                                        break;
                                    }
                                } else if !matches!(kinds[scan_f], RuleKind::EmptyOrComment) {
                                    break;
                                }
                                scan_f += 1;
                            }
                            if !flags_safe {
                                return false;
                            }
                            rem_flags = FlagSet::NONE;
                        }
                        if let Some(clobs) = &cur_line.annotations.clobbers {
                            let clob_set = clobs
                                .iter()
                                .fold(RegSet::NONE, |acc, &r| acc | RegSet::r8(r));
                            rem_regs = rem_regs.without(clob_set);
                            if rem_regs == RegSet::NONE && rem_flags == FlagSet::NONE {
                                break;
                            }
                        }
                        // For any remaining tracked regs not explicitly clobbered, skip to
                        // matching `AsmEnd` only if the asm body has no non-call branches/rets.
                        let mut scan = cur + 1;
                        let mut asm_end = None;
                        while scan < end {
                            if lines
                                .line_at(scan)
                                .is_some_and(|l| l.annotations.region == Some(LirRegion::AsmEnd))
                            {
                                asm_end = Some(scan);
                                break;
                            }
                            match &kinds[scan] {
                                RuleKind::EmptyOrComment => {}
                                RuleKind::Label(_) | RuleKind::Directive => {
                                    asm_end = None;
                                    break;
                                }
                                RuleKind::Inst { .. } => {
                                    let ok = if let Some(LirItem::Inst(inst)) =
                                        lines.line_at(scan).map(|l| &l.item)
                                    {
                                        is_block_xfer_raw(inst)
                                            || matches!(
                                                inst.effects().flow,
                                                ControlFlow::Next | ControlFlow::Call { .. }
                                            )
                                    } else {
                                        false
                                    };
                                    if !ok {
                                        asm_end = None;
                                        break;
                                    }
                                }
                            }
                            scan += 1;
                        }
                        let Some(ae) = asm_end else {
                            return false;
                        };
                        cur = ae + 1;
                        continue;
                    }
                    cur += 1;
                    continue;
                }
                RuleKind::Label(_) => {
                    cur += 1;
                    continue;
                }
                RuleKind::Directive => return false,
                RuleKind::Inst { mnemonic, ops, .. } => {
                    let Some(cur_line) = lines.line_at(cur) else {
                        return false;
                    };
                    if let LirItem::Inst(ref inst) = cur_line.item {
                        // When enabled, `ex de, hl` is modeled as a pure register permutation
                        // swapping tracked DE/HL bits instead of treating both pairs as read.
                        if track_ex_de_hl && matches!(inst, LirInst::ExDeHl) {
                            rem_regs = swap_de_hl_bits(rem_regs);
                            cur += 1;
                            continue;
                        }
                        if let LirInst::Push(pair @ (Reg16::BC | Reg16::DE | Reg16::HL)) = inst
                            && rem_flags == FlagSet::NONE
                            && rem_regs != RegSet::NONE
                            && rem_regs.without(RegSet::r16(*pair)) == RegSet::NONE
                            && let Some(pop_idx) =
                                match_caller_save_push_pop(lines, kinds, end, cur, *pair, rem_regs)
                        {
                            cur = pop_idx + 1;
                            continue;
                        }
                        let eff = inst.effects();
                        if matches!(
                            eff.flow,
                            ControlFlow::Unknown | ControlFlow::Indirect { .. }
                        ) {
                            return false;
                        }
                        // `xor a` / `sub a` unconditionally zero `A` without depending on its input value.
                        // `and a` / `or a` immediately before `sbc/adc hl, rr` is Z80's ClearCarry idiom:
                        // `A` is unchanged (`A & A == A`, `A | A == A`) and `SbcHl`/`AdcHl` reads only `C`
                        // (unconditionally 0) and overwrites all flags without reading `A`.
                        let clear_carry_hl = matches!(mnemonic.as_str(), "and" | "or")
                            && ops.len() == 1
                            && ops[0].eq_ignore_ascii_case("a")
                            && {
                                let mut nxt = cur + 1;
                                while nxt < end
                                    && matches!(&kinds[nxt], RuleKind::EmptyOrComment)
                                    && lines.line_at(nxt).is_none_or(|l| {
                                        l.annotations.region != Some(LirRegion::AsmBegin)
                                    })
                                {
                                    nxt += 1;
                                }
                                nxt < end
                                    && matches!(
                                        lines.line_at(nxt).map(|l| &l.item),
                                        Some(LirItem::Inst(
                                            LirInst::SbcHl { .. } | LirInst::AdcHl { .. }
                                        ))
                                    )
                            };
                        let eff_reads = if clear_carry_hl
                            || (matches!(mnemonic.as_str(), "xor" | "sub")
                                && ops.len() == 1
                                && ops[0].eq_ignore_ascii_case("a"))
                        {
                            eff.reads.without(RegSet::r8(Reg8::A))
                        } else {
                            eff.reads
                        };
                        let eff_writes = if clear_carry_hl {
                            eff.writes.without(RegSet::r8(Reg8::A))
                        } else {
                            eff.writes
                        };
                        if eff_reads.intersects(rem_regs) || eff.flags_read.intersects(rem_flags) {
                            return false;
                        }
                        rem_regs = rem_regs.without(eff_writes);
                        rem_flags = rem_flags.without(eff.flags_written);
                        if rem_regs == RegSet::NONE && rem_flags == FlagSet::NONE {
                            break;
                        }
                    } else {
                        return false;
                    }
                    match mnemonic.as_str() {
                        "ret" => {
                            // Flags are never returned by Aun Z80 ABI; respect `live` annotations on `ret`.
                            let live_set = cur_line.annotations.live.as_ref().map(|regs| {
                                regs.iter()
                                    .fold(RegSet::NONE, |acc, &r| acc | RegSet::r8(r))
                            });
                            let reg_live = match ret_policy {
                                RetPolicy::CalleeEntry => rem_regs != RegSet::NONE,
                                RetPolicy::Strict => match live_set {
                                    Some(ls) => ls.intersects(rem_regs),
                                    None => rem_regs != RegSet::NONE,
                                },
                                RetPolicy::SummaryAbiRet => match live_set {
                                    Some(ls) => ls.intersects(rem_regs),
                                    None => {
                                        let abi_ret = RegSet::r8(Reg8::A)
                                            | RegSet::r16(Reg16::DE)
                                            | RegSet::r16(Reg16::HL);
                                        abi_ret.intersects(rem_regs)
                                    }
                                },
                                RetPolicy::IgnoreRetBc => match live_set {
                                    Some(ls) => {
                                        ls.without(RegSet::r16(Reg16::BC)).intersects(rem_regs)
                                    }
                                    None => {
                                        let abi_ret = RegSet::r8(Reg8::A)
                                            | RegSet::r16(Reg16::DE)
                                            | RegSet::r16(Reg16::HL);
                                        abi_ret.intersects(rem_regs)
                                    }
                                },
                            };
                            if reg_live {
                                return false;
                            }
                            if ops.is_empty() {
                                break;
                            }
                            cur += 1;
                            continue;
                        }
                        "reti" | "retn" | "halt" => {
                            if rem_regs != RegSet::NONE {
                                return false;
                            }
                            break;
                        }
                        "jp" | "jr" if ops.len() == 1 => {
                            if let Some(tp) = label_pos.get_label(ops[0].as_str()) {
                                work.push((tp, rem_regs, rem_flags));
                                break;
                            }
                            if ops[0].starts_with("__aun_bank_exit_") && rem_regs == RegSet::NONE {
                                // `__aun_bank_exit_*` never reads flags.
                                break;
                            }
                            if (rem_flags == FlagSet::NONE
                                || ops[0].starts_with("__aun_bank_exit_"))
                                && (cur_line.annotations.uses.is_some()
                                    || cur_line.annotations.live.is_some())
                            {
                                let mut use_set = RegSet::NONE;
                                if let Some(uses) = &cur_line.annotations.uses {
                                    for &r in uses {
                                        use_set |= RegSet::r8(r);
                                    }
                                }
                                if let Some(live) = &cur_line.annotations.live {
                                    for &r in live {
                                        use_set |= RegSet::r8(r);
                                    }
                                }
                                if !use_set.intersects(rem_regs) {
                                    break;
                                }
                            }
                            return false;
                        }
                        "jp" | "jr" | "djnz" => {
                            if let Some(t) = ops.last()
                                && let Some(tp) = label_pos.get_label(t.as_str())
                            {
                                work.push((tp, rem_regs, rem_flags));
                                cur += 1;
                                continue;
                            }
                            return false;
                        }
                        "call" if ops.len() == 1 => {
                            let target = ops[0].as_str();
                            if target.starts_with("__aun_bank_exit_") {
                                // `__aun_bank_exit_*` only clobbers A/flags and never reads regs/flags.
                                rem_regs = rem_regs.without(RegSet::r8(Reg8::A));
                                rem_flags = FlagSet::NONE;
                                cur += 1;
                                continue;
                            }
                            if let Some((reads, clobbers)) = known_runtime_call_abi(target) {
                                rem_flags = FlagSet::NONE;
                                if reads.intersects(rem_regs) {
                                    return false;
                                }
                                rem_regs = rem_regs.without(clobbers);
                                if rem_regs == RegSet::NONE {
                                    break;
                                }
                                cur += 1;
                                continue;
                            }
                            if let Some(sum) = summary {
                                let a_mask = RegSet::r8(Reg8::A);
                                let hl_mask = RegSet::r16(Reg16::HL);
                                if rem_regs.intersects(a_mask)
                                    && sum.fn_kills_a.is_some_and(|s| s.contains(target))
                                {
                                    rem_regs = rem_regs.without(a_mask);
                                    rem_flags = FlagSet::NONE;
                                }
                                if rem_regs.intersects(hl_mask)
                                    && sum.fn_no_hl_input.is_some_and(|s| s.contains(target))
                                {
                                    let clob = sum
                                        .fn_clobbers
                                        .and_then(|m| m.get(target).copied())
                                        .unwrap_or(all_gpr);
                                    if clob.contains(hl_mask) {
                                        rem_regs = rem_regs.without(hl_mask);
                                    } else if !clob.intersects(hl_mask)
                                        && rem_regs.without(hl_mask) == RegSet::NONE
                                        && rem_flags == FlagSet::NONE
                                    {
                                        cur += 1;
                                        continue;
                                    }
                                }
                                if let Some(dead_map) = sum.fn_entry_dead_mask
                                    && let Some(&mask) = dead_map.get(target)
                                {
                                    rem_regs = rem_regs.without(dead_mask_to_regset(mask));
                                }
                                if rem_regs == RegSet::NONE && rem_flags == FlagSet::NONE {
                                    break;
                                }
                            } else {
                                // Fall back to scoped whole-module callee summaries active
                                // during intra/inter parallel peephole passes (#946/#950).
                                let a_mask = RegSet::r8(Reg8::A);
                                if rem_regs.intersects(a_mask)
                                    && super::context::callee_kills_a(target)
                                {
                                    rem_regs = rem_regs.without(a_mask);
                                    rem_flags = FlagSet::NONE;
                                }
                                if let Some(mask) = super::context::callee_entry_dead_mask(target) {
                                    rem_regs = rem_regs.without(dead_mask_to_regset(mask));
                                }
                                if rem_regs == RegSet::NONE && rem_flags == FlagSet::NONE {
                                    break;
                                }
                            }
                            // Aun ABI calls (annotated with `@uses=...`) never take CPU flags as
                            // inputs and may clobber flags, so flags are dead at the call site.
                            if let Some(uses) = cur_line
                                .annotations
                                .uses
                                .as_ref()
                                .or(cur_line.annotations.live.as_ref())
                            {
                                rem_flags = FlagSet::NONE;
                                let uses_set = uses
                                    .iter()
                                    .fold(RegSet::NONE, |acc, &r| acc | RegSet::r8(r));
                                if !uses_set.intersects(rem_regs) {
                                    // If we have a callee clobber summary, any clobbered register
                                    // not in `uses_set` is dead entering the call. Otherwise (e.g.
                                    // cross-overlay/resident Aun call), Aun ABI never preserves
                                    // `A` or `HL` across calls unless `fn_preserves_regs` proved
                                    // a local leaf preserves `HL` (#946).
                                    let clob_opt = summary
                                        .and_then(|s| {
                                            s.fn_clobbers.and_then(|m| m.get(target).copied())
                                        })
                                        .or_else(|| super::context::callee_clobbers(target));
                                    if let Some(clob) = clob_opt {
                                        rem_regs = rem_regs.without(clob);
                                    } else if super::context::has_full_module_summaries() {
                                        // Cross-overlay / Resident Aun call (`@uses=...`, not a
                                        // local leaf in `fn_preserves_regs`): Aun ABI never
                                        // preserves `A` or `HL` across cross-unit calls.
                                        rem_regs = rem_regs
                                            .without(RegSet::r8(Reg8::A) | RegSet::r16(Reg16::HL));
                                    }
                                    if rem_regs == RegSet::NONE {
                                        break;
                                    }
                                    cur += 1;
                                    continue;
                                }
                            }
                            return false;
                        }
                        "call" | "rst" => return false,
                        _ => {
                            cur += 1;
                            continue;
                        }
                    }
                }
            }
        }
        if cur >= end && (rem_regs != RegSet::NONE || rem_flags != FlagSet::NONE) {
            return false;
        }
    }
    true
}

/// Partitions `lines` into per-function `(start, end)` spans, ignoring labels inside
/// `AsmBegin..AsmEnd` blocks and splitting at function labels and assembler directives.
pub(super) fn collect_fn_spans(lines: &[LirLine], kinds: &[RuleKind]) -> Vec<(usize, usize)> {
    let mut fn_spans: Vec<(usize, usize)> = Vec::new();
    let mut cur_start = 0usize;
    let mut cur_fn: Option<&str> = None;
    let mut in_asm = false;
    for (idx, kind) in kinds.iter().enumerate() {
        let region = lines[idx].annotations.region;
        if region == Some(LirRegion::AsmBegin) {
            in_asm = true;
            continue;
        }
        if region == Some(LirRegion::AsmEnd) {
            in_asm = false;
            continue;
        }
        if in_asm {
            continue;
        }
        let is_new = match kind {
            RuleKind::Label(lbl) => cur_fn.is_none() || !is_intra_fn_label(lbl, cur_fn),
            RuleKind::Directive => true,
            _ => false,
        };
        if is_new {
            if idx > cur_start {
                fn_spans.push((cur_start, idx));
            }
            cur_start = idx;
            cur_fn = match kind {
                RuleKind::Label(lbl) => Some(lbl.as_str()),
                _ => None,
            };
        }
    }
    if cur_start < lines.len() {
        fn_spans.push((cur_start, lines.len()));
    }
    fn_spans
}

/// Builds a `label -> line_index` map for `kinds[start..end]`.
pub(super) fn build_label_pos(
    kinds: &[RuleKind],
    start: usize,
    end: usize,
) -> HashMap<&str, usize> {
    let mut label_pos = HashMap::new();
    for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
        if let RuleKind::Label(lbl) = kind {
            label_pos.insert(lbl.as_str(), idx);
        }
    }
    label_pos
}

/// Straight-line (intra-basic-block) flag deadness check using typed `LirInst::effects()`.
/// Returns `true` if all CPU flags are overwritten before any read within the current basic block.
pub(super) fn flags_dead_in_block(kinds: &[RuleKind], start: usize) -> bool {
    let mut k = start;
    while k < kinds.len() {
        match &kinds[k] {
            RuleKind::EmptyOrComment => k += 1,
            RuleKind::Label(_) | RuleKind::Directive => return false,
            RuleKind::Inst { inst, .. } => {
                let eff = inst.effects();
                if eff.is_reg_opaque() {
                    return false;
                }
                if eff.flags_read != FlagSet::NONE {
                    return false;
                }
                if eff.flags_written == FlagSet::ALL && !matches!(inst, LirInst::Pop(Reg16::AF)) {
                    return true;
                }
                if eff.flow != ControlFlow::Next {
                    return false;
                }
                if eff.flags_written == FlagSet::NONE {
                    k += 1;
                    continue;
                }
                return false;
            }
        }
    }
    false
}

/// Binary-searches sorted disjoint `[start, end)` spans for the span containing `idx`.
#[inline]
pub(super) fn find_span_index(spans: &[(usize, usize)], idx: usize) -> Option<usize> {
    let pos = spans.partition_point(|&(s, _)| s <= idx);
    let fi = pos.checked_sub(1)?;
    (idx < spans[fi].1).then_some(fi)
}

fn is_opt_buf_local_label(lbl: &str) -> bool {
    lbl.contains("_bb")
        || lbl.contains("_j")
        || lbl.contains("_L")
        || lbl.contains("_tail")
        || lbl.contains("_sat")
        || lbl.contains("_cmp_")
        || lbl.contains("_memset_")
        || lbl.starts_with('.')
}

fn is_opt_buf_directive(item: &LirItem) -> bool {
    matches!(
        item,
        LirItem::Org(_)
            | LirItem::Bndry(_)
            | LirItem::Equ(_, _)
            | LirItem::DataBytes(_)
            | LirItem::DataWords(_)
    ) || matches!(item, LirItem::Inst(LirInst::Raw(s)) if s.trim_start().starts_with('.'))
}

/// Cached liveness context over a mutable `Option<LirLine>` buffer (`None` = deleted slot).
///
/// Lazily builds per-line `RuleKind`, function anchor/stop-point indices, and label positions
/// once on the first liveness query, avoiding $O(F)$ function cloning and `rule_view` rebuilds
/// per query. Callers keep the cache synchronized in $O(1)$ per edit via `set_slot`,
/// `clear_range`, or `refresh_slot`.
pub(super) struct OptBufLiveness {
    initialized: bool,
    kinds: Vec<RuleKind>,
    /// Sorted indices of non-local labels (for $O(\log F)$ `fn_s` lookup).
    anchors: Vec<usize>,
    /// Sorted `(idx, is_directive)` positions outside `AsmBegin..AsmEnd` (for $O(\log F)$ `fn_e`).
    stop_points: Vec<(usize, bool)>,
    /// Maps label name -> unique index, or `usize::MAX` if duplicated (see `dup_labels`).
    label_pos: HashMap<String, usize>,
    /// Sorted positions for any label name that appears multiple times in the buffer.
    dup_labels: HashMap<String, Vec<usize>>,
}

struct ScopedOptLabels<'a> {
    live: &'a OptBufLiveness,
    fn_s: usize,
    fn_e: usize,
}

impl LabelLookup for ScopedOptLabels<'_> {
    #[inline]
    fn get_label(&self, name: &str) -> Option<usize> {
        let &idx = self.live.label_pos.get(name)?;
        if idx != usize::MAX {
            (idx >= self.fn_s && idx < self.fn_e).then_some(idx)
        } else {
            self.live
                .dup_labels
                .get(name)?
                .iter()
                .rev()
                .copied()
                .find(|&p| p >= self.fn_s && p < self.fn_e)
        }
    }
}

impl OptBufLiveness {
    pub(super) fn new() -> Self {
        Self {
            initialized: false,
            kinds: Vec::new(),
            anchors: Vec::new(),
            stop_points: Vec::new(),
            label_pos: HashMap::new(),
            dup_labels: HashMap::new(),
        }
    }

    fn ensure_init(&mut self, lines: &[Option<LirLine>]) {
        if self.initialized {
            debug_assert_eq!(self.kinds.len(), lines.len());
            return;
        }
        self.kinds.clear();
        self.kinds.reserve(lines.len());
        self.anchors.clear();
        self.stop_points.clear();
        self.label_pos.clear();
        self.dup_labels.clear();
        let mut in_asm = false;
        for (idx, slot) in lines.iter().enumerate() {
            let kind = match slot {
                Some(line) => {
                    match line.annotations.region {
                        Some(LirRegion::AsmBegin) => in_asm = true,
                        Some(LirRegion::AsmEnd) => in_asm = false,
                        _ => {
                            if let LirItem::Label(lbl) = &line.item
                                && !is_opt_buf_local_label(lbl)
                            {
                                self.anchors.push(idx);
                                if !in_asm {
                                    self.stop_points.push((idx, false));
                                }
                            } else if !in_asm && is_opt_buf_directive(&line.item) {
                                self.stop_points.push((idx, true));
                            }
                        }
                    }
                    super::rule_view(line)
                }
                None => RuleKind::EmptyOrComment,
            };
            if let RuleKind::Label(ref lbl) = kind {
                match self.label_pos.entry(lbl.clone()) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(idx);
                    }
                    std::collections::hash_map::Entry::Occupied(mut e) => {
                        let prev = *e.get();
                        if prev != usize::MAX {
                            *e.get_mut() = usize::MAX;
                            self.dup_labels.insert(lbl.clone(), vec![prev, idx]);
                        } else if let Some(v) = self.dup_labels.get_mut(lbl) {
                            v.push(idx);
                        }
                    }
                }
            }
            self.kinds.push(kind);
        }
        self.initialized = true;
    }

    fn fn_span_for(
        &self,
        lines: &[Option<LirLine>],
        start: usize,
        end_cap: usize,
    ) -> (usize, usize) {
        let anchor_pos = self.anchors.partition_point(|&a| a <= start);
        let fn_s = if anchor_pos > 0 {
            self.anchors[anchor_pos - 1]
        } else {
            0
        };
        let cur_fn = match lines[fn_s].as_ref().map(|l| &l.item) {
            Some(LirItem::Label(lbl)) => Some(lbl.as_str()),
            _ => None,
        };
        let mut fn_e = end_cap;
        let sp_start = self.stop_points.partition_point(|&(p, _)| p < start);
        for &(p, is_dir) in &self.stop_points[sp_start..] {
            if p >= end_cap {
                break;
            }
            if p <= fn_s {
                continue;
            }
            if is_dir {
                fn_e = p;
                break;
            }
            if let Some(LirItem::Label(lbl)) = lines[p].as_ref().map(|l| &l.item)
                && !is_intra_fn_label(lbl, cur_fn)
                && !cur_fn.is_some_and(|f| lbl.strip_prefix(f).is_some_and(|r| r.starts_with('_')))
            {
                fn_e = p;
                break;
            }
        }
        (fn_s, fn_e)
    }

    pub(super) fn refresh_slot(&mut self, idx: usize, line: Option<&LirLine>) {
        if !self.initialized {
            return;
        }
        let new_kind = line.map_or(RuleKind::EmptyOrComment, super::rule_view);
        let old_kind = std::mem::replace(&mut self.kinds[idx], new_kind);
        let new_is_structural = matches!(self.kinds[idx], RuleKind::Label(_) | RuleKind::Directive)
            || line.is_some_and(|l| {
                matches!(
                    l.annotations.region,
                    Some(LirRegion::AsmBegin | LirRegion::AsmEnd)
                ) || is_opt_buf_directive(&l.item)
            });
        if new_is_structural {
            self.initialized = false;
            return;
        }
        match old_kind {
            RuleKind::Label(old_lbl) => {
                if !is_opt_buf_local_label(&old_lbl) {
                    self.initialized = false;
                    return;
                }
                if let Some(&pos) = self.label_pos.get(&old_lbl) {
                    if pos == idx {
                        self.label_pos.remove(&old_lbl);
                    } else if pos == usize::MAX
                        && let Some(v) = self.dup_labels.get_mut(&old_lbl)
                    {
                        v.retain(|&p| p != idx);
                    }
                }
            }
            RuleKind::Directive => {
                self.initialized = false;
            }
            RuleKind::EmptyOrComment | RuleKind::Inst { .. } => {}
        }
    }

    #[inline]
    pub(super) fn refresh_indices(&mut self, lines: &[Option<LirLine>], idxs: &[usize]) {
        if !self.initialized {
            return;
        }
        for &idx in idxs {
            self.refresh_slot(idx, lines[idx].as_ref());
        }
    }

    #[inline]
    pub(super) fn set_slot(
        &mut self,
        lines: &mut [Option<LirLine>],
        idx: usize,
        val: Option<LirLine>,
    ) {
        lines[idx] = val;
        self.refresh_slot(idx, lines[idx].as_ref());
    }

    #[inline]
    pub(super) fn clear_slots(&mut self, lines: &mut [Option<LirLine>], idxs: &[usize]) {
        for &idx in idxs {
            lines[idx] = None;
            self.refresh_slot(idx, None);
        }
    }

    #[inline]
    pub(super) fn clear_range(
        &mut self,
        lines: &mut [Option<LirLine>],
        range: std::ops::Range<usize>,
    ) {
        for idx in range {
            lines[idx] = None;
            self.refresh_slot(idx, None);
        }
    }

    pub(super) fn is_dead_at(
        &mut self,
        lines: &[Option<LirLine>],
        start: usize,
        regs: RegSet,
        flags: FlagSet,
        assume_abi_ret: bool,
        summary: Option<&CalleeLiveness<'_>>,
    ) -> bool {
        self.is_dead_at_capped(
            lines,
            start,
            lines.len(),
            regs,
            flags,
            assume_abi_ret,
            summary,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn is_dead_at_capped(
        &mut self,
        lines: &[Option<LirLine>],
        start: usize,
        end_cap: usize,
        regs: RegSet,
        flags: FlagSet,
        assume_abi_ret: bool,
        summary: Option<&CalleeLiveness<'_>>,
    ) -> bool {
        let eff_cap = end_cap.min(lines.len());
        if start >= eff_cap {
            return false;
        }
        self.ensure_init(lines);
        let (fn_s, fn_e) = self.fn_span_for(lines, start, eff_cap);
        let labels = ScopedOptLabels {
            live: self,
            fn_s,
            fn_e,
        };
        let policy = if assume_abi_ret {
            RetPolicy::IgnoreRetBc
        } else {
            RetPolicy::Strict
        };
        is_dead_at_impl(
            lines,
            &self.kinds,
            fn_e,
            &labels,
            start,
            regs,
            flags,
            policy,
            false,
            summary.copied(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query_a_dead(src: &str, start_line: usize) -> bool {
        let ls = LirLine::parse_legacy_lines(&src.lines().map(str::to_string).collect::<Vec<_>>());
        let kinds: Vec<RuleKind> = ls.iter().map(super::super::rule_view).collect();
        let lp = build_label_pos(&kinds, 0, ls.len());
        is_dead_at(
            &ls,
            &kinds,
            ls.len(),
            &lp,
            start_line,
            RegSet::r8(Reg8::A),
            FlagSet::NONE,
        )
    }

    #[test]
    fn clear_carry_before_sbc_adc_hl_is_transparent_to_a() {
        // A is overwritten after `and a; sbc hl, de` -> A is dead before `and a`.
        let dead_and = "f:\n    and a\n    sbc hl, de\n    ld a, 0\n    ret ; @live=a";
        assert!(query_a_dead(dead_and, 1));

        // Same for `or a; adc hl, bc` with a comment in between.
        let dead_or = "f:\n    or a\n    ; clear carry\n    adc hl, bc\n    ret ; @live=h,l";
        assert!(query_a_dead(dead_or, 1));

        // A is LIVE after `and a; sbc hl, de` -> must NOT treat `and a` as killing A!
        let live_after = "f:\n    and a\n    sbc hl, de\n    ret ; @live=a";
        assert!(!query_a_dead(live_after, 1));

        // `and a` NOT followed by `sbc/adc hl, rr` still reads A for Z flag.
        let reads_z = "f:\n    and a\n    jr z, f_bb1\n    ld a, 0\nf_bb1:\n    ret ; @live=h,l";
        assert!(!query_a_dead(reads_z, 1));
    }
}
