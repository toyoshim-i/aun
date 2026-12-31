//! Callee summaries shared by the cleanups that look across calls.

use crate::lir::{FlagSet, LirInst, LirItem, LirLine, RegSet};
use crate::peephole::context::{
    PeepholeFnContext, all_gpr_mask, compute_fn_kills_a_on_entry, compute_fn_no_hl_input,
    compute_fn_no_mem_write, compute_lir_fn_clobbers,
};
use crate::peephole::index_copy::known_runtime_call_abi;
use crate::peephole::liveness::CalleeLiveness;
use crate::peephole::{RuleKind, liveness};
use std::collections::{HashMap, HashSet};

/// What is known about the callees of a chunk.
pub(super) struct CalleeFacts<'a> {
    pub(super) fn_clobbers: HashMap<&'a str, RegSet>,
    pub(super) fn_kills_a: HashSet<&'a str>,
    pub(super) fn_no_hl_input: HashSet<&'a str>,
    pub(super) fn_no_mem_write: HashSet<&'a str>,
}

impl<'a> CalleeFacts<'a> {
    /// Facts about the functions in `ctx`, completed with the module summaries for the others.
    pub(super) fn collect(
        ctx: &'a PeepholeFnContext<'_>,
        fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    ) -> Self {
        let (lines, kinds, fn_spans) = (ctx.lines, &ctx.kinds, &ctx.fn_spans);
        let mut facts = Self {
            fn_clobbers: compute_lir_fn_clobbers(lines, kinds, fn_spans),
            fn_kills_a: compute_fn_kills_a_on_entry(lines, fn_spans),
            fn_no_hl_input: compute_fn_no_hl_input(lines, fn_spans),
            fn_no_mem_write: compute_fn_no_mem_write(lines, kinds, fn_spans, fn_private_ranges),
        };
        if let Some(ms) = &ctx.module_summaries {
            for (k, &v) in &ms.fn_clobbers {
                facts.fn_clobbers.entry(k.as_str()).or_insert(v);
            }
            facts
                .fn_kills_a
                .extend(ms.fn_kills_a.iter().map(String::as_str));
            facts
                .fn_no_hl_input
                .extend(ms.fn_no_hl_input.iter().map(String::as_str));
            facts
                .fn_no_mem_write
                .extend(ms.fn_no_mem_write.iter().map(String::as_str));
        }
        facts
    }

    /// Registers a call to `target` may overwrite (all of them for an unknown callee).
    pub(super) fn clobbers_of(&self, target: &str) -> RegSet {
        known_runtime_call_abi(target)
            .map(|(_, cl)| cl)
            .or_else(|| self.fn_clobbers.get(target).copied())
            .unwrap_or_else(all_gpr_mask)
    }

    /// CFG deadness check for registers and flags, aware that:
    /// - Unconditional `call` ignores flags and kills `A` when the callee kills `A` on entry.
    /// - `djnz` reads/writes only `B` (never flags or `A`).
    /// - Unannotated `ret` in Aun Z80 ABI can return `A`/`DE`/`HL` (never `B`/`C` or flags).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn is_dead(
        &self,
        lines: &[LirLine],
        kinds: &[RuleKind],
        end: usize,
        label_pos: &HashMap<&str, usize>,
        from_idx: usize,
        reg_mask: RegSet,
        flag_mask: FlagSet,
        deleting_write: bool,
    ) -> bool {
        liveness::is_dead_at_with_summary(
            lines,
            kinds,
            end,
            label_pos,
            from_idx,
            reg_mask,
            flag_mask,
            deleting_write,
            CalleeLiveness {
                fn_kills_a: Some(&self.fn_kills_a),
                ..CalleeLiveness::default()
            },
        )
    }

    /// CFG deadness check for registers that also follows calls whose callee overwrites them or
    /// takes no input in `HL`.
    pub(super) fn is_reg_dead(
        &self,
        lines: &[LirLine],
        kinds: &[RuleKind],
        end: usize,
        label_pos: &HashMap<&str, usize>,
        from_idx: usize,
        reg_mask: RegSet,
    ) -> bool {
        liveness::is_dead_at_with_summary(
            lines,
            kinds,
            end,
            label_pos,
            from_idx,
            reg_mask,
            FlagSet::NONE,
            false,
            CalleeLiveness {
                fn_clobbers: Some(&self.fn_clobbers),
                fn_kills_a: Some(&self.fn_kills_a),
                fn_no_hl_input: Some(&self.fn_no_hl_input),
                fn_entry_dead_mask: None,
            },
        )
    }
}

/// For each jump target, the index of the only function that jumps to it, or `usize::MAX` when
/// several do.
pub(super) fn cross_fn_label_owners<'a>(
    lines: &'a [LirLine],
    fn_spans: &[(usize, usize)],
) -> HashMap<&'a str, usize> {
    let mut owners: HashMap<&str, usize> = HashMap::new();
    for (fi, &(s, e)) in fn_spans.iter().enumerate() {
        for line in &lines[s..e] {
            if let LirItem::Inst(
                LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target),
            ) = &line.item
            {
                let entry = owners.entry(target.as_str()).or_insert(fi);
                if *entry != fi {
                    *entry = usize::MAX;
                }
            }
        }
    }
    owners
}
