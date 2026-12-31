//! Line buffer with deletable slots, incremental liveness, and deferred insertions.

use super::lir_query::{Ld16Src, is_terminator, label_of, ld16_src, uncond_jump};
use crate::lir::{LirInst, LirItem, LirLine, Reg16, SymExpr};
use crate::peephole::is_intra_fn_label;
use crate::peephole::liveness::OptBufLiveness;
use crate::peephole::size_peep::cond_jump_lir;
use std::collections::HashMap;

/// A line stream whose entries can be deleted in place, so indices stay valid across rules.
pub(super) struct SlotBuf<'a> {
    pub(super) out: Vec<Option<LirLine>>,
    pub(super) live: OptBufLiveness,
    /// First definition of each label in the input. Rules never move labels.
    pub(super) label_idx: HashMap<&'a str, usize>,
    /// Lines to add after the slot with the given index.
    pub(super) insertions: Vec<(usize, Vec<LirLine>)>,
    pub(super) changed: bool,
}

impl<'a> SlotBuf<'a> {
    pub(super) fn new(lines: &'a [LirLine]) -> Self {
        let mut label_idx: HashMap<&str, usize> = HashMap::new();
        for (idx, line) in lines.iter().enumerate() {
            if let Some(lbl) = label_of(line) {
                label_idx.entry(lbl).or_insert(idx);
            }
        }
        Self {
            out: lines.iter().cloned().map(Some).collect(),
            live: OptBufLiveness::new(),
            label_idx,
            insertions: Vec::new(),
            changed: false,
        }
    }

    /// Tries `rule` at every occupied slot that has at least `tail` slots after it. The rule
    /// returns the slot to continue from, or `None` when it does not apply.
    pub(super) fn scan(
        &mut self,
        tail: usize,
        mut rule: impl FnMut(&mut Self, usize) -> Option<usize>,
    ) {
        let mut i = 0usize;
        while i + tail < self.out.len() {
            i = self.out[i]
                .is_some()
                .then(|| rule(self, i))
                .flatten()
                .unwrap_or(i + 1);
        }
    }

    /// The remaining lines and insertions, with `helpers` placed after the last plain `ret`.
    pub(super) fn into_lines(self, helpers: Vec<LirLine>) -> Vec<LirLine> {
        let mut final_lines: Vec<LirLine> =
            Vec::with_capacity(self.out.len() + self.insertions.len() * 2 + helpers.len());
        let mut ins_map: HashMap<usize, Vec<LirLine>> = HashMap::new();
        for (idx, extra) in self.insertions {
            ins_map.entry(idx).or_default().extend(extra);
        }
        for (idx, slot) in self.out.into_iter().enumerate() {
            final_lines.extend(slot);
            if let Some(extra) = ins_map.remove(&idx) {
                final_lines.extend(extra);
            }
        }
        if !helpers.is_empty() {
            let at = final_lines
                .iter()
                .rposition(|l| matches!(l.item, LirItem::Inst(LirInst::Ret(None))))
                .map_or(final_lines.len(), |last_ret| last_ret + 1);
            final_lines.splice(at..at, helpers);
        }
        final_lines
    }
}

/// The slot of `lbl`, unless the label was deleted.
pub(super) fn find_label(
    label_idx: &HashMap<&str, usize>,
    out: &[Option<LirLine>],
    lbl: &str,
) -> Option<usize> {
    label_idx.get(lbl).copied().filter(|&k| out[k].is_some())
}

pub(super) fn next_slot(lines: &[Option<LirLine>], mut i: usize) -> Option<usize> {
    while i < lines.len() {
        if let Some(line) = &lines[i]
            && !matches!(line.item, LirItem::Blank | LirItem::Comment(_))
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Counts incoming CFG edges (explicit jump/djnz references + fallthrough) for every label.
pub(super) fn count_label_preds(lines: &[Option<LirLine>]) -> HashMap<String, usize> {
    let mut preds: HashMap<String, usize> = HashMap::new();
    let mut prev_falls_through = false;
    for slot in lines {
        let Some(line) = slot else {
            continue;
        };
        if matches!(line.item, LirItem::Blank | LirItem::Comment(_)) {
            continue;
        }
        if let Some(lbl) = label_of(line) {
            if prev_falls_through {
                *preds.entry(lbl.to_string()).or_default() += 1;
            }
            continue;
        }
        if let Some((_, tgt)) = cond_jump_lir(line) {
            *preds.entry(tgt.to_string()).or_default() += 1;
            prev_falls_through = true;
        } else if let Some(tgt) = uncond_jump(line) {
            *preds.entry(tgt.to_string()).or_default() += 1;
            prev_falls_through = false;
        } else if let LirItem::Inst(LirInst::Djnz(tgt)) = &line.item {
            *preds.entry(tgt.clone()).or_default() += 1;
            prev_falls_through = true;
        } else if is_terminator(line) {
            prev_falls_through = false;
        } else {
            if let LirItem::Inst(LirInst::Call { target, .. }) = &line.item {
                *preds.entry(target.clone()).or_default() += 2;
            }
            prev_falls_through = true;
        }
    }
    preds
}

/// Counts explicit jump/branch references (excluding fallthrough) to each label.
pub(super) fn count_label_refs(lines: &[Option<LirLine>]) -> HashMap<String, usize> {
    let mut refs: HashMap<String, usize> = HashMap::new();
    for slot in lines {
        let Some(line) = slot else {
            continue;
        };
        if matches!(
            line.item,
            LirItem::Blank | LirItem::Comment(_) | LirItem::Label(_)
        ) {
            continue;
        }
        if let Some((_, tgt)) = cond_jump_lir(line) {
            *refs.entry(tgt.to_string()).or_default() += 1;
        } else if let Some(tgt) = uncond_jump(line) {
            *refs.entry(tgt.to_string()).or_default() += 1;
        } else if let LirItem::Inst(LirInst::Djnz(tgt)) = &line.item {
            *refs.entry(tgt.clone()).or_default() += 1;
        }
    }
    refs
}

pub(super) fn ld16_at(slot: &Option<LirLine>, dst: Reg16) -> Option<Ld16Src> {
    slot.as_ref().and_then(|l| ld16_src(l, dst))
}

pub(super) fn st16_mem(slot: &Option<LirLine>, src: Reg16) -> Option<&SymExpr> {
    match slot.as_ref().map(|l| &l.item) {
        Some(LirItem::Inst(LirInst::St16Mem { addr, src: s })) if *s == src => Some(addr),
        _ => None,
    }
}

pub(super) fn is_ex_de_hl(slot: &Option<LirLine>) -> bool {
    matches!(
        slot.as_ref().map(|l| &l.item),
        Some(LirItem::Inst(LirInst::ExDeHl))
    )
}

fn top_level_fn_label(line: &LirLine) -> Option<&str> {
    let LirItem::Label(name) = &line.item else {
        return None;
    };
    if !name.is_empty()
        && !name.starts_with('.')
        && !name.contains("_bb")
        && !name.contains("_cmp_")
        && !name.contains("_ovf_")
        && !name.contains("_tail")
    {
        Some(name.as_str())
    } else {
        None
    }
}

/// `(start, end)` slot ranges of the functions in the buffer.
pub(super) fn top_level_fn_spans(out: &[Option<LirLine>]) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut cur: Option<(usize, &str)> = None;
    for (idx, slot) in out.iter().enumerate() {
        if let Some(lbl) = slot.as_ref().and_then(top_level_fn_label)
            && !cur.is_some_and(|(_, name)| is_intra_fn_label(lbl, Some(name)))
        {
            if let Some((start, _)) = cur {
                spans.push((start, idx));
            }
            cur = Some((idx, lbl));
        }
    }
    if let Some((start, _)) = cur {
        spans.push((start, out.len()));
    }
    spans
}
