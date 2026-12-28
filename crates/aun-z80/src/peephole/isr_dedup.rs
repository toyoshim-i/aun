//! Post-peephole folding of identical, frameless `#[reentrant]` ISR clones (#705).
//!
//! `aun_ir::call_graph::split_isr_shared_reentrant_fns` clones every `#[reentrant]`
//! helper reachable from both main and an ISR (or across distinct ISR priority groups)
//! into a `<fn>__isr_p<N>` copy so each context can receive an isolated Uchiguri static
//! RAM frame. After Z80 register allocation and peephole optimization, small helpers
//! that live entirely in registers (touching neither their Uchiguri frame nor SMC)
//! emit byte-for-byte identical code for both copies. This pass folds those redundant
//! clones back into the original symbol (to a fixpoint, so callers of folded helpers
//! fold too).

use std::collections::{HashMap, HashSet};

use super::is_intra_fn_label;
use crate::lir::{LirEmission, LirInst, LirItem, LirLine, LirRegion, SymExpr};
use crate::uchiguri::RamLayout;

#[derive(Debug, Clone, PartialEq, Eq)]
enum NormSymExpr {
    Addr(u16),
    Local(usize),
    LocalOffset(usize, i16),
    Ext(String),
    ExtOffset(String, i16),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum NormItem {
    Label(usize),
    Inst(LirInst),
    DataBytes(Vec<u8>),
    DataWords(Vec<NormSymExpr>),
    Org(u16),
    Bndry(u16),
    Equ(String, u16),
}

fn is_trivia(line: &LirLine) -> bool {
    matches!(
        line.item,
        LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_)
    )
}

fn is_unconditional_terminator(item: &LirItem) -> bool {
    match item {
        LirItem::Inst(
            LirInst::Ret(None)
            | LirInst::Reti
            | LirInst::Retn
            | LirInst::Jp { cond: None, .. }
            | LirInst::Jr { cond: None, .. }
            | LirInst::Halt,
        )
        | LirItem::DataBytes(_)
        | LirItem::DataWords(_) => true,
        LirItem::Inst(LirInst::Raw(raw)) => matches!(
            crate::lir::parse_line(raw.trim()),
            LirItem::Inst(
                LirInst::Ret(None)
                    | LirInst::Reti
                    | LirInst::Retn
                    | LirInst::Jp { cond: None, .. }
                    | LirInst::Jr { cond: None, .. }
                    | LirInst::Halt
            )
        ),
        _ => false,
    }
}

fn build_all_frame_ranges(layout: &RamLayout) -> HashMap<u32, Vec<(u16, u16)>> {
    let mut map: HashMap<u32, Vec<(u16, u16)>> = HashMap::new();
    for frame in &layout.fn_frames {
        let entry = map.entry(frame.func_id).or_default();
        if frame.locals_size > 0 {
            entry.push((
                frame.locals_base,
                frame.locals_base.wrapping_add(frame.locals_size),
            ));
        }
        if frame.scratch_size > 0 {
            entry.push((
                frame.scratch_base,
                frame.scratch_base.wrapping_add(frame.scratch_size),
            ));
        }
    }
    for (&fid, &addr) in &layout.fn_outer_ix_spill_addrs {
        map.entry(fid)
            .or_default()
            .push((addr, addr.wrapping_add(2)));
    }
    map
}

fn addr_in_ranges(addr: u16, ranges: &[(u16, u16)]) -> bool {
    ranges.iter().any(|&(lo, hi)| addr >= lo && addr < hi)
}

fn expr_touches_frame(expr: &SymExpr, ram_base: u16, ranges: &[(u16, u16)]) -> bool {
    if ranges.is_empty() {
        return false;
    }
    match expr {
        SymExpr::Addr(a) => addr_in_ranges(*a, ranges),
        SymExpr::Sym(s) => s == "__aun_ram" && addr_in_ranges(ram_base, ranges),
        SymExpr::SymOffset(s, off) => {
            s == "__aun_ram" && addr_in_ranges(ram_base.wrapping_add(*off as u16), ranges)
        }
    }
}

fn expr_sym_name(expr: &SymExpr) -> Option<&str> {
    match expr {
        SymExpr::Sym(s) | SymExpr::SymOffset(s, _) => Some(s.as_str()),
        SymExpr::Addr(_) => None,
    }
}

fn span_is_frameless_and_pure(
    lines: &[LirLine],
    start: usize,
    end: usize,
    local_labels: &HashSet<&str>,
    ram_base: u16,
    frame_ranges: &[(u16, u16)],
) -> bool {
    for line in &lines[start..end] {
        match &line.item {
            LirItem::DataWords(words) => {
                if words
                    .iter()
                    .any(|w| expr_touches_frame(w, ram_base, frame_ranges))
                {
                    return false;
                }
            }
            LirItem::Inst(inst) => match inst {
                LirInst::LdMem8 { addr, .. }
                | LirInst::Ld16Mem { addr, .. }
                | LirInst::Ld16Imm { val: addr, .. }
                | LirInst::Ld8SymHi { sym: addr, .. } => {
                    if expr_touches_frame(addr, ram_base, frame_ranges) {
                        return false;
                    }
                }
                LirInst::StMem8 { addr, .. } | LirInst::St16Mem { addr, .. } => {
                    if expr_touches_frame(addr, ram_base, frame_ranges) {
                        return false;
                    }
                    // Reject self-modifying writes to any label inside the function.
                    if expr_sym_name(addr).is_some_and(|s| local_labels.contains(s)) {
                        return false;
                    }
                }
                LirInst::Raw(raw) => {
                    if raw.contains("__aun_ram") || local_labels.iter().any(|lbl| raw.contains(lbl))
                    {
                        return false;
                    }
                    if !frame_ranges.is_empty() && raw.contains('(') {
                        return false;
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }
    true
}

fn normalize_sym_expr(expr: &SymExpr, local_idx: &HashMap<&str, usize>) -> NormSymExpr {
    match expr {
        SymExpr::Addr(a) => NormSymExpr::Addr(*a),
        SymExpr::Sym(s) => match local_idx.get(s.as_str()) {
            Some(&id) => NormSymExpr::Local(id),
            None => NormSymExpr::Ext(s.clone()),
        },
        SymExpr::SymOffset(s, off) => match local_idx.get(s.as_str()) {
            Some(&id) => NormSymExpr::LocalOffset(id, *off),
            None => NormSymExpr::ExtOffset(s.clone(), *off),
        },
    }
}

fn normalize_sym_for_inst(sym: &str, local_idx: &HashMap<&str, usize>) -> String {
    match local_idx.get(sym) {
        Some(&id) => format!("$L{id}"),
        None => sym.to_string(),
    }
}

fn normalize_expr_for_inst(expr: &SymExpr, local_idx: &HashMap<&str, usize>) -> SymExpr {
    match expr {
        SymExpr::Addr(a) => SymExpr::Addr(*a),
        SymExpr::Sym(s) => SymExpr::Sym(normalize_sym_for_inst(s, local_idx)),
        SymExpr::SymOffset(s, off) => {
            SymExpr::SymOffset(normalize_sym_for_inst(s, local_idx), *off)
        }
    }
}

fn normalize_inst(inst: &LirInst, local_idx: &HashMap<&str, usize>) -> LirInst {
    match inst {
        LirInst::LdMem8 { dst, addr } => LirInst::LdMem8 {
            dst: *dst,
            addr: normalize_expr_for_inst(addr, local_idx),
        },
        LirInst::StMem8 { addr, src } => LirInst::StMem8 {
            addr: normalize_expr_for_inst(addr, local_idx),
            src: *src,
        },
        LirInst::Ld16Imm { dst, val } => LirInst::Ld16Imm {
            dst: *dst,
            val: normalize_expr_for_inst(val, local_idx),
        },
        LirInst::Ld8SymHi { dst, sym } => LirInst::Ld8SymHi {
            dst: *dst,
            sym: normalize_expr_for_inst(sym, local_idx),
        },
        LirInst::Ld16Mem { dst, addr } => LirInst::Ld16Mem {
            dst: *dst,
            addr: normalize_expr_for_inst(addr, local_idx),
        },
        LirInst::St16Mem { addr, src } => LirInst::St16Mem {
            addr: normalize_expr_for_inst(addr, local_idx),
            src: *src,
        },
        LirInst::Jp { cond, target } => LirInst::Jp {
            cond: *cond,
            target: normalize_sym_for_inst(target, local_idx),
        },
        LirInst::Jr { cond, target } => LirInst::Jr {
            cond: *cond,
            target: normalize_sym_for_inst(target, local_idx),
        },
        LirInst::Djnz(target) => LirInst::Djnz(normalize_sym_for_inst(target, local_idx)),
        LirInst::Call { cond, target } => LirInst::Call {
            cond: *cond,
            target: normalize_sym_for_inst(target, local_idx),
        },
        other => other.clone(),
    }
}

fn normalize_span(lines: &[LirLine], start: usize, end: usize) -> Vec<NormItem> {
    let mut local_idx: HashMap<&str, usize> = HashMap::new();
    for line in &lines[start..end] {
        if let LirItem::Label(lbl) = &line.item {
            let next_id = local_idx.len();
            local_idx.entry(lbl.as_str()).or_insert(next_id);
        }
    }
    let mut out = Vec::new();
    for line in &lines[start..end] {
        match &line.item {
            LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => {}
            LirItem::Label(lbl) => out.push(NormItem::Label(local_idx[lbl.as_str()])),
            LirItem::Inst(inst) => out.push(NormItem::Inst(normalize_inst(inst, &local_idx))),
            LirItem::DataBytes(b) => out.push(NormItem::DataBytes(b.clone())),
            LirItem::DataWords(w) => out.push(NormItem::DataWords(
                w.iter()
                    .map(|e| normalize_sym_expr(e, &local_idx))
                    .collect(),
            )),
            LirItem::Org(a) => out.push(NormItem::Org(*a)),
            LirItem::Bndry(a) => out.push(NormItem::Bndry(*a)),
            LirItem::Equ(k, v) => out.push(NormItem::Equ(k.clone(), *v)),
        }
    }
    out
}

fn collect_fn_spans(
    lines: &[LirLine],
    all_top_syms: &HashSet<String>,
) -> HashMap<String, (usize, usize)> {
    let mut spans: HashMap<String, (usize, usize)> = HashMap::new();
    let mut cur: Option<(String, usize)> = None;
    let mut in_asm = false;

    for (idx, line) in lines.iter().enumerate() {
        match line.annotations.region {
            Some(LirRegion::AsmBegin) => {
                in_asm = true;
                continue;
            }
            Some(LirRegion::AsmEnd) => {
                in_asm = false;
                continue;
            }
            _ => {}
        }
        if in_asm {
            continue;
        }
        match &line.item {
            LirItem::Label(lbl) => {
                let starts_new_fn = all_top_syms.contains(lbl.as_str());
                if starts_new_fn {
                    if let Some((prev_lbl, start)) = cur.take() {
                        spans.insert(prev_lbl, (start, idx));
                    }
                    cur = Some((lbl.clone(), idx));
                } else if let Some((ref cur_lbl, _)) = cur
                    && !is_intra_fn_label(lbl, Some(cur_lbl.as_str()))
                {
                    let (prev_lbl, start) = cur.take().unwrap();
                    spans.insert(prev_lbl, (start, idx));
                }
            }
            LirItem::Org(_) | LirItem::Equ(..) => {
                if let Some((prev_lbl, start)) = cur.take() {
                    spans.insert(prev_lbl, (start, idx));
                }
            }
            _ => {}
        }
    }
    if let Some((prev_lbl, start)) = cur {
        spans.insert(prev_lbl, (start, lines.len()));
    }
    spans
}

fn span_is_self_contained(lines: &[LirLine], start: usize, end: usize) -> bool {
    // Reject if preceded directly by another label or a fallthrough instruction.
    if let Some(prev) = (0..start).rev().find(|&i| !is_trivia(&lines[i])) {
        let prev_ok = matches!(
            lines[prev].item,
            LirItem::Org(_) | LirItem::Bndry(_) | LirItem::Equ(..)
        ) || is_unconditional_terminator(&lines[prev].item);
        if !prev_ok {
            return false;
        }
    }
    // Reject if the span does not end with an unconditional terminator (or data).
    let Some(last) = (start..end).rev().find(|&i| !is_trivia(&lines[i])) else {
        return false;
    };
    is_unconditional_terminator(&lines[last].item)
}

fn rewrite_sym_expr(expr: &SymExpr, rewrites: &HashMap<String, String>) -> Option<SymExpr> {
    match expr {
        SymExpr::Sym(s) => rewrites
            .get(s.as_str())
            .map(|tgt| SymExpr::Sym(tgt.clone())),
        SymExpr::SymOffset(s, off) => rewrites
            .get(s.as_str())
            .map(|tgt| SymExpr::SymOffset(tgt.clone(), *off)),
        SymExpr::Addr(_) => None,
    }
}

fn collect_refs_in_line(line: &LirLine, watch: &HashSet<String>, out: &mut HashSet<String>) {
    let note_expr = |expr: &SymExpr, out_ref: &mut HashSet<String>| match expr {
        SymExpr::Sym(s) | SymExpr::SymOffset(s, _) => {
            if watch.contains(s.as_str()) {
                out_ref.insert(s.clone());
            }
        }
        SymExpr::Addr(_) => {}
    };
    match &line.item {
        LirItem::DataWords(words) => {
            for expr in words {
                note_expr(expr, out);
            }
        }
        LirItem::Inst(inst) => match inst {
            LirInst::Jp { target, .. }
            | LirInst::Jr { target, .. }
            | LirInst::Call { target, .. }
            | LirInst::Djnz(target) => {
                if watch.contains(target.as_str()) {
                    out.insert(target.clone());
                }
            }
            LirInst::Ld16Imm { val: expr, .. }
            | LirInst::Ld16Mem { addr: expr, .. }
            | LirInst::St16Mem { addr: expr, .. }
            | LirInst::LdMem8 { addr: expr, .. }
            | LirInst::StMem8 { addr: expr, .. } => note_expr(expr, out),
            LirInst::Raw(raw) => {
                for lbl in watch {
                    if raw.contains(lbl.as_str()) {
                        out.insert(lbl.clone());
                    }
                }
            }
            _ => {}
        },
        _ => {}
    }
}

/// Folds frameless `#[reentrant]` ISR clones (`<fn>__isr_p<N>`) whose post-peephole LIR
/// body is identical to `<fn>` back into `<fn>`, rewriting all references and dropping
/// the redundant clone when unreferenced (#705).
pub(crate) fn fold_identical_isr_clones(
    stream: LirEmission,
    program: &aun_ir::IrProgram,
    layout: &RamLayout,
    protected_syms: &HashSet<String>,
) -> LirEmission {
    struct Candidate {
        clone_id: u32,
        orig_id: u32,
        clone_sym: String,
        orig_sym: String,
    }

    let name_to_idx: HashMap<&str, usize> = program
        .functions
        .iter()
        .enumerate()
        .map(|(i, f)| (f.name.as_str(), i))
        .collect();

    let mut candidates: Vec<Candidate> = Vec::new();
    for f in &program.functions {
        if f.is_pub || f.export_name.is_some() {
            continue;
        }
        let Some((orig_name, prio_str)) = f.name.rsplit_once("__isr_p") else {
            continue;
        };
        if prio_str.is_empty() || !prio_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Some(&orig_idx) = name_to_idx.get(orig_name) else {
            continue;
        };
        let orig = &program.functions[orig_idx];
        if orig.overlay_state != f.overlay_state || orig.owner_state != f.owner_state {
            continue;
        }
        let clone_sym = crate::analysis::z80_sym(&f.name);
        let orig_sym = crate::analysis::z80_sym(&orig.name);
        if clone_sym == orig_sym || protected_syms.contains(&clone_sym) {
            continue;
        }
        candidates.push(Candidate {
            clone_id: f.id,
            orig_id: orig.id,
            clone_sym,
            orig_sym,
        });
    }

    if candidates.is_empty() {
        return stream;
    }

    let mut all_top_syms: HashSet<String> = HashSet::new();
    for f in &program.functions {
        let sym = crate::analysis::z80_sym(&f.name);
        all_top_syms.insert(format!("{sym}__ix"));
        all_top_syms.insert(sym);
    }
    for ef in &program.externs {
        all_top_syms.insert(crate::analysis::z80_sym(&ef.name));
    }
    for g in &program.globals {
        all_top_syms.insert(g.name.clone());
    }

    let frame_ranges = build_all_frame_ranges(layout);
    let ram_base = layout.ram_base;
    let mut lines = stream.into_lines();

    for _ in 0..candidates.len().max(1) {
        let spans = collect_fn_spans(&lines, &all_top_syms);

        let mut rewrites: HashMap<String, String> = HashMap::new();
        let mut drop_spans: HashMap<String, (usize, usize)> = HashMap::new();
        let mut internal_watch: HashMap<String, HashSet<String>> = HashMap::new();

        for cand in &candidates {
            let (Some(&(cs, ce)), Some(&(os, oe))) =
                (spans.get(&cand.clone_sym), spans.get(&cand.orig_sym))
            else {
                continue;
            };
            if !span_is_self_contained(&lines, cs, ce) || !span_is_self_contained(&lines, os, oe) {
                continue;
            }
            let clone_labels: HashSet<&str> = lines[cs..ce]
                .iter()
                .filter_map(|l| match &l.item {
                    LirItem::Label(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect();
            let orig_labels: HashSet<&str> = lines[os..oe]
                .iter()
                .filter_map(|l| match &l.item {
                    LirItem::Label(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect();
            let c_ranges = frame_ranges
                .get(&cand.clone_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let o_ranges = frame_ranges
                .get(&cand.orig_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            if !span_is_frameless_and_pure(&lines, cs, ce, &clone_labels, ram_base, c_ranges)
                || !span_is_frameless_and_pure(&lines, os, oe, &orig_labels, ram_base, o_ranges)
            {
                continue;
            }
            if normalize_span(&lines, cs, ce) != normalize_span(&lines, os, oe) {
                continue;
            }
            let internals: HashSet<String> = clone_labels
                .iter()
                .filter(|&&l| l != cand.clone_sym.as_str())
                .map(|&l| l.to_string())
                .collect();
            rewrites.insert(cand.clone_sym.clone(), cand.orig_sym.clone());
            drop_spans.insert(cand.clone_sym.clone(), (cs, ce));
            if !internals.is_empty() {
                internal_watch.insert(cand.clone_sym.clone(), internals);
            }
        }

        if rewrites.is_empty() {
            break;
        }

        // Do not fold any clone whose internal (non-entry) labels are referenced from outside.
        if !internal_watch.is_empty() {
            let mut rejected: Vec<String> = Vec::new();
            for (clone_sym, watch) in &internal_watch {
                let (cs, ce) = drop_spans[clone_sym];
                let mut found = HashSet::new();
                for (i, line) in lines.iter().enumerate() {
                    if i >= cs && i < ce {
                        continue;
                    }
                    collect_refs_in_line(line, watch, &mut found);
                    if !found.is_empty() {
                        rejected.push(clone_sym.clone());
                        break;
                    }
                }
            }
            for sym in rejected {
                rewrites.remove(&sym);
                drop_spans.remove(&sym);
            }
            if rewrites.is_empty() {
                break;
            }
        }

        // Rewrite all references from folded clones to their originals.
        for line in &mut lines {
            match &line.item {
                LirItem::DataWords(words) => {
                    let mut changed = false;
                    let new_words: Vec<SymExpr> = words
                        .iter()
                        .map(|expr| {
                            if let Some(new_e) = rewrite_sym_expr(expr, &rewrites) {
                                changed = true;
                                new_e
                            } else {
                                expr.clone()
                            }
                        })
                        .collect();
                    if changed {
                        let mut em = LirEmission::new();
                        em.emit_item(LirItem::DataWords(new_words)).unwrap();
                        *line = em.into_lines().pop().unwrap();
                    }
                }
                LirItem::Inst(LirInst::Call { cond, target }) => {
                    if let Some(tgt) = rewrites.get(target.as_str()) {
                        let ann = line.annotations.clone();
                        let mut rewritten = line.rewrite_instruction(LirInst::Call {
                            cond: *cond,
                            target: tgt.clone(),
                        });
                        rewritten.annotations = ann;
                        *line = rewritten;
                    }
                }
                LirItem::Inst(LirInst::Jp { cond, target }) => {
                    if let Some(tgt) = rewrites.get(target.as_str()) {
                        let ann = line.annotations.clone();
                        let mut rewritten = line.rewrite_instruction(LirInst::Jp {
                            cond: *cond,
                            target: tgt.clone(),
                        });
                        rewritten.annotations = ann;
                        *line = rewritten;
                    }
                }
                LirItem::Inst(LirInst::Jr { cond, target }) => {
                    if let Some(tgt) = rewrites.get(target.as_str()) {
                        let ann = line.annotations.clone();
                        let mut rewritten = line.rewrite_instruction(LirInst::Jr {
                            cond: *cond,
                            target: tgt.clone(),
                        });
                        rewritten.annotations = ann;
                        *line = rewritten;
                    }
                }
                LirItem::Inst(LirInst::Djnz(target)) => {
                    if let Some(tgt) = rewrites.get(target.as_str()) {
                        let ann = line.annotations.clone();
                        let mut rewritten = line.rewrite_instruction(LirInst::Djnz(tgt.clone()));
                        rewritten.annotations = ann;
                        *line = rewritten;
                    }
                }
                LirItem::Inst(LirInst::Ld16Imm { dst, val }) => {
                    if let Some(new_val) = rewrite_sym_expr(val, &rewrites) {
                        let ann = line.annotations.clone();
                        let mut rewritten = line.rewrite_instruction(LirInst::Ld16Imm {
                            dst: *dst,
                            val: new_val,
                        });
                        rewritten.annotations = ann;
                        *line = rewritten;
                    }
                }
                LirItem::Inst(LirInst::Ld16Mem { dst, addr }) => {
                    if let Some(new_addr) = rewrite_sym_expr(addr, &rewrites) {
                        let ann = line.annotations.clone();
                        let mut rewritten = line.rewrite_instruction(LirInst::Ld16Mem {
                            dst: *dst,
                            addr: new_addr,
                        });
                        rewritten.annotations = ann;
                        *line = rewritten;
                    }
                }
                LirItem::Inst(LirInst::St16Mem { addr, src }) => {
                    if let Some(new_addr) = rewrite_sym_expr(addr, &rewrites) {
                        let ann = line.annotations.clone();
                        let mut rewritten = line.rewrite_instruction(LirInst::St16Mem {
                            addr: new_addr,
                            src: *src,
                        });
                        rewritten.annotations = ann;
                        *line = rewritten;
                    }
                }
                LirItem::Inst(LirInst::LdMem8 { dst, addr }) => {
                    if let Some(new_addr) = rewrite_sym_expr(addr, &rewrites) {
                        let ann = line.annotations.clone();
                        let mut rewritten = line.rewrite_instruction(LirInst::LdMem8 {
                            dst: *dst,
                            addr: new_addr,
                        });
                        rewritten.annotations = ann;
                        *line = rewritten;
                    }
                }
                LirItem::Inst(LirInst::StMem8 { addr, src }) => {
                    if let Some(new_addr) = rewrite_sym_expr(addr, &rewrites) {
                        let ann = line.annotations.clone();
                        let mut rewritten = line.rewrite_instruction(LirInst::StMem8 {
                            addr: new_addr,
                            src: *src,
                        });
                        rewritten.annotations = ann;
                        *line = rewritten;
                    }
                }
                _ => {}
            }
        }

        // Check for any remaining references (e.g. in `Raw` inline asm) outside dropped spans.
        let mut in_dropped = vec![false; lines.len()];
        for &(s, e) in drop_spans.values() {
            for slot in &mut in_dropped[s..e] {
                *slot = true;
            }
        }
        let watch: HashSet<String> = drop_spans.keys().cloned().collect();
        let mut still_referenced: HashSet<String> = HashSet::new();
        for (i, line) in lines.iter().enumerate() {
            if in_dropped[i] {
                continue;
            }
            collect_refs_in_line(line, &watch, &mut still_referenced);
        }

        let mut drop_line = vec![false; lines.len()];
        let mut dropped_any = false;
        for (lbl, &(s, e)) in &drop_spans {
            if !still_referenced.contains(lbl) {
                dropped_any = true;
                for slot in &mut drop_line[s..e] {
                    *slot = true;
                }
            }
        }
        if !dropped_any {
            break;
        }
        lines = lines
            .into_iter()
            .enumerate()
            .filter_map(|(i, l)| (!drop_line[i]).then_some(l))
            .collect();
    }

    LirEmission::from_lines(lines)
}

/// Post-peephole exact main-register save pruning for normal (non-`using(shadow)`) `#[interrupt]`
/// handlers (#979).
///
/// `IsrFramePlan` emits full `push af; push bc; push de; push hl; push ix; push iy` prologues and
/// mirrored epilogues so intermediate peepholes can never silently clobber an unsaved register.
/// Once all peepholes finish, this pass inspects every post-peephole LIR instruction in each
/// normal ISR body (via typed `LirInst::effects()` plus exact whole-program callee clobber masks)
/// and strips `push`/`pop` pairs for any main register pair (`AF`, `BC`, `DE`, `HL`, `IX`, `IY`)
/// proven untouched by the ISR body, its `rearm` hook, and all transitive callees.
pub(crate) fn prune_unused_isr_main_saves(
    asm: LirEmission,
    program: &aun_ir::IrProgram,
    analysis: &crate::analysis::ProgramAnalysis,
) -> LirEmission {
    use crate::analysis::z80_sym;
    use crate::lir::{FlagSet, Reg8, Reg16, RegSet};
    use crate::regalloc::{RegMask, extern_clobber_mask};

    const PRO_REGS: [Reg16; 6] = [
        Reg16::AF,
        Reg16::BC,
        Reg16::DE,
        Reg16::HL,
        Reg16::IX,
        Reg16::IY,
    ];
    const EPI_REGS: [Reg16; 6] = [
        Reg16::IY,
        Reg16::IX,
        Reg16::HL,
        Reg16::DE,
        Reg16::BC,
        Reg16::AF,
    ];

    let mut isr_syms: HashMap<String, usize> = HashMap::new();
    for (i, func) in program.functions.iter().enumerate() {
        if !func.is_test
            && func.interrupt_source.is_some()
            && func.isr_using != Some(aun_ir::ISR_USING_SHADOW)
        {
            isr_syms.insert(z80_sym(&func.name), i);
        }
    }
    if isr_syms.is_empty() {
        return asm;
    }

    let mut sym_clobbers: HashMap<String, RegMask> = HashMap::new();
    for (i, func) in program.functions.iter().enumerate() {
        let mut mask = analysis.fn_clobbers.get(i).copied().unwrap_or(RegMask::ALL);
        if !analysis.vmir_fns.contains_key(&func.id) {
            mask = mask.union(RegMask::A).union(RegMask::HL);
        }
        let sym = z80_sym(&func.name);
        if analysis
            .fns
            .get(i)
            .is_some_and(|fa| fa.has_ix_static_fast_entry)
        {
            sym_clobbers.insert(format!("{sym}__ix"), mask);
        }
        sym_clobbers.insert(sym, mask);
    }
    for ef in &program.externs {
        sym_clobbers.insert(ef.name.clone(), extern_clobber_mask(ef));
    }

    let lines = asm.into_lines();
    let mut drop_line = vec![false; lines.len()];
    let mut any_dropped = false;

    // Partition top-level function spans in O(N).
    let mut spans: Vec<(String, usize, usize)> = Vec::new();
    let mut cur_span: Option<(String, usize)> = None;
    for (idx, line) in lines.iter().enumerate() {
        let cur_name = cur_span.as_ref().map(|(s, _)| s.as_str());
        if let LirItem::Label(lbl) = &line.item
            && !is_intra_fn_label(lbl, cur_name)
        {
            if let Some((prev_lbl, prev_start)) = cur_span.take() {
                spans.push((prev_lbl, prev_start, idx));
            }
            cur_span = Some((lbl.clone(), idx));
        }
    }
    if let Some((prev_lbl, prev_start)) = cur_span {
        spans.push((prev_lbl, prev_start, lines.len()));
    }

    for (fn_lbl, start, end) in spans {
        let Some(&isr_fn_idx) = isr_syms.get(&fn_lbl) else {
            continue;
        };

        // 1. Match the exact 6-push prologue sequence right after the ISR entry label.
        let mut cursor = start + 1;
        let mut pro_idx = [0usize; 6];
        let mut pro_ok = true;
        for (slot, &want_reg) in PRO_REGS.iter().enumerate() {
            while cursor < end && is_trivia(&lines[cursor]) {
                cursor += 1;
            }
            if cursor < end
                && matches!(lines[cursor].item, LirItem::Inst(LirInst::Push(r)) if r == want_reg)
            {
                pro_idx[slot] = cursor;
                cursor += 1;
            } else {
                pro_ok = false;
                break;
            }
        }
        if !pro_ok {
            continue;
        }

        // Collect all intra-function labels and skip lines belonging to prologue/epilogue frames
        // (including IsrFramePlan's balanced shadow-save `ex af, af'; push af; ex af, af'` and
        // `exx; push ...; exx` wrappers so they don't look like opaque main-bank clobbers).
        let mut local_labels: HashSet<&str> = HashSet::new();
        local_labels.insert(&fn_lbl);
        for line in &lines[start + 1..end] {
            if let LirItem::Label(lbl) = &line.item {
                local_labels.insert(lbl.as_str());
            }
        }

        let mut frame_line = vec![false; end - start];
        for &pi in &pro_idx {
            frame_line[pi - start] = true;
        }

        // Skip optional prologue shadow-AF wrapper: `ex af, af'; push af; ex af, af'`.
        let next_non_trivia = |mut p: usize| {
            while p < end && is_trivia(&lines[p]) {
                p += 1;
            }
            p
        };
        let p0 = next_non_trivia(cursor);
        if p0 < end && matches!(lines[p0].item, LirItem::Inst(LirInst::ExAf)) {
            let p1 = next_non_trivia(p0 + 1);
            let p2 = next_non_trivia(p1 + 1);
            if p1 < end
                && p2 < end
                && matches!(lines[p1].item, LirItem::Inst(LirInst::Push(Reg16::AF)))
                && matches!(lines[p2].item, LirItem::Inst(LirInst::ExAf))
            {
                frame_line[p0 - start] = true;
                frame_line[p1 - start] = true;
                frame_line[p2 - start] = true;
                cursor = p2 + 1;
            }
        }
        // Skip optional prologue shadow-GPR wrapper: `exx; push (bc|de|hl)+; exx`.
        let g0 = next_non_trivia(cursor);
        if g0 < end && matches!(lines[g0].item, LirItem::Inst(LirInst::Exx)) {
            let mut gp = next_non_trivia(g0 + 1);
            let mut sh_pushes = Vec::new();
            while gp < end
                && matches!(
                    lines[gp].item,
                    LirItem::Inst(LirInst::Push(Reg16::BC | Reg16::DE | Reg16::HL))
                )
            {
                sh_pushes.push(gp);
                gp = next_non_trivia(gp + 1);
            }
            if !sh_pushes.is_empty()
                && gp < end
                && matches!(lines[gp].item, LirItem::Inst(LirInst::Exx))
            {
                frame_line[g0 - start] = true;
                for sp in sh_pushes {
                    frame_line[sp - start] = true;
                }
                frame_line[gp - start] = true;
            }
        }

        // 2. Match every `reti` epilogue in the function (exact reverse 6-pop sequence).
        let mut epi_pops: Vec<[usize; 6]> = Vec::new();
        let mut epi_ok = true;
        let prev_non_trivia = |mut p: usize| -> Option<usize> {
            while p > start {
                p -= 1;
                if !is_trivia(&lines[p]) {
                    return Some(p);
                }
            }
            None
        };

        for idx in start + 1..end {
            match &lines[idx].item {
                LirItem::Inst(LirInst::Ret(None) | LirInst::Retn) => {
                    epi_ok = false;
                    break;
                }
                LirItem::Inst(LirInst::Reti) => {
                    frame_line[idx - start] = true;
                    let mut p = idx;
                    if let Some(prev) = prev_non_trivia(p)
                        && matches!(lines[prev].item, LirItem::Inst(LirInst::Ei))
                    {
                        frame_line[prev - start] = true;
                        p = prev;
                    }
                    let mut pops = [0usize; 6];
                    for (slot, &want_reg) in EPI_REGS.iter().enumerate().rev() {
                        // Scan backwards from `pop af` (slot 5) up to `pop iy` (slot 0).
                        let Some(prev) = prev_non_trivia(p) else {
                            epi_ok = false;
                            break;
                        };
                        if matches!(lines[prev].item, LirItem::Inst(LirInst::Pop(r)) if r == want_reg)
                        {
                            pops[slot] = prev;
                            frame_line[prev - start] = true;
                            p = prev;
                        } else {
                            epi_ok = false;
                            break;
                        }
                    }
                    if !epi_ok {
                        break;
                    }
                    // Skip optional epilogue shadow-AF restore: `ex af, af'; pop af; ex af, af'`.
                    if let Some(a2) = prev_non_trivia(p)
                        && matches!(lines[a2].item, LirItem::Inst(LirInst::ExAf))
                        && let Some(a1) = prev_non_trivia(a2)
                        && matches!(lines[a1].item, LirItem::Inst(LirInst::Pop(Reg16::AF)))
                        && let Some(a0) = prev_non_trivia(a1)
                        && matches!(lines[a0].item, LirItem::Inst(LirInst::ExAf))
                    {
                        frame_line[a2 - start] = true;
                        frame_line[a1 - start] = true;
                        frame_line[a0 - start] = true;
                        p = a0;
                    }
                    // Skip optional epilogue shadow-GPR restore: `exx; pop (hl|de|bc)+; exx`.
                    if let Some(g2) = prev_non_trivia(p)
                        && matches!(lines[g2].item, LirItem::Inst(LirInst::Exx))
                    {
                        let mut gp = g2;
                        let mut sh_pops = Vec::new();
                        while let Some(prev) = prev_non_trivia(gp) {
                            if matches!(
                                lines[prev].item,
                                LirItem::Inst(LirInst::Pop(Reg16::BC | Reg16::DE | Reg16::HL))
                            ) {
                                sh_pops.push(prev);
                                gp = prev;
                            } else {
                                break;
                            }
                        }
                        if !sh_pops.is_empty()
                            && let Some(g0) = prev_non_trivia(gp)
                            && matches!(lines[g0].item, LirItem::Inst(LirInst::Exx))
                        {
                            frame_line[g2 - start] = true;
                            for sp in sh_pops {
                                frame_line[sp - start] = true;
                            }
                            frame_line[g0 - start] = true;
                        }
                    }
                    epi_pops.push(pops);
                }
                _ => {}
            }
        }
        if !epi_ok || epi_pops.is_empty() {
            continue;
        }

        // 3. Scan every non-frame LIR instruction in the post-peephole ISR body via exact
        //    `LirInst::effects()` + whole-program callee clobber summaries. (Do NOT pre-seed from
        //    pre-codegen `fn_clobbers[isr_fn_idx]`, which conservatively marks e.g. `DE` for 16-bit
        //    `+ 1` before codegen lowers it to `inc hl`; only consult `isr_ipra` for `IX`/`IY`
        //    inside explicit `AsmBegin` blocks where `annotations.clobbers` only tracks `Reg8`.)
        let isr_ipra = analysis
            .fn_clobbers
            .get(isr_fn_idx)
            .copied()
            .unwrap_or(RegMask::ALL);
        let mut need = [false; 6];
        let mut sp_sensitive = false;
        let mut in_asm = false;
        let mut asm_clobbers_known = false;

        for idx in start + 1..end {
            if frame_line[idx - start] {
                continue;
            }
            let line = &lines[idx];
            match &line.item {
                LirItem::Region(LirRegion::AsmBegin) => {
                    in_asm = true;
                    need[4] |= isr_ipra.intersects(RegMask::IX);
                    need[5] |= isr_ipra.intersects(RegMask::IY);
                    if let Some(regs) = &line.annotations.clobbers {
                        asm_clobbers_known = true;
                        if !regs.is_empty() {
                            need[0] = true;
                        }
                        for &r in regs {
                            match r {
                                Reg8::A => need[0] = true,
                                Reg8::B | Reg8::C => need[1] = true,
                                Reg8::D | Reg8::E => need[2] = true,
                                Reg8::H | Reg8::L => need[3] = true,
                            }
                        }
                    } else {
                        asm_clobbers_known = false;
                        need = [true; 6];
                    }
                }
                LirItem::Region(LirRegion::AsmEnd) => {
                    in_asm = false;
                    asm_clobbers_known = false;
                }
                LirItem::Inst(inst) => {
                    if in_asm && asm_clobbers_known {
                        // Explicit `clobbers(...)` already merged into `isr_ipra` (for IX/IY/shadow)
                        // and `AsmBegin` (for A/B/C/D/E/H/L); conservatively preserve flags (`AF`)
                        // if any instruction inside the asm block modifies flags.
                        let eff = inst.effects();
                        if eff.flags_written != FlagSet::NONE || eff.is_reg_opaque() {
                            need[0] = true;
                        }
                        if matches!(
                            inst,
                            LirInst::Add16 { src: Reg16::SP, .. }
                                | LirInst::LdSp(_)
                                | LirInst::ExSpHl
                                | LirInst::ExSpIndex(_)
                        ) {
                            sp_sensitive = true;
                            break;
                        }
                        continue;
                    }
                    match inst {
                        LirInst::Call { target, .. } => {
                            need[0] = true; // Any call may clobber F flags.
                            if let Some(&cm) = sym_clobbers.get(target.as_str()) {
                                need[1] |= cm.intersects(RegMask::BC);
                                need[2] |= cm.intersects(RegMask::DE);
                                need[3] |= cm.intersects(RegMask::HL);
                                need[4] |= cm.intersects(RegMask::IX);
                                need[5] |= cm.intersects(RegMask::IY);
                            } else {
                                need = [true; 6];
                            }
                        }
                        LirInst::Jp { target, .. } | LirInst::Jr { target, .. }
                            if !local_labels.contains(target.as_str()) =>
                        {
                            need = [true; 6];
                        }
                        LirInst::JpInd(_) | LirInst::Raw(_) => {
                            need = [true; 6];
                        }
                        LirInst::Add16 { src: Reg16::SP, .. }
                        | LirInst::LdSp(_)
                        | LirInst::ExSpHl
                        | LirInst::ExSpIndex(_) => {
                            sp_sensitive = true;
                            break;
                        }
                        _ => {
                            let eff = inst.effects();
                            if eff.is_reg_opaque() {
                                need = [true; 6];
                            } else {
                                if eff.writes.intersects(RegSet::r16(Reg16::AF))
                                    || eff.flags_written != FlagSet::NONE
                                {
                                    need[0] = true;
                                }
                                if eff.writes.intersects(RegSet::r16(Reg16::BC)) {
                                    need[1] = true;
                                }
                                if eff.writes.intersects(RegSet::r16(Reg16::DE)) {
                                    need[2] = true;
                                }
                                if eff.writes.intersects(RegSet::r16(Reg16::HL)) {
                                    need[3] = true;
                                }
                                if eff.writes.intersects(RegSet::r16(Reg16::IX)) {
                                    need[4] = true;
                                }
                                if eff.writes.intersects(RegSet::r16(Reg16::IY)) {
                                    need[5] = true;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if sp_sensitive {
            continue;
        }

        // 4. Drop matching prologue `push R` and every epilogue `pop R` for untouched pairs.
        //    `PRO_REGS` is `[AF, BC, DE, HL, IX, IY]`; `EPI_REGS` is `[IY, IX, HL, DE, BC, AF]`
        //    so `PRO_REGS[k] == EPI_REGS[5 - k]`.
        for (k, &needed) in need.iter().enumerate() {
            if !needed {
                drop_line[pro_idx[k]] = true;
                for pops in &epi_pops {
                    drop_line[pops[5 - k]] = true;
                }
                any_dropped = true;
            }
        }
    }

    if !any_dropped {
        return LirEmission::from_lines(lines);
    }
    let filtered = lines
        .into_iter()
        .enumerate()
        .filter_map(|(i, l)| (!drop_line[i]).then_some(l))
        .collect();
    LirEmission::from_lines(filtered)
}
