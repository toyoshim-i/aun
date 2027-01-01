//! CFG rewrites on typed LIR, retaining untouched spelling for listing adapters.
use super::*;

fn is_trivia(line: &LirLine) -> bool {
    matches!(
        line.item,
        LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_)
    )
}

fn compute_in_asm(lines: &[LirLine]) -> Vec<bool> {
    let mut in_asm = vec![false; lines.len()];
    let mut depth = 0usize;
    for (i, line) in lines.iter().enumerate() {
        match line.item {
            LirItem::Region(LirRegion::AsmBegin) => {
                depth += 1;
                in_asm[i] = true;
            }
            LirItem::Region(LirRegion::AsmEnd) => {
                in_asm[i] = true;
                depth = depth.saturating_sub(1);
            }
            _ => {
                in_asm[i] = depth > 0;
            }
        }
    }
    in_asm
}

fn is_unconditional_terminator(line: &LirLine) -> bool {
    if line.is_legacy_directive() {
        return true;
    }
    match &line.item {
        LirItem::Inst(inst) => matches!(
            inst.effects().flow,
            ControlFlow::Branch {
                conditional: false,
                ..
            } | ControlFlow::Indirect { .. }
                | ControlFlow::Return { conditional: false }
                | ControlFlow::Halt
        ),
        _ => false,
    }
}

fn is_bb_or_tail_label(lbl: &str) -> bool {
    is_bb_label(lbl)
        || lbl
            .rsplit_once("_tail")
            .is_some_and(|(_, d)| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

/// Each threaded reference costs one byte against the three-byte jump it makes unreachable.
const MAX_TAIL_JUMP_REFS: usize = 3;

/// Retargets `jp`/`jr` branches aimed at jump-only `_bb`/`_tail` trampolines directly to the
/// trampoline target, widening threaded `jr` to `jp` so `relax_jp_to_jr` can safely re-shorten
/// it if within displacement range (#676). Branches to a block that only tail-jumps out of the
/// function (`jr z, L; .. L: jp f`) become `jp z, f`, which leaves `L` unreachable.
pub(super) fn thread_empty_jumps(lines: &[LirLine]) -> (Vec<LirLine>, bool) {
    let in_asm = compute_in_asm(lines);
    let mut redirect = HashMap::new();
    let mut tail_jumps: HashMap<String, usize> = HashMap::new();
    let mut refs: HashMap<String, usize> = HashMap::new();
    for line in lines {
        match &line.item {
            LirItem::Inst(inst) => {
                if let Some(sym) = match inst.effects().flow {
                    ControlFlow::Branch { target, .. } | ControlFlow::Call { target, .. } => {
                        Some(target.to_string())
                    }
                    _ => None,
                } {
                    *refs.entry(sym).or_default() += 1;
                }
            }
            // A table entry keeps the trampoline alive, so threading would only add bytes.
            LirItem::DataWords(words) => {
                for w in words {
                    refs.insert(w.format_zilog(), usize::MAX / 2);
                }
            }
            _ => {}
        }
    }
    for (i, line) in lines.iter().enumerate() {
        if in_asm[i] {
            continue;
        }
        let LirItem::Label(label) = &line.item else {
            continue;
        };
        if !is_bb_or_tail_label(label) {
            continue;
        }
        let mut k = i + 1;
        while k < lines.len()
            && !in_asm[k]
            && (is_trivia(&lines[k]) || matches!(lines[k].item, LirItem::Label(_)))
        {
            k += 1;
        }
        if k < lines.len()
            && !in_asm[k]
            && let LirLine {
                item:
                    LirItem::Inst(
                        LirInst::Jp { cond: None, target } | LirInst::Jr { cond: None, target },
                    ),
                ..
            } = &lines[k]
            && target != label
        {
            if is_bb_or_tail_label(target) {
                redirect.insert(label.clone(), target.clone());
            } else if is_bb_label(label)
                && (1..=MAX_TAIL_JUMP_REFS).contains(&refs.get(label).copied().unwrap_or(0))
                && lines[..i]
                    .iter()
                    .rev()
                    .find(|l| !is_trivia(l))
                    .is_some_and(is_unconditional_terminator)
            {
                tail_jumps.insert(label.clone(), k);
            }
        }
    }
    let mut changed = false;
    let out = lines
        .iter()
        .enumerate()
        .map(|(i, line)| {
            if !in_asm[i]
                && let LirItem::Inst(LirInst::Jp { cond, target } | LirInst::Jr { cond, target }) =
                    &line.item
                && let Some(new_target) = redirect.get(target)
                && redirect.get(new_target) != Some(target)
            {
                changed = true;
                return line.rewrite_instruction(LirInst::Jp {
                    cond: *cond,
                    target: new_target.clone(),
                });
            }
            if !in_asm[i]
                && let LirItem::Inst(LirInst::Jp { cond, target } | LirInst::Jr { cond, target }) =
                    &line.item
                && let Some(&k) = tail_jumps.get(target)
                && let LirItem::Inst(LirInst::Jp { target, .. } | LirInst::Jr { target, .. }) =
                    &lines[k].item
            {
                changed = true;
                return lines[k].rewrite_instruction(LirInst::Jp {
                    cond: *cond,
                    target: target.clone(),
                });
            }
            line.clone()
        })
        .collect();
    (out, changed)
}

pub(super) fn rewrite_cond_returns(lines: &[LirLine]) -> (Vec<LirLine>, bool) {
    let mut pure_ret_labels: HashMap<&String, Option<Vec<crate::lir::Reg8>>> = HashMap::new();
    for (i, line) in lines.iter().enumerate() {
        let LirItem::Label(label) = &line.item else {
            continue;
        };
        if !is_bb_label(label) && !label.contains("_sat16_") {
            continue;
        }
        let mut k = i + 1;
        while k < lines.len() && is_trivia(&lines[k]) {
            k += 1;
        }
        if let Some(ret_line) = lines.get(k)
            && matches!(ret_line.item, LirItem::Inst(LirInst::Ret(None)))
        {
            pure_ret_labels.insert(label, ret_line.annotations.live.clone());
        }
    }
    let mut changed = false;
    let rewritten: Vec<LirLine> = lines
        .iter()
        .map(|line| {
            if let LirItem::Inst(LirInst::Jp { cond, target } | LirInst::Jr { cond, target }) =
                &line.item
                && let Some(live) = pure_ret_labels.get(target)
            {
                changed = true;
                return line.rewrite_instruction_with_live(LirInst::Ret(*cond), live.clone());
            }
            line.clone()
        })
        .collect();
    // Fold branch-over-ret: `jr/jp cc, next; ret; next:` -> `ret !cc; next:` (-2/-3 B).
    let mut out = Vec::with_capacity(rewritten.len());
    let mut i = 0;
    while i < rewritten.len() {
        if let Some((_, Some(cond), target)) = direct_branch(&rewritten[i].item)
            && let Some(j) = next_non_trivia(&rewritten, i + 1)
            && matches!(rewritten[j].item, LirItem::Inst(LirInst::Ret(None)))
            && let Some(k) = next_non_trivia(&rewritten, j + 1)
            && let LirItem::Label(label) = &rewritten[k].item
            && label == target
        {
            out.push(rewritten[i].rewrite_instruction_with_live(
                LirInst::Ret(Some(cond.inverted())),
                rewritten[j].annotations.live.clone(),
            ));
            out.extend_from_slice(&rewritten[i + 1..j]);
            changed = true;
            i = j + 1;
            continue;
        }
        out.push(rewritten[i].clone());
        i += 1;
    }
    (out, changed)
}

pub(super) fn remove_unreachable_bb_blocks(lines: &[LirLine]) -> (Vec<LirLine>, bool) {
    let mut referenced = HashSet::new();
    for line in lines {
        match &line.item {
            LirItem::Inst(inst) => match inst.effects().flow {
                ControlFlow::Branch { target, .. } | ControlFlow::Call { target, .. } => {
                    referenced.insert(target.to_string());
                }
                _ => {}
            },
            LirItem::DataWords(words) => {
                referenced.extend(words.iter().map(crate::lir::SymExpr::format_zilog));
            }
            _ => {}
        }
    }
    let mut drop = vec![false; lines.len()];
    let mut changed = false;
    let mut i = 0;
    while i < lines.len() {
        if let LirItem::Label(label) = &lines[i].item
            && is_bb_label(label)
            && !referenced.contains(label)
        {
            let previous = lines[..i].iter().rev().find(|line| !is_trivia(line));
            if previous.is_some_and(is_unconditional_terminator) {
                drop[i] = true;
                changed = true;
                let mut k = i + 1;
                while k < lines.len()
                    && !matches!(lines[k].item, LirItem::Label(_))
                    && !lines[k].is_legacy_directive()
                {
                    drop[k] = true;
                    k += 1;
                }
                i = k;
                continue;
            }
        }
        i += 1;
    }
    let out = lines
        .iter()
        .enumerate()
        .filter(|(i, _)| !drop[*i])
        .map(|(_, line)| line.clone())
        .collect();
    (out, changed)
}

// Label stripping must retain address-taken and opaque-assembly references,
// unlike unreachable-block removal's historical control/table-only policy.
fn record_tokens(text: &str, referenced: &mut HashSet<String>) {
    for token in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        if !token.is_empty() {
            referenced.insert(token.to_string());
        }
    }
}

fn record_expression(expr: &crate::lir::SymExpr, referenced: &mut HashSet<String>) {
    match expr {
        crate::lir::SymExpr::Sym(symbol) | crate::lir::SymExpr::SymOffset(symbol, _) => {
            record_tokens(symbol, referenced);
        }
        crate::lir::SymExpr::Addr(_) => {}
    }
}

fn referenced_symbols(lines: &[LirLine]) -> HashSet<String> {
    let mut referenced = HashSet::new();
    for line in lines {
        match &line.item {
            LirItem::Inst(LirInst::Raw(code)) => record_tokens(code, &mut referenced),
            LirItem::Inst(inst) => {
                let effects = inst.effects();
                match effects.flow {
                    ControlFlow::Branch { target, .. } | ControlFlow::Call { target, .. } => {
                        record_tokens(target, &mut referenced);
                    }
                    _ => {}
                }
                for access in effects.memory.into_iter().flatten() {
                    if let crate::lir::MemoryAddress::Fixed(expr) = access.address {
                        record_expression(expr, &mut referenced);
                    }
                }
                if let LirInst::Ld16Imm { val, .. } = inst {
                    record_expression(val, &mut referenced);
                }
            }
            LirItem::DataWords(words) => {
                for word in words {
                    record_expression(word, &mut referenced);
                }
            }
            LirItem::Equ(name, _) => record_tokens(name, &mut referenced),
            _ => {}
        }
    }
    referenced
}

fn next_non_trivia(lines: &[LirLine], mut i: usize) -> Option<usize> {
    while i < lines.len() && is_trivia(&lines[i]) {
        i += 1;
    }
    (i < lines.len()).then_some(i)
}

fn direct_branch(item: &LirItem) -> Option<(bool, Option<crate::lir::Cond>, &str)> {
    match item {
        LirItem::Inst(LirInst::Jp { cond, target }) => Some((false, *cond, target)),
        LirItem::Inst(LirInst::Jr { cond, target }) => Some((true, *cond, target)),
        _ => None,
    }
}

/// Preserve fallthrough code while dropping unreferenced BB labels, then fold
/// branch-over-jump pairs. A result stays short only when both input edges were
/// short and its condition is encodable by JR.
pub(super) fn strip_unreferenced_bb_labels_and_invert_branches(
    lines: &[LirLine],
) -> (Vec<LirLine>, bool) {
    let referenced = referenced_symbols(lines);
    let mut changed = false;
    let kept: Vec<LirLine> = lines
        .iter()
        .filter(|line| {
            if let LirItem::Label(label) = &line.item
                && is_bb_label(label)
                && !referenced.contains(label)
            {
                changed = true;
                return false;
            }
            true
        })
        .cloned()
        .collect();
    let in_asm = compute_in_asm(&kept);
    let mut out = Vec::with_capacity(kept.len());
    let mut i = 0;
    while i < kept.len() {
        // #569: Drop unconditional `jr/jp L` when `L` appears among consecutive labels
        // (and trivia/comments) immediately before the next instruction or directive.
        if !in_asm[i]
            && let Some((_, None, target)) = direct_branch(&kept[i].item)
        {
            let mut k = i + 1;
            let mut is_fallthrough = false;
            while k < kept.len() && !in_asm[k] {
                if is_trivia(&kept[k]) {
                    k += 1;
                    continue;
                }
                if let LirItem::Label(label) = &kept[k].item {
                    if label == target {
                        is_fallthrough = true;
                        break;
                    }
                    k += 1;
                    continue;
                }
                break;
            }
            if is_fallthrough {
                changed = true;
                i += 1;
                continue;
            }
        }
        if let Some((short1, Some(cond), target1)) = direct_branch(&kept[i].item)
            && (!short1 || cond.is_jr_compatible())
            && let Some(j) = next_non_trivia(&kept, i + 1)
            && let Some((short2, None, target2)) = direct_branch(&kept[j].item)
            && target1 != target2
            && let Some(k) = next_non_trivia(&kept, j + 1)
            && let LirItem::Label(label) = &kept[k].item
            && label == target1
        {
            let cond = Some(cond.inverted());
            let target = target2.to_string();
            let inst = if short1 && short2 {
                LirInst::Jr { cond, target }
            } else {
                LirInst::Jp { cond, target }
            };
            out.push(kept[i].rewrite_instruction(inst));
            out.extend_from_slice(&kept[i + 1..j]);
            changed = true;
            i = j + 1;
            continue;
        }
        out.push(kept[i].clone());
        i += 1;
    }
    (out, changed)
}

fn is_merge_terminator(inst: &LirInst) -> bool {
    matches!(
        inst,
        LirInst::Ret(None)
            | LirInst::Jp { cond: None, .. }
            | LirInst::Jr { cond: None, .. }
            | LirInst::JpInd(_)
    )
}

fn insts_merge_eq(a: &LirInst, b: &LirInst) -> bool {
    if a == b {
        return true;
    }
    match (a, b) {
        (
            LirInst::Jp {
                cond: None,
                target: t1,
            },
            LirInst::Jr {
                cond: None,
                target: t2,
            },
        )
        | (
            LirInst::Jr {
                cond: None,
                target: t1,
            },
            LirInst::Jp {
                cond: None,
                target: t2,
            },
        ) => t1 == t2,
        _ => false,
    }
}

fn fn_prefix_from_label(label: &str) -> Option<String> {
    if !is_bb_label(label) {
        return None;
    }
    label
        .rsplit_once("_bb")
        .or_else(|| label.rsplit_once("_tail"))
        .map(|(p, _)| p.to_string())
}

fn normalize_self_loop_inst(inst: &LirInst, self_label: &str) -> LirInst {
    match inst {
        LirInst::Jp { cond, target } if target == self_label => LirInst::Jp {
            cond: *cond,
            target: "__SELF__".to_string(),
        },
        LirInst::Jr { cond, target } if target == self_label => LirInst::Jr {
            cond: *cond,
            target: "__SELF__".to_string(),
        },
        LirInst::Djnz(target) if target == self_label => LirInst::Djnz("__SELF__".to_string()),
        _ => inst.clone(),
    }
}

pub(super) fn deduplicate_identical_blocks(lines: &[LirLine]) -> (Vec<LirLine>, bool) {
    struct Block {
        prefix: String,
        label: String,
        start: usize,
        end: usize,
        norm_body: Vec<LirInst>,
        body_len: usize,
        has_fallthrough: bool,
    }
    let in_asm = compute_in_asm(lines);
    let mut blocks: Vec<Block> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        if !in_asm[i]
            && let LirItem::Label(label) = &lines[i].item
            && is_bb_label(label)
            && let Some((prefix, _)) = label.rsplit_once("_bb")
        {
            let previous = lines[..i].iter().rev().find(|line| !is_trivia(line));
            let mut k = i + 1;
            let mut body = Vec::new();
            let mut hit_asm = false;
            while k < lines.len()
                && !matches!(lines[k].item, LirItem::Label(_))
                && !lines[k].is_legacy_directive()
            {
                if in_asm[k] {
                    hit_asm = true;
                    break;
                }
                if let LirItem::Inst(inst) = &lines[k].item {
                    body.push(inst.clone());
                }
                k += 1;
            }
            if !hit_asm
                && body.last().is_some_and(is_merge_terminator)
                && !body.iter().any(|inst| matches!(inst, LirInst::Raw(_)))
            {
                let norm_body = body
                    .iter()
                    .map(|inst| normalize_self_loop_inst(inst, label))
                    .collect();
                blocks.push(Block {
                    prefix: prefix.to_string(),
                    label: label.clone(),
                    start: i,
                    end: k,
                    norm_body,
                    body_len: body.len(),
                    has_fallthrough: !previous.is_some_and(is_unconditional_terminator),
                });
            }
            i = k;
        } else {
            i += 1;
        }
    }
    // Collect labels targeted by `jr`/`djnz` from *outside* the label's own block, or by data words.
    let mut ext_pinned: HashSet<String> = HashSet::new();
    let mut block_for_line: Vec<Option<&str>> = vec![None; lines.len()];
    for b in &blocks {
        for slot in &mut block_for_line[b.start..b.end] {
            *slot = Some(b.label.as_str());
        }
    }
    for (idx, line) in lines.iter().enumerate() {
        match &line.item {
            LirItem::Inst(LirInst::Jr { target, .. } | LirInst::Djnz(target)) => {
                if block_for_line[idx] != Some(target.as_str()) {
                    ext_pinned.insert(target.clone());
                }
            }
            LirItem::DataWords(words) => {
                ext_pinned.extend(words.iter().map(crate::lir::SymExpr::format_zilog));
            }
            _ => {}
        }
    }
    let mut canonical: Vec<usize> = Vec::new();
    let mut redirect = HashMap::new();
    let mut drop = vec![false; lines.len()];
    let mut replace_with_jp: HashMap<usize, String> = HashMap::new();
    for (i, block) in blocks.iter().enumerate() {
        if let Some(&c) = canonical
            .iter()
            .find(|&&c| blocks[c].prefix == block.prefix && blocks[c].norm_body == block.norm_body)
            && block.label != blocks[c].label
        {
            let target_lbl = blocks[c].label.clone();
            if !block.has_fallthrough && !ext_pinned.contains(&block.label) {
                redirect.insert(block.label.clone(), target_lbl);
                drop[block.start..block.end].fill(true);
            } else if block.body_len >= 3 && !ext_pinned.contains(&block.label) {
                // #427.2: identical fallthrough tail block/loop (e.g. `djnz` carry loop):
                // replace body with `jp <canonical>` (relaxed to 2-byte `jr` when in range).
                redirect.insert(block.label.clone(), target_lbl.clone());
                replace_with_jp.insert(block.start, target_lbl);
                drop[(block.start + 1)..block.end].fill(true);
            } else {
                canonical.push(i);
            }
        } else {
            canonical.push(i);
        }
    }
    let changed = !redirect.is_empty() || !replace_with_jp.is_empty();
    let out = lines
        .iter()
        .enumerate()
        .filter(|(i, _)| !drop[*i])
        .map(|(i, line)| {
            if let Some(target) = replace_with_jp.get(&i) {
                LirLine::from(LirInst::Jp {
                    cond: None,
                    target: target.clone(),
                })
            } else if let LirItem::Inst(LirInst::Jp { cond, target }) = &line.item
                && let Some(target) = redirect.get(target)
            {
                line.rewrite_instruction(LirInst::Jp {
                    cond: *cond,
                    target: target.clone(),
                })
            } else {
                line.clone()
            }
        })
        .collect();
    (out, changed)
}

/// Deduplicates identical multi-block self-contained tail regions (e.g. `#427.2` identical
/// carry-propagation loops `bb33` / `bb11` ending in `pop ix; ret` that contain internal
/// forward/backward branches to region-private labels).
pub(super) fn deduplicate_identical_tail_regions(lines: &[LirLine]) -> (Vec<LirLine>, bool) {
    #[derive(Clone, PartialEq, Eq)]
    enum NormEntry {
        Label(usize),
        Inst(LirInst),
    }
    struct Region {
        prefix: String,
        entry: String,
        start: usize,
        end: usize, // exclusive
        norm: Vec<NormEntry>,
        inst_count: usize,
        has_fallthrough: bool,
    }
    // Collect all references to every label with the line indices referencing it.
    let mut label_refs: HashMap<String, Vec<usize>> = HashMap::new();
    let mut data_pinned: HashSet<String> = HashSet::new();
    for (idx, line) in lines.iter().enumerate() {
        match &line.item {
            LirItem::Inst(
                LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target),
            ) => {
                label_refs.entry(target.clone()).or_default().push(idx);
            }
            LirItem::DataWords(words) => {
                data_pinned.extend(words.iter().map(crate::lir::SymExpr::format_zilog));
            }
            _ => {}
        }
    }
    let in_asm = compute_in_asm(lines);
    let mut regions: Vec<Region> = Vec::new();
    for start in 0..lines.len() {
        if in_asm[start] {
            continue;
        }
        let LirItem::Label(entry) = &lines[start].item else {
            continue;
        };
        if !is_bb_label(entry) {
            continue;
        }
        let Some((prefix, _)) = entry.rsplit_once("_bb") else {
            continue;
        };
        let previous = lines[..start].iter().rev().find(|line| !is_trivia(line));
        let mut labels: Vec<String> = vec![entry.clone()];
        let mut k = start + 1;
        let mut inst_count = 0usize;
        let mut ended_ret = false;
        while k < lines.len() && inst_count <= 32 && labels.len() <= 5 {
            if lines[k].is_legacy_directive() || in_asm[k] {
                break;
            }
            match &lines[k].item {
                LirItem::Label(lbl) => {
                    if !lbl.starts_with(prefix) || lbl == prefix {
                        break;
                    }
                    labels.push(lbl.clone());
                }
                LirItem::Inst(LirInst::Raw(_)) => break,
                LirItem::Inst(inst) => {
                    inst_count += 1;
                    if matches!(inst, LirInst::Ret(None)) {
                        k += 1;
                        ended_ret = true;
                        break;
                    }
                    if matches!(
                        inst,
                        LirInst::Reti
                            | LirInst::Retn
                            | LirInst::Halt
                            | LirInst::Jp { cond: None, .. }
                    ) {
                        break;
                    }
                }
                _ => {}
            }
            k += 1;
        }
        // Only handle multi-block regions here (1-block regions are handled by `deduplicate_identical_blocks`).
        if !ended_ret || labels.len() < 2 || inst_count < 3 {
            continue;
        }
        let end = k;
        // Every non-entry internal label must ONLY be referenced from inside `start..end`.
        let internal_ok = labels[1..].iter().all(|lbl| {
            !data_pinned.contains(lbl)
                && label_refs
                    .get(lbl)
                    .is_none_or(|refs| refs.iter().all(|&r| r >= start && r < end))
        });
        if !internal_ok {
            continue;
        }
        let lbl_map: HashMap<&str, usize> = labels
            .iter()
            .enumerate()
            .map(|(idx, s)| (s.as_str(), idx))
            .collect();
        let mut norm = Vec::new();
        for line in &lines[start..end] {
            match &line.item {
                LirItem::Label(lbl) => {
                    if let Some(&id) = lbl_map.get(lbl.as_str()) {
                        norm.push(NormEntry::Label(id));
                    }
                }
                LirItem::Inst(inst) => {
                    let mapped = match inst {
                        LirInst::Jp { cond, target } => {
                            if let Some(&id) = lbl_map.get(target.as_str()) {
                                LirInst::Jp {
                                    cond: *cond,
                                    target: format!("__L{id}__"),
                                }
                            } else {
                                inst.clone()
                            }
                        }
                        LirInst::Jr { cond, target } => {
                            if let Some(&id) = lbl_map.get(target.as_str()) {
                                LirInst::Jr {
                                    cond: *cond,
                                    target: format!("__L{id}__"),
                                }
                            } else {
                                inst.clone()
                            }
                        }
                        LirInst::Djnz(target) => {
                            if let Some(&id) = lbl_map.get(target.as_str()) {
                                LirInst::Djnz(format!("__L{id}__"))
                            } else {
                                inst.clone()
                            }
                        }
                        _ => inst.clone(),
                    };
                    norm.push(NormEntry::Inst(mapped));
                }
                _ => {}
            }
        }
        regions.push(Region {
            prefix: prefix.to_string(),
            entry: entry.clone(),
            start,
            end,
            norm,
            inst_count,
            has_fallthrough: !previous.is_some_and(is_unconditional_terminator),
        });
    }
    let mut canonical: Vec<usize> = Vec::new();
    let mut redirect: HashMap<String, String> = HashMap::new();
    let mut drop = vec![false; lines.len()];
    let mut replace_with_jp: HashMap<usize, String> = HashMap::new();
    for (i, reg) in regions.iter().enumerate() {
        // Skip if already dropped as part of an earlier region.
        if drop[reg.start] {
            continue;
        }
        if let Some(&c) = canonical.iter().find(|&&c| {
            regions[c].prefix == reg.prefix
                && regions[c].norm == reg.norm
                && regions[c].end <= reg.start
        }) && reg.entry != regions[c].entry
        {
            let target_lbl = regions[c].entry.clone();
            let ext_jr_pinned = data_pinned.contains(&reg.entry)
                || label_refs.get(&reg.entry).is_some_and(|refs| {
                    refs.iter().any(|&r| {
                        (r < reg.start || r >= reg.end)
                            && matches!(
                                lines[r].item,
                                LirItem::Inst(LirInst::Jr { .. } | LirInst::Djnz(_))
                            )
                    })
                });
            if !reg.has_fallthrough && !ext_jr_pinned {
                redirect.insert(reg.entry.clone(), target_lbl);
                drop[reg.start..reg.end].fill(true);
            } else if reg.inst_count >= 3 && !ext_jr_pinned {
                redirect.insert(reg.entry.clone(), target_lbl.clone());
                replace_with_jp.insert(reg.start, target_lbl);
                drop[(reg.start + 1)..reg.end].fill(true);
            } else if reg.inst_count >= 3 && ext_jr_pinned {
                // Keep `reg.entry:` label so external `jr` stays valid, emit `jp <canonical>` right after.
                replace_with_jp.insert(reg.start + 1, target_lbl);
                drop[(reg.start + 2)..reg.end].fill(true);
            } else {
                canonical.push(i);
            }
        } else {
            canonical.push(i);
        }
    }
    let changed = !redirect.is_empty() || !replace_with_jp.is_empty();
    let out = lines
        .iter()
        .enumerate()
        .filter(|(i, _)| !drop[*i])
        .map(|(i, line)| {
            if let Some(target) = replace_with_jp.get(&i) {
                LirLine::from(LirInst::Jp {
                    cond: None,
                    target: target.clone(),
                })
            } else if let LirItem::Inst(LirInst::Jp { cond, target }) = &line.item
                && let Some(target) = redirect.get(target)
            {
                line.rewrite_instruction(LirInst::Jp {
                    cond: *cond,
                    target: target.clone(),
                })
            } else {
                line.clone()
            }
        })
        .collect();
    (out, changed)
}

/// Computes per-line natural-loop membership across `lines` via intra-function CFG
/// Cooper-Harvey-Kennedy dominator analysis ($O(N)$), ignoring `AsmBegin..AsmEnd` regions.
fn compute_in_natural_loop(lines: &[LirLine]) -> Vec<bool> {
    let n = lines.len();
    let mut in_loop = vec![false; n];
    if n == 0 {
        return in_loop;
    }
    let in_asm = compute_in_asm(lines);
    let mut fn_spans: Vec<(usize, usize)> = Vec::new();
    let mut cur_s = 0usize;
    let mut cur_fn: Option<&str> = None;
    for (idx, line) in lines.iter().enumerate() {
        if in_asm[idx] {
            continue;
        }
        let is_split = if line.is_legacy_directive()
            || matches!(
                line.item,
                LirItem::Org(_)
                    | LirItem::Bndry(_)
                    | LirItem::Equ(..)
                    | LirItem::DataBytes(_)
                    | LirItem::DataWords(_)
            ) {
            true
        } else if let LirItem::Label(lbl) = &line.item {
            cur_fn.is_none() || !crate::peephole::is_intra_fn_label(lbl, cur_fn)
        } else {
            false
        };
        if is_split {
            if idx > cur_s {
                fn_spans.push((cur_s, idx));
            }
            cur_s = idx;
            cur_fn = match &line.item {
                LirItem::Label(lbl) => Some(lbl.as_str()),
                _ => None,
            };
        }
    }
    if cur_s < n {
        fn_spans.push((cur_s, n));
    }

    for (fs, fe) in fn_spans {
        if fe - fs < 2 {
            continue;
        }
        let mut bb_starts: Vec<usize> = Vec::new();
        let mut lbl_to_bb: HashMap<&str, usize> = HashMap::new();
        let mut prev_term = true;
        for (k, line) in lines[fs..fe].iter().enumerate() {
            let idx = fs + k;
            let is_lbl = !in_asm[idx] && matches!(line.item, LirItem::Label(_));
            if prev_term || is_lbl {
                bb_starts.push(idx);
            }
            if let LirItem::Label(l) = &line.item
                && !in_asm[idx]
            {
                lbl_to_bb.insert(l.as_str(), bb_starts.len() - 1);
            }
            prev_term = !in_asm[idx]
                && matches!(
                    &line.item,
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
        let nb = bb_starts.len();
        if nb == 0 {
            continue;
        }
        let mut succs = vec![Vec::<usize>::new(); nb];
        let mut preds = vec![Vec::<usize>::new(); nb];
        let mut has_branch = false;
        let mut add_edge = |u: usize, v: usize| {
            if !succs[u].contains(&v) {
                succs[u].push(v);
                preds[v].push(u);
            }
        };
        for b in 0..nb {
            let bs = bb_starts[b];
            let be = bb_starts.get(b + 1).copied().unwrap_or(fe);
            let mut falls = true;
            for idx in bs..be {
                if in_asm[idx] {
                    continue;
                }
                match &lines[idx].item {
                    LirItem::Inst(LirInst::Jp { cond, target } | LirInst::Jr { cond, target }) => {
                        if let Some(&t) = lbl_to_bb.get(target.as_str()) {
                            add_edge(b, t);
                            has_branch = true;
                        }
                        if cond.is_none() {
                            falls = false;
                        }
                    }
                    LirItem::Inst(LirInst::Djnz(target)) => {
                        if let Some(&t) = lbl_to_bb.get(target.as_str()) {
                            add_edge(b, t);
                            has_branch = true;
                        }
                    }
                    LirItem::Inst(
                        LirInst::Ret(None)
                        | LirInst::Reti
                        | LirInst::Retn
                        | LirInst::Halt
                        | LirInst::JpInd(_),
                    ) => {
                        falls = false;
                    }
                    _ => {}
                }
            }
            if falls && b + 1 < nb {
                add_edge(b, b + 1);
            }
        }
        if !has_branch {
            continue;
        }
        let mut vis = vec![false; nb];
        let mut post = Vec::with_capacity(nb);
        let mut stk = vec![(0usize, 0usize)];
        vis[0] = true;
        while let Some((u, si)) = stk.pop() {
            if si < succs[u].len() {
                stk.push((u, si + 1));
                let v = succs[u][si];
                if !vis[v] {
                    vis[v] = true;
                    stk.push((v, 0));
                }
            } else {
                post.push(u);
            }
        }
        post.reverse();
        let mut rpo_num = vec![usize::MAX; nb];
        for (p, &b) in post.iter().enumerate() {
            rpo_num[b] = p;
        }
        let mut idom: Vec<Option<usize>> = vec![None; nb];
        idom[0] = Some(0);
        let intersect = |mut b1: usize, mut b2: usize, idom: &[Option<usize>]| {
            while b1 != b2 {
                while rpo_num[b1] > rpo_num[b2] {
                    b1 = idom[b1].unwrap();
                }
                while rpo_num[b2] > rpo_num[b1] {
                    b2 = idom[b2].unwrap();
                }
            }
            b1
        };
        for _ in 0..32 {
            let mut ch = false;
            for &b in post.iter().skip(1) {
                let mut nd = None;
                for &p in &preds[b] {
                    if idom[p].is_some() {
                        nd = Some(match nd {
                            None => p,
                            Some(cur) => intersect(p, cur, &idom),
                        });
                    }
                }
                if nd.is_some() && idom[b] != nd {
                    idom[b] = nd;
                    ch = true;
                }
            }
            if !ch {
                break;
            }
        }
        let dominates = |h: usize, mut u: usize| -> bool {
            if idom[h].is_none() || idom[u].is_none() {
                return false;
            }
            loop {
                if u == h {
                    return true;
                }
                let p = idom[u].unwrap();
                if p == u {
                    return false;
                }
                u = p;
            }
        };
        let mut bb_in_loop = vec![false; nb];
        for &u in &post {
            for &h in &succs[u] {
                if dominates(h, u) {
                    let mut lp_vis = vec![false; nb];
                    lp_vis[h] = true;
                    bb_in_loop[h] = true;
                    let mut wl = std::collections::VecDeque::new();
                    if !lp_vis[u] {
                        lp_vis[u] = true;
                        bb_in_loop[u] = true;
                        wl.push_back(u);
                    }
                    while let Some(cur) = wl.pop_front() {
                        for &p in &preds[cur] {
                            if idom[p].is_some() && !lp_vis[p] {
                                lp_vis[p] = true;
                                bb_in_loop[p] = true;
                                wl.push_back(p);
                            }
                        }
                    }
                }
            }
        }
        for b in 0..nb {
            if bb_in_loop[b] {
                let bs = bb_starts[b];
                let be = bb_starts.get(b + 1).copied().unwrap_or(fe);
                in_loop[bs..be].fill(true);
            }
        }
    }
    in_loop
}

pub(super) fn merge_ret_tails(lines: &[LirLine]) -> (Vec<LirLine>, bool) {
    let mut current = lines.to_vec();
    let mut changed = false;
    for _ in 0..64 {
        let in_loop = compute_in_natural_loop(&current);
        let mut tails: Vec<(String, Vec<usize>)> = Vec::new();
        let mut labels = HashSet::new();
        let mut prefix: Option<String> = None;
        let mut insts = Vec::new();
        for (i, line) in current.iter().enumerate() {
            if line.is_legacy_directive() {
                prefix = None;
                insts.clear();
                continue;
            }
            match &line.item {
                LirItem::Label(label) => {
                    labels.insert(label.clone());
                    insts.clear();
                    prefix = fn_prefix_from_label(label);
                }
                LirItem::Inst(LirInst::Raw(_)) | LirItem::Equ(..) => {
                    prefix = None;
                    insts.clear();
                }
                LirItem::Inst(inst) if prefix.is_some() => {
                    insts.push(i);
                    if is_merge_terminator(inst) {
                        tails.push((prefix.take().unwrap(), std::mem::take(&mut insts)));
                    } else if matches!(inst, LirInst::Reti | LirInst::Retn | LirInst::Halt) {
                        prefix = None;
                        insts.clear();
                    }
                }
                _ => {}
            }
        }
        let mut best: Option<(usize, usize, usize, usize)> = None;
        for a in 0..tails.len() {
            for b in a + 1..tails.len() {
                if tails[a].0 != tails[b].0 {
                    continue;
                }
                let (ia, ib) = (&tails[a].1, &tails[b].1);
                let (mut n, mut bytes) = (0, 0);
                while n < ia.len() && n < ib.len() {
                    match (
                        &current[ia[ia.len() - 1 - n]].item,
                        &current[ib[ib.len() - 1 - n]].item,
                    ) {
                        (LirItem::Inst(a), LirItem::Inst(b)) if insts_merge_eq(a, b) => {
                            bytes += a.byte_len();
                            n += 1;
                        }
                        _ => break,
                    }
                }
                if n < 2 || bytes < 5 {
                    continue;
                }
                // Loop-hotness guard (matching `outliner/tail_layout.rs`): never rewrite a
                // suffix inside a natural loop into `jp <tail>` (+10T/iter). A hot copy may
                // still serve as the keeper when the paired victim is outside any loop.
                let a_hot = ia[ia.len() - n..].iter().any(|&idx| in_loop[idx]);
                let b_hot = ib[ib.len() - n..].iter().any(|&idx| in_loop[idx]);
                let (victim, keeper) = match (a_hot, b_hot) {
                    (true, true) => continue,
                    (true, false) => (b, a),
                    (false, _) => (a, b),
                };
                if best.is_none_or(|(_, _, old_bytes, old_n)| (bytes, n) > (old_bytes, old_n)) {
                    best = Some((victim, keeper, bytes, n));
                }
            }
        }
        let Some((a, b, _, n)) = best else {
            break;
        };
        let (ia, ib) = (&tails[a].1, &tails[b].1);
        let (start, end, target) = (ia[ia.len() - n], *ia.last().unwrap(), ib[ib.len() - n]);
        let reused = if n == ib.len() {
            current[..target]
                .iter()
                .rev()
                .find(|line| !is_trivia(line))
                .and_then(|line| match &line.item {
                    LirItem::Label(label) if is_bb_label(label) => Some(label.clone()),
                    _ => None,
                })
        } else {
            None
        };
        let insert = reused.is_none();
        let label = reused.unwrap_or_else(|| {
            (9000..)
                .map(|n| format!("{}_tail{n}", tails[a].0))
                .find(|s| !labels.contains(s))
                .unwrap()
        });
        let mut next = Vec::with_capacity(current.len() + 1);
        for (i, line) in current.iter().enumerate() {
            if i == start {
                next.push(line.rewrite_instruction(LirInst::Jp {
                    cond: None,
                    target: label.clone(),
                }));
            } else if i > start && i <= end {
                continue;
            } else {
                if i == target && insert {
                    next.push(line.insert_label(label.clone()));
                }
                next.push(line.clone());
            }
        }
        current = next;
        changed = true;
    }
    (current, changed)
}

/// #473.2 / #473.3: Sinks common suffixes shared between a block `A` ending in `jp/jr L`
/// and a block `B` falling straight through into `L:` (saving `bytes` with 0 extra jumps).
pub(super) fn sink_fallthrough_merge_tails(lines: &[LirLine]) -> (Vec<LirLine>, bool) {
    let mut current = lines.to_vec();
    let mut changed = false;

    for _ in 0..64 {
        let mut labels = HashSet::new();
        // Collect blocks: `(fn_prefix, units: Vec<(start_idx, end_idx, is_asm)>, term_target, fallthrough_label)`.
        struct BlockInfo {
            prefix: String,
            units: Vec<(usize, usize, bool)>,
            jump_target: Option<String>,
            fallthrough_target: Option<String>,
        }
        let mut blocks: Vec<BlockInfo> = Vec::new();
        let mut cur_prefix: Option<String> = None;
        let mut cur_units: Vec<(usize, usize, bool)> = Vec::new();
        let mut cur_terminated = false;

        let in_asm = compute_in_asm(&current);
        let mut i = 0usize;
        while i < current.len() {
            let line = &current[i];
            if line.is_legacy_directive() {
                cur_prefix = None;
                cur_units.clear();
                cur_terminated = false;
                i += 1;
                continue;
            }
            // #492: Treat a complete, label-free `AsmBegin..=AsmEnd` region as a single atomic unit.
            if matches!(line.item, LirItem::Region(LirRegion::AsmBegin)) {
                let mut end_idx = None;
                let mut valid_atom = cur_prefix.is_some();
                let mut k = i + 1;
                let mut depth = 1usize;
                while k < current.len() {
                    match &current[k].item {
                        LirItem::Region(LirRegion::AsmBegin) => depth += 1,
                        LirItem::Region(LirRegion::AsmEnd) => {
                            depth -= 1;
                            if depth == 0 {
                                end_idx = Some(k);
                                break;
                            }
                        }
                        LirItem::Label(_) => valid_atom = false,
                        LirItem::Inst(inst) => {
                            if matches!(
                                inst,
                                LirInst::Ret(_)
                                    | LirInst::Reti
                                    | LirInst::Retn
                                    | LirInst::Halt
                                    | LirInst::JpInd(_)
                                    | LirInst::Jp { cond: None, .. }
                                    | LirInst::Jr { cond: None, .. }
                            ) {
                                valid_atom = false;
                            }
                        }
                        _ => {}
                    }
                    k += 1;
                }
                if let Some(ei) = end_idx {
                    if valid_atom {
                        cur_units.push((i, ei, true));
                    } else {
                        cur_prefix = None;
                        cur_units.clear();
                        cur_terminated = false;
                    }
                    i = ei + 1;
                    continue;
                }
                cur_prefix = None;
                cur_units.clear();
                cur_terminated = false;
                i += 1;
                continue;
            }
            if in_asm[i] {
                cur_prefix = None;
                cur_units.clear();
                cur_terminated = false;
                i += 1;
                continue;
            }
            match &line.item {
                LirItem::Label(label) => {
                    labels.insert(label.clone());
                    if let Some(p) = cur_prefix.take()
                        && !cur_terminated
                        && !cur_units.is_empty()
                    {
                        blocks.push(BlockInfo {
                            prefix: p,
                            units: std::mem::take(&mut cur_units),
                            jump_target: None,
                            fallthrough_target: Some(label.clone()),
                        });
                    }
                    cur_units.clear();
                    cur_terminated = false;
                    cur_prefix = fn_prefix_from_label(label);
                }
                LirItem::Inst(LirInst::Raw(_)) | LirItem::Equ(..) => {
                    cur_prefix = None;
                    cur_units.clear();
                    cur_terminated = false;
                }
                LirItem::Inst(inst) if cur_prefix.is_some() => match inst {
                    LirInst::Jp { cond: None, target } | LirInst::Jr { cond: None, target } => {
                        let p = cur_prefix.take().unwrap();
                        let mut units = std::mem::take(&mut cur_units);
                        units.push((i, i, false));
                        blocks.push(BlockInfo {
                            prefix: p,
                            units,
                            jump_target: Some(target.clone()),
                            fallthrough_target: None,
                        });
                        cur_terminated = true;
                    }
                    LirInst::Ret(None)
                    | LirInst::Reti
                    | LirInst::Retn
                    | LirInst::Halt
                    | LirInst::JpInd(_) => {
                        cur_prefix = None;
                        cur_units.clear();
                        cur_terminated = true;
                    }
                    _ => {
                        cur_units.push((i, i, false));
                    }
                },
                _ => {}
            }
            i += 1;
        }

        // Find best `(jump_block_a, fallthrough_block_b, matched_body_count, bytes)`.
        let mut best: Option<(usize, usize, usize, usize)> = None;
        for a in 0..blocks.len() {
            let Some(ref tgt_a) = blocks[a].jump_target else {
                continue;
            };
            if blocks[a].units.len() < 2 {
                continue;
            }
            for b in 0..blocks.len() {
                if a == b || blocks[a].prefix != blocks[b].prefix {
                    continue;
                }
                if blocks[b].fallthrough_target.as_ref() != Some(tgt_a) {
                    continue;
                }
                let ia = &blocks[a].units;
                let ib = &blocks[b].units;
                // `ia` ends with `jp/jr tgt_a` at `ia[ia.len() - 1]`; compare `ia[..len-1]` suffix vs `ib` suffix.
                let a_body_len = ia.len() - 1;
                let mut n = 0usize;
                let mut bytes = 0usize;
                while n < a_body_len && n < ib.len() {
                    let (a0, a1, a_asm) = ia[a_body_len - 1 - n];
                    let (b0, b1, b_asm) = ib[ib.len() - 1 - n];
                    if a_asm != b_asm {
                        break;
                    }
                    if !a_asm {
                        match (&current[a0].item, &current[b0].item) {
                            (LirItem::Inst(la), LirItem::Inst(lb)) if la == lb => {
                                bytes += la.byte_len();
                                n += 1;
                            }
                            _ => break,
                        }
                    } else {
                        let a_items: Vec<&LirItem> = current[a0 + 1..a1]
                            .iter()
                            .filter(|l| !matches!(l.item, LirItem::Blank | LirItem::Comment(_)))
                            .map(|l| &l.item)
                            .collect();
                        let b_items: Vec<&LirItem> = current[b0 + 1..b1]
                            .iter()
                            .filter(|l| !matches!(l.item, LirItem::Blank | LirItem::Comment(_)))
                            .map(|l| &l.item)
                            .collect();
                        if a_items.is_empty() || a_items != b_items {
                            break;
                        }
                        let atom_bytes: usize = a_items
                            .iter()
                            .map(|it| match it {
                                LirItem::Inst(inst) => inst.byte_len(),
                                _ => 1,
                            })
                            .sum();
                        bytes += atom_bytes.max(1);
                        n += 1;
                    }
                }
                if n >= 1
                    && bytes >= 3
                    && best.is_none_or(|(_, _, old_n, old_b)| (bytes, n) > (old_b, old_n))
                {
                    best = Some((a, b, n, bytes));
                }
            }
        }

        let Some((a, b, n, _)) = best else {
            break;
        };
        let ia = &blocks[a].units;
        let ib = &blocks[b].units;
        let a_drop_start = ia[ia.len() - 1 - n].0;
        let a_jump_idx = ia[ia.len() - 1].0;
        let b_sink_start = ib[ib.len() - n].0;
        let sink_label = (9000..)
            .map(|k| format!("{}_tail{k}", blocks[b].prefix))
            .find(|s| !labels.contains(s))
            .unwrap();

        let mut next = Vec::with_capacity(current.len() + 1);
        for (i, line) in current.iter().enumerate() {
            if i == b_sink_start {
                next.push(line.insert_label(sink_label.clone()));
            }
            if i >= a_drop_start && i < a_jump_idx {
                continue;
            }
            if i == a_jump_idx {
                next.push(line.rewrite_instruction(LirInst::Jp {
                    cond: None,
                    target: sink_label.clone(),
                }));
            } else {
                next.push(line.clone());
            }
        }
        current = next;
        changed = true;
    }

    (current, changed)
}

/// #473.4: Eliminates duplicate `pop ix; ret` (or `ret`) tails when a `ret` block is immediately
/// followed by another block starting with the exact same `ret` sequence (`-3 B`).
pub(super) fn merge_adjacent_ret_tails(lines: &[LirLine]) -> (Vec<LirLine>, bool) {
    let mut out = lines.to_vec();
    let mut changed = false;
    let mut i = 0usize;

    while i < out.len() {
        let in_asm = compute_in_asm(&out);
        if in_asm[i] {
            i += 1;
            continue;
        }
        let LirItem::Inst(LirInst::Ret(None)) = out[i].item else {
            i += 1;
            continue;
        };
        // Find immediately following label + instruction(s).
        let mut j = i + 1;
        while j < out.len() && !in_asm[j] && is_trivia(&out[j]) {
            j += 1;
        }
        if j >= out.len() || in_asm[j] || !matches!(out[j].item, LirItem::Label(_)) {
            i += 1;
            continue;
        }
        let mut k = j + 1;
        while k < out.len()
            && !in_asm[k]
            && (is_trivia(&out[k]) || matches!(out[k].item, LirItem::Label(_)))
        {
            k += 1;
        }
        // Collect `out[k..]` up to `Ret(None)`.
        let mut next_insts = Vec::new();
        let mut m = k;
        while m < out.len() {
            if in_asm[m] {
                next_insts.clear();
                break;
            }
            if is_trivia(&out[m]) {
                m += 1;
                continue;
            }
            if let LirItem::Inst(inst) = &out[m].item {
                next_insts.push(inst.clone());
                if matches!(inst, LirInst::Ret(None)) {
                    break;
                }
                if next_insts.len() > 6 {
                    break;
                }
                m += 1;
            } else {
                next_insts.clear();
                break;
            }
        }
        if next_insts.is_empty() || !matches!(next_insts.last(), Some(LirInst::Ret(None))) {
            i += 1;
            continue;
        }
        // Match `next_insts` backwards from `i`.
        let mut matched_indices = Vec::with_capacity(next_insts.len());
        let mut p = i as isize;
        let mut ok = true;
        for expected in next_insts.iter().rev() {
            while p >= 0 && !in_asm[p as usize] && is_trivia(&out[p as usize]) {
                p -= 1;
            }
            if p < 0 || in_asm[p as usize] {
                ok = false;
                break;
            }
            if let LirItem::Inst(actual) = &out[p as usize].item
                && actual == expected
            {
                matched_indices.push(p as usize);
                p -= 1;
            } else {
                ok = false;
                break;
            }
        }
        if ok && !matched_indices.is_empty() {
            matched_indices.sort_unstable();
            for &idx in matched_indices.iter().rev() {
                out.remove(idx);
            }
            changed = true;
            i = 0;
            continue;
        }
        i += 1;
    }

    (out, changed)
}

/// #953: Hoists identical flag-preserving instruction prefixes from sibling tail-transfer arms
/// of a conditional branch (`jr/jp cc, L_b`) to immediately before the branch when `L_b` has a
/// single predecessor and no fallthrough entry.
///
/// When both arms consist of an identical flag-preserving prefix followed by an unconditional
/// tail transfer (`jp T`, `jr T`, or `ret`), the branch folds directly into `jp cc, T2` (or
/// `ret cc`) and `L_b:` is eliminated completely:
///
/// ```text
///   jr nc, L_b          =>    <prefix>
///   <prefix>                  jp nc, T2
///   jp T1                     jp T1
/// L_b:
///   <prefix>
///   jp T2
/// ```
pub(super) fn hoist_identical_branch_prefixes(lines: &[LirLine]) -> (Vec<LirLine>, bool) {
    use crate::lir::{Cond, FlagSet, LirRegion, StackEffect};

    fn compute_protected_regions(lines: &[LirLine]) -> Vec<bool> {
        let mut prot = vec![false; lines.len()];
        let mut in_asm = false;
        let mut in_vol = false;
        for (i, line) in lines.iter().enumerate() {
            match line.annotations.region {
                Some(LirRegion::AsmBegin) => {
                    in_asm = true;
                    prot[i] = true;
                    continue;
                }
                Some(LirRegion::AsmEnd) => {
                    prot[i] = true;
                    in_asm = false;
                    continue;
                }
                Some(LirRegion::VolatileBegin) => {
                    in_vol = true;
                    prot[i] = true;
                    continue;
                }
                Some(LirRegion::VolatileEnd) => {
                    prot[i] = true;
                    in_vol = false;
                    continue;
                }
                None => {}
            }
            if in_asm || in_vol || line.inline_asm || line.is_barrier() {
                prot[i] = true;
            }
        }
        prot
    }

    fn is_hoistable_prefix_inst(inst: &LirInst, cond: Cond, af_swapped: bool) -> bool {
        if matches!(inst, LirInst::Raw(_)) {
            return false;
        }
        let eff = inst.effects();
        if eff.flow != ControlFlow::Next || eff.is_reg_opaque() || eff.io || eff.changes_interrupts
        {
            return false;
        }
        if matches!(
            eff.stack,
            StackEffect::Assign | StackEffect::Unknown | StackEffect::ConditionalAdjust(_)
        ) {
            return false;
        }
        af_swapped || !eff.flags_written.intersects(FlagSet::condition(cond))
    }

    let mut out = lines.to_vec();
    let mut changed = false;

    for _ in 0..128 {
        let prot = compute_protected_regions(&out);
        let mut label_pos: HashMap<String, usize> = HashMap::new();
        let mut ref_counts: HashMap<String, usize> = HashMap::new();
        let mut add_ref = |sym: &str| {
            *ref_counts.entry(sym.to_string()).or_insert(0) += 1;
        };
        for (i, line) in out.iter().enumerate() {
            match &line.item {
                LirItem::Label(lbl) => {
                    label_pos.insert(lbl.clone(), i);
                }
                LirItem::Inst(
                    LirInst::Jp { target, .. }
                    | LirInst::Jr { target, .. }
                    | LirInst::Djnz(target)
                    | LirInst::Call { target, .. },
                ) => add_ref(target),
                LirItem::Inst(LirInst::Ld16Imm {
                    val: crate::lir::SymExpr::Sym(s) | crate::lir::SymExpr::SymOffset(s, _),
                    ..
                }) => add_ref(s),
                LirItem::Inst(
                    LirInst::Ld16Mem {
                        addr: crate::lir::SymExpr::Sym(s) | crate::lir::SymExpr::SymOffset(s, _),
                        ..
                    }
                    | LirInst::St16Mem {
                        addr: crate::lir::SymExpr::Sym(s) | crate::lir::SymExpr::SymOffset(s, _),
                        ..
                    }
                    | LirInst::LdMem8 {
                        addr: crate::lir::SymExpr::Sym(s) | crate::lir::SymExpr::SymOffset(s, _),
                        ..
                    }
                    | LirInst::StMem8 {
                        addr: crate::lir::SymExpr::Sym(s) | crate::lir::SymExpr::SymOffset(s, _),
                        ..
                    },
                ) => add_ref(s),
                LirItem::DataWords(words) => {
                    for w in words {
                        if let crate::lir::SymExpr::Sym(s) | crate::lir::SymExpr::SymOffset(s, _) =
                            w
                        {
                            add_ref(s);
                        }
                    }
                }
                LirItem::Inst(LirInst::Raw(raw)) => {
                    let mut toks = HashSet::new();
                    record_tokens(raw, &mut toks);
                    for t in toks {
                        add_ref(&t);
                    }
                }
                _ => {}
            }
        }

        let mut did_step = false;
        for br_idx in 0..out.len() {
            if prot[br_idx] {
                continue;
            }
            let Some((_, Some(cond), target_lbl)) = direct_branch(&out[br_idx].item) else {
                continue;
            };
            if !is_bb_label(target_lbl) || ref_counts.get(target_lbl).copied() != Some(1) {
                continue;
            }
            let Some(&t_lbl_idx) = label_pos.get(target_lbl) else {
                continue;
            };
            if t_lbl_idx == br_idx || prot[t_lbl_idx] {
                continue;
            }
            // Ensure `t_lbl_idx` has no fallthrough entry and no alias label right before/after.
            let prev_before_t = out[..t_lbl_idx].iter().rposition(|l| !is_trivia(l));
            let Some(prev_idx) = prev_before_t else {
                continue;
            };
            if !is_unconditional_terminator(&out[prev_idx]) {
                continue;
            }
            if let Some(after_t) = next_non_trivia(&out, t_lbl_idx + 1)
                && matches!(out[after_t].item, LirItem::Label(_))
            {
                continue;
            }

            // Match maximal identical flag-preserving straight-line prefix across both arms.
            // `jp/ret cc` reads only active `F` (never GPRs), so `exx` may be hoisted even when
            // unbalanced across the prefix; `ex af, af'` must be balanced (`!af_swapped`) at
            // commit, and while `af_swapped` is true the branch's `F` sits untouched in shadow
            // so flag-writing instructions in the active bank are safe to hoist.
            let mut pairs: Vec<(usize, usize)> = Vec::new();
            let mut balanced_len = 0usize;
            let mut balanced_c1 = br_idx + 1;
            let mut balanced_c2 = t_lbl_idx + 1;
            let mut af_swapped = false;
            let mut c1 = br_idx + 1;
            let mut c2 = t_lbl_idx + 1;
            loop {
                let Some(i1) = next_non_trivia(&out, c1) else {
                    break;
                };
                let Some(i2) = next_non_trivia(&out, c2) else {
                    break;
                };
                if i1 == t_lbl_idx || i2 == br_idx || i1 == i2 || prot[i1] || prot[i2] {
                    break;
                }
                match (&out[i1].item, &out[i2].item) {
                    (LirItem::Inst(LirInst::ExAf), LirItem::Inst(LirInst::ExAf)) => {
                        af_swapped = !af_swapped;
                        pairs.push((i1, i2));
                        c1 = i1 + 1;
                        c2 = i2 + 1;
                        if !af_swapped {
                            balanced_len = pairs.len();
                            balanced_c1 = c1;
                            balanced_c2 = c2;
                        }
                    }
                    (LirItem::Inst(LirInst::Exx), LirItem::Inst(LirInst::Exx)) => {
                        pairs.push((i1, i2));
                        c1 = i1 + 1;
                        c2 = i2 + 1;
                        if !af_swapped {
                            balanced_len = pairs.len();
                            balanced_c1 = c1;
                            balanced_c2 = c2;
                        }
                    }
                    (LirItem::Inst(inst1), LirItem::Inst(inst2))
                        if inst1 == inst2 && is_hoistable_prefix_inst(inst1, cond, af_swapped) =>
                    {
                        pairs.push((i1, i2));
                        c1 = i1 + 1;
                        c2 = i2 + 1;
                        if !af_swapped {
                            balanced_len = pairs.len();
                            balanced_c1 = c1;
                            balanced_c2 = c2;
                        }
                    }
                    _ => break,
                }
            }
            pairs.truncate(balanced_len);
            c1 = balanced_c1;
            c2 = balanced_c2;
            if pairs.is_empty() {
                continue;
            }

            // Require Arm 1 to also end right after the shared prefix with an unconditional
            // tail transfer (`jp`/`jr`/`ret`) so we never split `cp k; jr z` dispatch chains
            // (which feed jump-table compression and commutable-cp folds, #307/#551).
            let arm1_is_tail = next_non_trivia(&out, c1).is_some_and(|t1_idx| {
                !prot[t1_idx]
                    && matches!(
                        &out[t1_idx].item,
                        LirItem::Inst(
                            LirInst::Jp { cond: None, .. }
                                | LirInst::Jr { cond: None, .. }
                                | LirInst::Ret(None)
                        )
                    )
            });
            if !arm1_is_tail {
                continue;
            }

            // Require `L_b:` to end immediately after the shared prefix with an unconditional
            // tail jump (`jp T2` / `jr T2`) or `ret` -> collapse `L_b:` completely into
            // `<prefix>; jp cc, T2` (or `ret cc`).
            let collapse_tail = next_non_trivia(&out, c2).and_then(|t2_idx| {
                if prot[t2_idx] || t2_idx == br_idx {
                    return None;
                }
                match &out[t2_idx].item {
                    LirItem::Inst(
                        LirInst::Jp {
                            cond: None,
                            target: t2_sym,
                        }
                        | LirInst::Jr {
                            cond: None,
                            target: t2_sym,
                        },
                    ) if t2_sym != target_lbl => {
                        let rep = out[t2_idx].rewrite_instruction_with_uses(
                            LirInst::Jp {
                                cond: Some(cond),
                                target: t2_sym.clone(),
                            },
                            out[t2_idx].annotations.uses.clone(),
                        );
                        Some((t2_idx, rep))
                    }
                    LirItem::Inst(LirInst::Ret(None)) => {
                        let rep = out[t2_idx].rewrite_instruction_with_live(
                            LirInst::Ret(Some(cond)),
                            out[t2_idx].annotations.live.clone(),
                        );
                        Some((t2_idx, rep))
                    }
                    _ => None,
                }
            });

            if let Some((t2_idx, new_branch_line)) = collapse_tail {
                let hoisted: Vec<LirLine> = pairs.iter().map(|&(i1, _)| out[i1].clone()).collect();
                let mut drop_set: HashSet<usize> = HashSet::with_capacity(pairs.len() * 2 + 2);
                for &(i1, i2) in &pairs {
                    drop_set.insert(i1);
                    drop_set.insert(i2);
                }
                drop_set.insert(t_lbl_idx);
                drop_set.insert(t2_idx);
                let mut next_out = Vec::with_capacity(out.len());
                for (idx, line) in out.into_iter().enumerate() {
                    if idx == br_idx {
                        next_out.extend(hoisted.iter().cloned());
                        next_out.push(new_branch_line.clone());
                    } else if !drop_set.contains(&idx) {
                        next_out.push(line);
                    }
                }
                out = next_out;
                changed = true;
                did_step = true;
                break;
            }
        }
        if !did_step {
            break;
        }
    }

    (out, changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lir::{Cond, Reg8};

    fn lines(text: &str) -> Vec<LirLine> {
        LirLine::parse_legacy_lines(&text.lines().map(String::from).collect::<Vec<_>>())
    }
    fn text(lines: Vec<LirLine>) -> String {
        LirLine::into_legacy_lines(lines).join("\n")
    }

    #[test]
    fn threads_jp_and_jr_and_preserves_two_node_cycles() {
        let source = "f:\n jp z, f_bb1 ; @live=a\n jr f_bb1\nf_bb1:\n ; gap\n alias:\n jr f_bb2\nf_bb2:\n nop\n ret";
        let (out, changed) = thread_empty_jumps(&lines(source));
        assert!(changed);
        assert_eq!(
            out[1].item,
            LirItem::Inst(LirInst::Jp {
                cond: Some(Cond::Z),
                target: "f_bb2".into()
            })
        );
        assert_eq!(out[1].annotations.live, None);
        assert!(text(out).contains(" jp f_bb2"));
        let source = "f_bb1:\n jp f_bb2\nf_bb2:\n jp f_bb1";
        let (out, changed) = thread_empty_jumps(&lines(source));
        assert!(!changed);
        assert_eq!(text(out), source);
    }

    #[test]
    fn threads_branches_to_external_tail_jumps() {
        let source = "f:\n jr z, f_bb1\n ret\nf_bb1:\n jp other";
        let (out, changed) = thread_empty_jumps(&lines(source));
        assert!(changed);
        assert!(text(out).contains("jp z, other"));
        // A block reached by falling through keeps its jump.
        let source = "f:\n jr z, f_bb1\n nop\nf_bb1:\n jp other";
        assert!(!thread_empty_jumps(&lines(source)).1);
    }

    #[test]
    fn rewrites_pure_returns_but_does_not_skip_alias_labels() {
        let source =
            " jp z, f_bb1\n jp f_bb2\nf_bb1:\n ; gap\n ret ; @live=a\nf_bb2:\nalias:\n ret";
        let (out, changed) = rewrite_cond_returns(&lines(source));
        assert!(changed);
        assert_eq!(out[0].item, LirItem::Inst(LirInst::Ret(Some(Cond::Z))));
        assert_eq!(out[4].annotations.live, Some(vec![Reg8::A]));
        assert!(text(out).contains(" jp f_bb2"));
    }

    #[test]
    fn issue473_merges_jr_tails_sinks_fallthrough_and_drops_adjacent_ret_tail() {
        // #473.1: jr-terminated switch-arm tails + _tail9000 label reuse
        let sw_src = "\
hud_bb0:
    ld de, __aun_str_112
    call __aun_out_9
    ld a, 0xA8
    jr hud_bb48
hud_bb52:
    ld de, __aun_str_110
    call __aun_out_9
    ld a, 0xC8
    ld (__aun_ram + 719), a
    jr hud_bb48
hud_bb49:
    ld de, __aun_str_109
    call __aun_out_9
    ld a, 0xC8
    ld (__aun_ram + 719), a
    jr hud_bb48
hud_bb48:
    ret";
        let (out1, changed1) = merge_ret_tails(&lines(sw_src));
        assert!(changed1);
        let s1 = text(out1);
        assert_eq!(
            s1.matches("call __aun_out_9").count(),
            2,
            "issue #473.1: expected hud_bb52 & hud_bb49 to share 1 call __aun_out_9:\n{s1}"
        );
        assert!(
            s1.contains("hud_tail9000:"),
            "issue #473.1: expected hud_tail9000 label:\n{s1}"
        );

        // #473.2 / #473.3: Fallthrough-to-merge tail sinking
        let ft_src = "\
seq_bb18:
    ld de, __aun_str_99
    ld a, 0x08
    ld c, 0x06
    call hud_put_str
    jr seq_bb17
seq_bb15:
    ld de, __aun_str_98
    ld a, 0x08
    ld c, 0x06
    call hud_put_str
seq_bb17:
    ret";
        let (out2, changed2) = sink_fallthrough_merge_tails(&lines(ft_src));
        assert!(changed2);
        let s2 = text(out2);
        assert_eq!(
            s2.matches("call hud_put_str").count(),
            1,
            "issue #473.2: expected shared sunk tail:\n{s2}"
        );

        // #473.4: Adjacent `pop ix; ret` tail elimination
        let adj_src = "\
hud_bb1:
    ld a, 0x01
    pop ix
    ret
hud_bb21:
    pop ix
    ret";
        let (out3, changed3) = merge_adjacent_ret_tails(&lines(adj_src));
        assert!(changed3);
        let s3 = text(out3);
        assert_eq!(
            s3.matches("pop ix").count(),
            1,
            "issue #473.4: expected single pop ix:\n{s3}"
        );
    }

    #[test]
    fn keeps_fallthrough_and_table_targets_and_stops_at_opaque_directives() {
        let source = "f:\n ret\nf_bb0:\n nop\n .area _CODE\n .dw f_bb1\nf_bb1:\n ret\nf_bb2:\n nop\nf_bb3:\n ret";
        let (out, changed) = remove_unreachable_bb_blocks(&lines(source));
        assert!(changed);
        assert_eq!(
            text(out),
            "f:\n ret\n .area _CODE\n .dw f_bb1\nf_bb1:\n ret\nf_bb3:\n ret"
        );
        let source = "f:\n call g\nf_bb1:\n nop\n ret";
        let (out, changed) = remove_unreachable_bb_blocks(&lines(source));
        assert!(!changed);
        assert_eq!(text(out), source);
    }

    #[test]
    fn untouched_comments_annotations_and_opaque_assembly_keep_their_spelling() {
        let source = "; @aun:asm_begin\n IM 1\n; @aun:asm_end\n ret ; @live=b,c";
        let (out, changed) = thread_empty_jumps(&lines(source));
        assert!(!changed);
        assert!(out[1].inline_asm);
        assert_eq!(out[3].annotations.live, Some(vec![Reg8::B, Reg8::C]));
        assert_eq!(text(out), source);
        let source = "; @aun:asm_begin\n jp z, f_bb0 ; @uses=a\n; @aun:asm_end\nf_bb0:\n ret";
        let (out, changed) = rewrite_cond_returns(&lines(source));
        assert!(changed);
        assert!(out[1].inline_asm);
        assert_eq!(out[1].annotations.uses, None);
        assert_eq!(out[1].item, LirItem::Inst(LirInst::Ret(Some(Cond::Z))));
    }

    #[test]
    fn label_stripping_retains_symbol_expressions_and_opaque_references() {
        let source = " ld hl, f_bb0 + 1\n ld a, (f_bb1 - 2)\n .dw f_bb2 + 3\n .opaque f_bb3\nf_bb0:\n nop\nf_bb1:\n nop\nf_bb2:\n nop\nf_bb3:\n nop\nf_bb4:\n ret";
        let (out, changed) = strip_unreferenced_bb_labels_and_invert_branches(&lines(source));
        assert!(changed);
        assert_eq!(text(out), source.replace("f_bb4:\n", ""));
    }

    #[test]
    fn inverts_all_conditions_and_preserves_comments_between_edges() {
        for (cond, inverse) in [
            ("z", "nz"),
            ("nz", "z"),
            ("c", "nc"),
            ("nc", "c"),
            ("po", "pe"),
            ("pe", "po"),
            ("p", "m"),
            ("m", "p"),
        ] {
            let source = format!(
                " jp {cond}, f_bb0 ; @live=a\n ; before jump\n jp f_bb1\n ; after jump\nf_bb0:\n ret\nf_bb1:\n nop"
            );
            let (out, changed) = strip_unreferenced_bb_labels_and_invert_branches(&lines(&source));
            assert!(changed);
            assert_eq!(out[0].annotations.live, None);
            assert_eq!(
                text(out),
                format!(
                    "    jp {inverse}, f_bb1\n ; before jump\n ; after jump\nf_bb0:\n ret\nf_bb1:\n nop"
                )
            );
        }
    }

    #[test]
    fn inverted_edges_keep_short_range_restrictions_and_indirect_jumps() {
        for (first, second, result) in [("jr", "jr", "jr"), ("jp", "jr", "jp"), ("jr", "jp", "jp")]
        {
            let source = format!(" {first} z, f_bb0\n {second} f_bb1\nf_bb0:\n ret\nf_bb1:\n nop");
            let (out, changed) = strip_unreferenced_bb_labels_and_invert_branches(&lines(&source));
            assert!(changed);
            assert!(text(out).starts_with(&format!("    {result} nz, f_bb1\n")));
        }
        // JP (HL) has no conditional encoding. Never invent JP cc,(HL).
        let source = " jp z, f_bb0\n jp (hl)\nf_bb0:\n ret";
        let (out, changed) = strip_unreferenced_bb_labels_and_invert_branches(&lines(source));
        assert!(!changed);
        let result = text(out);
        assert_eq!(result, source);
        assert!(crate::asm::assemble_z80(&result, 0).is_ok());
    }

    #[test]
    fn cond_return_folds_branch_over_ret() {
        let source = " jr z, f_bb1\n ret\nf_bb1:\n nop\n jp nc, f_bb2\n ret\nf_bb2:\n nop";
        let (out, changed) = rewrite_cond_returns(&lines(source));
        assert!(changed);
        let rendered = text(out);
        assert!(
            rendered.contains("ret nz\nf_bb1:\n nop\n    ret c\nf_bb2:\n nop"),
            "{rendered}"
        );
    }

    #[test]
    fn issue487_merge_adjacent_ret_tails_preserves_asm_region() {
        let source = "\
; @aun:asm_begin
__aun_asm_stub_0_Lstub:
 ld a, 1
 ret
__aun_asm_stub_0_Lend:
; @aun:asm_end
 ret";
        let (out, changed) = merge_adjacent_ret_tails(&lines(source));
        assert!(
            !changed,
            "issue #487: must not modify ret inside asm region"
        );
        assert_eq!(text(out), source);
    }

    #[test]
    fn issue492_sink_fallthrough_merges_identical_label_free_asm_atom() {
        let source = "\
main_bb2:
 xor a
; @aun:asm_begin
 ld (_g_fdd_drive), a
; @aun:asm_end
 jr main_bb16
main_bb1:
 ld a, 1
; @aun:asm_begin
 ld (_g_fdd_drive), a
; @aun:asm_end
main_bb16:
 ret";
        let (out, changed) = sink_fallthrough_merge_tails(&lines(source));
        assert!(
            changed,
            "issue #492: expected identical label-free asm atoms to tail-merge"
        );
        let rendered = text(out);
        assert_eq!(
            rendered.matches("ld (_g_fdd_drive), a").count(),
            1,
            "issue #492: expected single shared asm atom:\n{rendered}"
        );
        assert!(
            rendered.contains("main_tail9000:"),
            "issue #492: expected shared tail label:\n{rendered}"
        );
    }

    #[test]
    fn issue569_drops_fallthrough_uncond_jump_across_consecutive_empty_labels() {
        let source = "\
render_vfx:
 cp 0xC5
 jr c, render_vfx_bb122
 ld a, 0xC5
 jr render_vfx_tail9009
render_vfx_bb122:
render_vfx_tail9009:
 ld (__aun_ram + 570), a
 ret";
        let (out, changed) = strip_unreferenced_bb_labels_and_invert_branches(&lines(source));
        assert!(
            changed,
            "issue #569: expected fallthrough jr across empty bb label to be dropped"
        );
        let rendered = text(out);
        assert!(
            !rendered.contains("jr render_vfx_tail9009"),
            "issue #569: dead fallthrough jump must be removed:\n{rendered}"
        );
        assert!(
            rendered.contains("render_vfx_bb122:") && rendered.contains("render_vfx_tail9009:"),
            "issue #569: labels must remain intact:\n{rendered}"
        );

        // Negative: jump across a real instruction must NOT be dropped.
        let keep_src = "\
f:
 jr nz, f_bb1
 nop
 jr f_tail9009
f_bb1:
 inc a
f_tail9009:
 ret";
        let (out2, changed2) = strip_unreferenced_bb_labels_and_invert_branches(&lines(keep_src));
        assert!(
            !changed2 && text(out2).contains("jr f_tail9009"),
            "issue #569: must not drop non-fallthrough jump across real instruction"
        );
    }

    #[test]
    fn issue953_hoists_identical_flag_preserving_tail_call_prefixes_and_guards_flags() {
        // 1. Sibling conditional tail-call pair (exact #953 dispatch diamond):
        // collapses both arms to `<prefix>; jp nc, xl_xmajor_solid; jp xl_ymajor_solid`.
        let diamond = "\
disp:
 cp d
 jr nc, disp_bb54
 ld hl, (__aun_ram + 7)
 ld (__aun_ram + 50), hl
 ld e, b
 ld hl, (__aun_ram + 5)
 ld b, d
 jp xl_ymajor_solid ; @uses=b,d,e,h,l
disp_bb54:
 ld hl, (__aun_ram + 7)
 ld (__aun_ram + 50), hl
 ld e, b
 ld hl, (__aun_ram + 5)
 ld b, d
 jp xl_xmajor_solid ; @uses=b,d,e,h,l";
        let (out, changed) = hoist_identical_branch_prefixes(&lines(diamond));
        assert!(
            changed,
            "issue #953: expected sibling tail-call diamond to fold"
        );
        let rendered = text(out);
        assert_eq!(
            rendered.matches("ld (__aun_ram + 50), hl").count(),
            1,
            "issue #953: expected duplicate arg setup eliminated:\n{rendered}"
        );
        assert!(
            !rendered.contains("disp_bb54")
                && rendered.contains("jp nc, xl_xmajor_solid ; @uses=b,d,e,h,l")
                && rendered.contains("jp xl_ymajor_solid ; @uses=b,d,e,h,l"),
            "issue #953: expected conditional tail jp with preserved @uses:\n{rendered}"
        );

        // 2. Sibling tail-return + tail-jump with shared flag-preserving epilogue (`pop ix`).
        let ret_jp = "\
epil:
 or a
 jr z, epil_bb2
 pop ix
 jp tgt_a
epil_bb2:
 pop ix
 ret ; @live=a";
        let (out_p, changed_p) = hoist_identical_branch_prefixes(&lines(ret_jp));
        assert!(changed_p);
        let rendered_p = text(out_p);
        assert_eq!(
            rendered_p.matches("pop ix").count(),
            1,
            "expected shared epilogue hoisted before ret z:\n{rendered_p}"
        );
        assert!(
            !rendered_p.contains("epil_bb2")
                && rendered_p.contains("pop ix\n    ret z ; @live=a\n jp tgt_a"),
            "expected folded `pop ix; ret z; jp tgt_a`:\n{rendered_p}"
        );

        // 3. Soundness: flag-clobbering prefix MUST NOT hoist past conditional branch.
        let clobber_z = "\
bad_z:
 or a
 jr z, bad_z_bb1
 inc a
 jp tgt_a
bad_z_bb1:
 inc a
 jp tgt_b";
        let (_, changed_z) = hoist_identical_branch_prefixes(&lines(clobber_z));
        assert!(
            !changed_z,
            "must not hoist Z-clobbering `inc a` past `jr z`"
        );

        let clobber_c = "\
bad_c:
 cp d
 jr nc, bad_c_bb1
 add hl, de
 jp tgt_a
bad_c_bb1:
 add hl, de
 jp tgt_b";
        let (_, changed_c) = hoist_identical_branch_prefixes(&lines(clobber_c));
        assert!(
            !changed_c,
            "must not hoist C-clobbering `add hl, de` past `jr nc`"
        );

        // 4. Soundness: multi-predecessor label must not be collapsed/deleted.
        let multi_pred = "\
mp:
 cp d
 jr nc, mp_bb1
 ld e, b
 jp tgt_a
mp_bb0:
 jr z, mp_bb1
 ret
mp_bb1:
 ld e, b
 jp tgt_b";
        let (_, changed_mp) = hoist_identical_branch_prefixes(&lines(multi_pred));
        assert!(
            !changed_mp,
            "must not collapse multi-predecessor target block"
        );

        // 5. Bank-axis transparency: unbalanced `exx` prefix hoists (`jp/ret cc` reads only F),
        // balanced `ex af, af'; inc a; ex af, af'` hoists (flag write hits shadow F'), while
        // unbalanced `ex af, af'` must NOT hoist.
        let unbal_exx = "\
ub_exx:
 or a
 jr z, ub_exx_bb1
 exx
 ld hl, 0x1234
 jp tgt_a
ub_exx_bb1:
 exx
 ld hl, 0x1234
 jp tgt_b";
        let (out_exx, changed_exx) = hoist_identical_branch_prefixes(&lines(unbal_exx));
        assert!(
            changed_exx,
            "unbalanced exx prefix should hoist across jr z"
        );
        let rendered_exx = text(out_exx);
        assert!(
            !rendered_exx.contains("ub_exx_bb1")
                && rendered_exx.contains("exx\n ld hl, 0x1234\n    jp z, tgt_b\n jp tgt_a"),
            "unexpected hoisted exx output:\n{rendered_exx}"
        );

        let bal_ex_af = "\
b_af:
 or a
 jr z, b_af_bb1
 ex af, af'
 inc a
 ex af, af'
 jp tgt_a
b_af_bb1:
 ex af, af'
 inc a
 ex af, af'
 jp tgt_b";
        let (out_af, changed_af) = hoist_identical_branch_prefixes(&lines(bal_ex_af));
        assert!(
            changed_af,
            "balanced ex af, af' wrapping Z-writing inc a should hoist across jr z"
        );
        let rendered_af = text(out_af);
        assert!(
            !rendered_af.contains("b_af_bb1") && rendered_af.matches("inc a").count() == 1,
            "unexpected hoisted ex af, af' output:\n{rendered_af}"
        );

        let unbal_ex_af = "\
ub_af:
 or a
 jr z, ub_af_bb1
 ex af, af'
 ld a, 1
 jp tgt_a
ub_af_bb1:
 ex af, af'
 ld a, 1
 jp tgt_b";
        let (_, changed_ub_af) = hoist_identical_branch_prefixes(&lines(unbal_ex_af));
        assert!(
            !changed_ub_af,
            "must not hoist unbalanced ex af, af' past conditional branch"
        );
    }

    #[test]
    fn issue953_e2e_six_way_tail_call_dispatch_shares_arg_setup_in_size_mode() {
        let src = r#"
static mut SINK: u16 = 0u16;

#[inline(never)] fn k_y_solid(off: u16, mask: u8, dx: u8, dy: u8, sy: u16) { SINK = off +% (mask as u16) +% (dx as u16) +% (dy as u16) +% sy; }
#[inline(never)] fn k_x_solid(off: u16, mask: u8, dx: u8, dy: u8, sy: u16) { SINK = off +% (mask as u16) ^ (dx as u16) +% (dy as u16) +% sy; }
#[inline(never)] fn k_y_d0(off: u16, mask: u8, dx: u8, dy: u8, sy: u16) { SINK = off -% (mask as u16) +% (dx as u16) +% (dy as u16) +% sy; }
#[inline(never)] fn k_x_d0(off: u16, mask: u8, dx: u8, dy: u8, sy: u16) { SINK = off -% (mask as u16) ^ (dx as u16) +% (dy as u16) +% sy; }
#[inline(never)] fn k_y_d1(off: u16, mask: u8, dx: u8, dy: u8, sy: u16) { SINK = off +% ((mask as u16) << 1u16) +% (dx as u16) +% (dy as u16) +% sy; }
#[inline(never)] fn k_x_d1(off: u16, mask: u8, dx: u8, dy: u8, sy: u16) { SINK = off +% ((mask as u16) << 1u16) ^ (dx as u16) +% (dy as u16) +% sy; }

pub fn dispatch(mode: u8, off: u16, mask: u8, dx: u8, dy: u8, sy: u16) {
    if mode == 0u8 {
        if dx >= dy { k_x_solid(off, mask, dx, dy, sy); } else { k_y_solid(off, mask, dx, dy, sy); }
    } else if mode == 1u8 {
        if dx >= dy { k_x_d0(off, mask, dx, dy, sy); } else { k_y_d0(off, mask, dx, dy, sy); }
    } else {
        if dx >= dy { k_x_d1(off, mask, dx, dy, sy); } else { k_y_d1(off, mask, dx, dy, sy); }
    }
}
"#;
        let mut ir = aun_front::compile_str(0, src).expect("front #953");
        ir.opt_goal = aun_ir::OptGoal::Size;
        let out = crate::compile_z80_with_options(&ir, &[], crate::CompileOptions::release())
            .expect("z80 #953");
        let disp = out
            .asm_listing
            .split("\ndispatch:\n")
            .nth(1)
            .expect("dispatch fn")
            .split("\n__aun_out_")
            .next()
            .unwrap();
        let cond_tail_jps = disp
            .lines()
            .filter(|l| {
                let t = l.trim();
                (t.starts_with("jp nc, k_") || t.starts_with("jp c, k_"))
                    && (t.contains("k_x_") || t.contains("k_y_"))
            })
            .count();
        assert_eq!(
            cond_tail_jps, 3,
            "issue #953: expected all 3 sibling tail-call pairs folded into conditional tail jp:\n{disp}"
        );
    }

    #[test]
    fn merge_ret_tails_skips_rewriting_suffix_inside_natural_loop() {
        let loop_src = "\
f:
    ld b, 8
f_bb1:
    or a
    jr z, f_bb3
f_bb2:
    ld a, 1
    ld (__aun_ram + 10), a
    ld (__aun_ram + 11), a
    jr f_bb4
f_bb3:
    ld a, 2
    ld (__aun_ram + 10), a
    ld (__aun_ram + 11), a
    jr f_bb4
f_bb4:
    djnz f_bb1
    ret";
        let (_, changed) = merge_ret_tails(&lines(loop_src));
        assert!(
            !changed,
            "merge_ret_tails must not split/add jp inside a natural loop"
        );
    }
}
