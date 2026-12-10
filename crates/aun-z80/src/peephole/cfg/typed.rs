//! CFG rewrites on typed LIR, retaining untouched spelling for listing adapters.
use super::*;

fn is_trivia(line: &LirLine) -> bool {
    matches!(
        line.item,
        LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_)
    )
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

/// Keep JP-only rewriting and the old two-node-cycle guard. Threading JR before
/// relaxation could exceed its displacement range; longer cycles still consume
/// only the existing outer optimizer iteration budget.
pub(super) fn thread_empty_jumps(lines: &[LirLine]) -> (Vec<LirLine>, bool) {
    let mut redirect = HashMap::new();
    for (i, line) in lines.iter().enumerate() {
        let LirItem::Label(label) = &line.item else {
            continue;
        };
        if !is_bb_label(label) {
            continue;
        }
        let mut k = i + 1;
        while k < lines.len()
            && (is_trivia(&lines[k]) || matches!(lines[k].item, LirItem::Label(_)))
        {
            k += 1;
        }
        if let Some(LirLine {
            item:
                LirItem::Inst(LirInst::Jp { cond: None, target } | LirInst::Jr { cond: None, target }),
            ..
        }) = lines.get(k)
            && is_bb_label(target)
            && target != label
        {
            redirect.insert(label.clone(), target.clone());
        }
    }
    let mut changed = false;
    let out = lines
        .iter()
        .map(|line| {
            if let LirItem::Inst(LirInst::Jp { cond, target }) = &line.item
                && let Some(new_target) = redirect.get(target)
                && redirect.get(new_target) != Some(target)
            {
                changed = true;
                return line.rewrite_instruction(LirInst::Jp {
                    cond: *cond,
                    target: new_target.clone(),
                });
            }
            line.clone()
        })
        .collect();
    (out, changed)
}

pub(super) fn rewrite_cond_returns(lines: &[LirLine]) -> (Vec<LirLine>, bool) {
    let mut pure_ret_labels = HashSet::new();
    for (i, line) in lines.iter().enumerate() {
        let LirItem::Label(label) = &line.item else {
            continue;
        };
        if !is_bb_label(label) {
            continue;
        }
        let mut k = i + 1;
        while k < lines.len() && is_trivia(&lines[k]) {
            k += 1;
        }
        if matches!(
            lines.get(k).map(|line| &line.item),
            Some(LirItem::Inst(LirInst::Ret(None)))
        ) {
            pure_ret_labels.insert(label);
        }
    }
    let mut changed = false;
    let rewritten: Vec<LirLine> = lines
        .iter()
        .map(|line| {
            if let LirItem::Inst(LirInst::Jp { cond, target } | LirInst::Jr { cond, target }) =
                &line.item
                && pure_ret_labels.contains(target)
            {
                changed = true;
                return line.rewrite_instruction(LirInst::Ret(*cond));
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
            out.push(rewritten[i].rewrite_instruction(LirInst::Ret(Some(cond.inverted()))));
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
    let mut out = Vec::with_capacity(kept.len());
    let mut i = 0;
    while i < kept.len() {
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
        LirInst::Ret(None) | LirInst::Jp { cond: None, .. } | LirInst::JpInd(_)
    )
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
    let mut blocks: Vec<Block> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        if let LirItem::Label(label) = &lines[i].item
            && is_bb_label(label)
            && let Some((prefix, _)) = label.rsplit_once("_bb")
        {
            let previous = lines[..i].iter().rev().find(|line| !is_trivia(line));
            let mut k = i + 1;
            let mut body = Vec::new();
            while k < lines.len()
                && !matches!(lines[k].item, LirItem::Label(_))
                && !lines[k].is_legacy_directive()
            {
                if let LirItem::Inst(inst) = &lines[k].item {
                    body.push(inst.clone());
                }
                k += 1;
            }
            if body.last().is_some_and(is_merge_terminator)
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
    let mut regions: Vec<Region> = Vec::new();
    for start in 0..lines.len() {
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
            if lines[k].is_legacy_directive() {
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

pub(super) fn merge_ret_tails(lines: &[LirLine]) -> (Vec<LirLine>, bool) {
    let mut current = lines.to_vec();
    let mut changed = false;
    for _ in 0..64 {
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
                    prefix = label
                        .rsplit_once("_bb")
                        .filter(|_| is_bb_label(label))
                        .map(|(p, _)| p.to_string());
                }
                LirItem::Inst(LirInst::Raw(_)) | LirItem::Equ(..) => {
                    prefix = None;
                    insts.clear();
                }
                LirItem::Inst(inst) if prefix.is_some() => {
                    insts.push(i);
                    if is_merge_terminator(inst) {
                        tails.push((prefix.take().unwrap(), std::mem::take(&mut insts)));
                    } else if matches!(
                        inst,
                        LirInst::Jr { cond: None, .. }
                            | LirInst::Reti
                            | LirInst::Retn
                            | LirInst::Halt
                    ) {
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
                        (LirItem::Inst(a), LirItem::Inst(b)) if a == b => {
                            bytes += a.byte_len();
                            n += 1;
                        }
                        _ => break,
                    }
                }
                if n >= 2
                    && bytes >= 5
                    && best.is_none_or(|(_, _, old_bytes, old_n)| (bytes, n) > (old_bytes, old_n))
                {
                    best = Some((a, b, bytes, n));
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
    fn threads_jp_but_preserves_jr_and_two_node_cycles() {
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
        assert!(text(out).contains(" jr f_bb1"));
        let source = "f_bb1:\n jp f_bb2\nf_bb2:\n jp f_bb1";
        let (out, changed) = thread_empty_jumps(&lines(source));
        assert!(!changed);
        assert_eq!(text(out), source);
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
}
