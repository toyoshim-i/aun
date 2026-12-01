//! CFG rewrites on parsed LIR, retaining untouched line spelling for text passes.
use super::*;

fn is_trivia(line: &LirLine) -> bool {
    matches!(line.item, LirItem::Blank | LirItem::Comment(_))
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
    let out = lines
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
}
