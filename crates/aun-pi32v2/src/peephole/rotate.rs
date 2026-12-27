//! #481 / #501: top-tested loop rotation on typed [`Pi32Inst`].

use crate::lir::{CmpRhs, Pi32Inst};

/// #481: Rotates top-tested loops:
///   `.L_hdr: if (rA op rB) goto .L_exit; .L_body: ...; goto .L_hdr`
/// into entry-guarded bottom-tested loops where `goto .L_hdr` becomes
/// `if (rA inv_op rB) goto .L_body` (+ `goto .L_exit` if not falling through).
pub(super) fn rotate_loops(insts: &mut Vec<Pi32Inst>) {
    let mut replacements: Vec<(usize, Vec<Pi32Inst>)> = Vec::new();

    for h in 0..insts.len().saturating_sub(3) {
        let Some(hdr_lbl) = insts[h].local_label().filter(|l| l.starts_with(".L_")) else {
            continue;
        };
        // #501: up to two straight-line header instructions (e.g. a spilled bound reload)
        // are duplicated in front of the bottom test.
        let mut c = h + 1;
        while c < insts.len() && c <= h + 2 && is_plain_hdr_inst(&insts[c]) {
            c += 1;
        }
        let Some(Pi32Inst::CondGoto {
            signed,
            lhs,
            op,
            rhs,
            target: exit_lbl,
        }) = insts.get(c)
        else {
            continue;
        };
        // Only rotate register or short immediate bounds (`0..=63`) targeting local `.L_*`.
        if !exit_lbl.starts_with(".L_") || matches!(rhs, CmpRhs::Imm(v) if !(0..=63).contains(v)) {
            continue;
        }
        let Some(body_lbl) = insts
            .get(c + 1)
            .and_then(Pi32Inst::local_label)
            .filter(|l| l.starts_with(".L_"))
        else {
            continue;
        };
        let hdr_prefix = &insts[h + 1..c];
        let inv_op = op.invert();

        let mut latches = Vec::new();
        for (l, inst) in insts.iter().enumerate().skip(c + 2) {
            if inst.fn_label().is_some() {
                break;
            }
            if let Pi32Inst::Goto(tgt) = inst
                && tgt == hdr_lbl
            {
                latches.push(l);
            }
        }
        if !hdr_prefix.is_empty() && latches.len() != 1 {
            continue;
        }
        for l in latches {
            let falls_through_to_exit =
                insts.get(l + 1).and_then(Pi32Inst::label_name) == Some(exit_lbl.as_str());
            let mut rep = hdr_prefix.to_vec();
            rep.push(Pi32Inst::CondGoto {
                signed: *signed,
                lhs: *lhs,
                op: inv_op,
                rhs: *rhs,
                target: body_lbl.to_string(),
            });
            if !falls_through_to_exit {
                rep.push(Pi32Inst::Goto(exit_lbl.clone()));
            }
            replacements.push((l, rep));
        }
    }

    if replacements.is_empty() {
        return;
    }
    replacements.sort_unstable_by_key(|(idx, _)| *idx);
    replacements.dedup_by_key(|(idx, _)| *idx);

    let mut out: Vec<Pi32Inst> = Vec::with_capacity(insts.len() + replacements.len());
    let mut rep_idx = 0usize;
    for (idx, inst) in insts.drain(..).enumerate() {
        if rep_idx < replacements.len() && replacements[rep_idx].0 == idx {
            out.extend(replacements[rep_idx].1.iter().cloned());
            rep_idx += 1;
        } else {
            out.push(inst);
        }
    }
    *insts = out;
}

/// A header instruction that can be duplicated at the loop latch: no label, branch,
/// call, return, predicated block, directive, or trivia.
fn is_plain_hdr_inst(inst: &Pi32Inst) -> bool {
    !inst.is_trivia() && !inst.is_control()
}
