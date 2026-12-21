use std::collections::HashSet;

use crate::lir::{ControlFlow, LirInst, LirItem, StackEffect};

use super::is_outlinable;

/// An already-emitted outliner helper from Resident, an ancestor overlay, or a co-resident
/// primary overlay blob that descendant/secondary blobs can call at 0 B helper cost (#853).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalOutliner {
    pub sym: String,
    pub seq: Vec<LirInst>,
}

/// Extracts reusable `__aun_out_*` helper bodies from already-compiled LIR `items` (#853).
/// Excludes inline-arg helpers (`{helper_prefix}ia_*`), fallthrough helpers, and any helper
/// whose body contains non-outlinable instructions or unbalanced SP adjustments.
pub fn extract_outliner_catalog(
    items: &[LirItem],
    helper_prefix: &str,
    forbidden_calls: &HashSet<String>,
) -> Vec<ExternalOutliner> {
    let ia_prefix = format!("{helper_prefix}ia_");
    let mut out = Vec::new();
    let mut seen_seqs: HashSet<Vec<LirInst>> = HashSet::new();
    let mut i = 0usize;
    while i < items.len() {
        let LirItem::Label(ref lbl) = items[i] else {
            i += 1;
            continue;
        };
        if !lbl.starts_with(helper_prefix) || lbl.starts_with(&ia_prefix) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        let mut seq: Vec<LirInst> = Vec::new();
        let mut depth: i32 = 0;
        let mut ok = false;
        while j < items.len() {
            match &items[j] {
                LirItem::Blank | LirItem::Comment(_) => {
                    j += 1;
                }
                LirItem::Inst(LirInst::Ret(None)) => {
                    ok = depth == 0 && !seq.is_empty();
                    j += 1;
                    break;
                }
                LirItem::Inst(LirInst::Jp { cond: None, target }) => {
                    if depth == 0
                        && !target.starts_with("__aun_out_")
                        && !target.starts_with("__aun_jt_")
                        && !target.starts_with('.')
                        && !forbidden_calls.contains(target.as_str())
                    {
                        seq.push(LirInst::Call {
                            cond: None,
                            target: target.clone(),
                        });
                        ok = true;
                    }
                    j += 1;
                    break;
                }
                LirItem::Inst(inst) => {
                    if !is_outlinable(inst, forbidden_calls) {
                        break;
                    }
                    let effects = inst.effects();
                    let delta = if effects.flow != ControlFlow::Next {
                        Some(0)
                    } else {
                        match effects.stack {
                            StackEffect::Adjust(d) => Some(-i32::from(d)),
                            StackEffect::Assign
                            | StackEffect::Unknown
                            | StackEffect::ConditionalAdjust(_) => None,
                        }
                    };
                    let Some(d) = delta else {
                        break;
                    };
                    depth += d;
                    if depth < 0 || seq.len() >= 16 {
                        break;
                    }
                    seq.push(inst.clone());
                    j += 1;
                }
                _ => break,
            }
        }
        if ok && seq.len() >= 2 && seq.len() <= 16 {
            let seq_bytes: usize = seq.iter().map(LirInst::byte_len).sum();
            if seq_bytes >= 4 && seen_seqs.insert(seq.clone()) {
                out.push(ExternalOutliner {
                    sym: lbl.clone(),
                    seq,
                });
            }
        }
        i = j.max(i + 1);
    }
    out
}
