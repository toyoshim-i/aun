//! #517 / #518: jump targets named by code labels held in registers (compiler jump tables and
//! computed jumps into unrolled local blocks).

use super::*;

impl StackDepths<'_> {
    /// Index of a uniquely defined label in the analyzed code.
    pub(super) fn local_label_idx(&self, label: &str) -> Option<usize> {
        if self.duplicates.contains(label) {
            return None;
        }
        self.labels.get(label).copied()
    }

    /// #517: the entries of a `.dw` jump table at `label` (all labels in the analyzed code).
    pub(super) fn jump_table_entries(&self, label: &str) -> Option<Vec<usize>> {
        let start = self.local_label_idx(label)?;
        let words = self.items[start + 1..].iter().find_map(|it| match it {
            LirItem::Label(_) | LirItem::Blank | LirItem::Comment(_) => None,
            LirItem::DataWords(words) => Some(Some(words)),
            _ => Some(None),
        })??;
        words
            .iter()
            .map(|w| match w {
                SymExpr::Sym(s) => self.local_label_idx(s),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .filter(|v| !v.is_empty())
    }

    /// #518: entries of a computed jump into the unrolled block at `start`: the leading run of
    /// stack- and control-neutral instructions (e.g. 8 x `ldi`). Every entry falls through the
    /// rest of the run into the same tail, so all of them reach it at the jump's depth. A run
    /// shorter than two instructions leaves nothing to select and is not resolved.
    pub(super) fn computed_entry_region(&self, start: usize) -> Option<Vec<usize>> {
        const MAX_REGION_INSTS: usize = 256;
        let mut out = Vec::new();
        for (k, item) in self.items.iter().enumerate().skip(start) {
            match item {
                LirItem::Inst(inst) => {
                    let e = inst.effects();
                    let neutral = e.flow == ControlFlow::Next
                        && matches!(e.stack, StackEffect::Adjust(0))
                        && !e.unknown
                        && !self.patched.contains(&k);
                    if !neutral {
                        break;
                    }
                    out.push(k);
                    if out.len() > MAX_REGION_INSTS {
                        return None;
                    }
                }
                LirItem::Label(_)
                | LirItem::Blank
                | LirItem::Comment(_)
                | LirItem::Region(_)
                | LirItem::Equ(..) => {}
                _ => break,
            }
        }
        (out.len() >= 2).then_some(out)
    }
}
