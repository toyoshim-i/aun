//! Conservative constant register displacement summaries for inline-argument readers.

use super::*;
use crate::lir::{Reg16, RegSet};

impl StackDepths<'_> {
    pub(super) fn register_advance(&self, target: &str, reg: Reg16) -> Option<i32> {
        self.register_advance_inner(target, reg, None, &mut HashSet::new())
    }

    /// #518: like [`Self::register_advance`], but `reg` holds the code label `ctx` on entry, so a
    /// `jp (reg)` before any change to it is followed to that label's targets.
    pub(super) fn register_advance_ctx(
        &self,
        target: &str,
        reg: Reg16,
        ctx: Option<(&str, bool)>,
    ) -> Option<i32> {
        self.register_advance_inner(target, reg, ctx, &mut HashSet::new())
    }

    fn register_advance_inner(
        &self,
        target: &str,
        reg: Reg16,
        ctx: Option<(&str, bool)>,
        active: &mut HashSet<String>,
    ) -> Option<i32> {
        if self.duplicates.contains(target) || !active.insert(target.to_string()) {
            return None;
        }
        let result = (|| {
            let mut work = vec![(*self.labels.get(target)? + 1, 0i32)];
            let mut seen = HashMap::new();
            let mut exit = None;
            while let Some((mut i, mut delta)) = work.pop() {
                loop {
                    if let Some(previous) = seen.insert(i, delta) {
                        if previous != delta {
                            return None;
                        }
                        break;
                    }
                    let inst = match self.items.get(i)? {
                        LirItem::Inst(inst) => inst,
                        LirItem::Label(_)
                        | LirItem::Comment(_)
                        | LirItem::Blank
                        | LirItem::Region(_)
                        | LirItem::Equ(..) => {
                            i += 1;
                            continue;
                        }
                        _ => return None,
                    };
                    if self.patched.contains(&i) {
                        return None;
                    }
                    let effects = inst.effects();
                    // #518: `jp (reg)` while `reg` still holds the entry code label.
                    if let LirInst::JpInd(r) = inst
                        && *r == reg
                        && delta == 0
                        && let Some((lbl, off)) = ctx
                    {
                        let t = self.local_label_idx(lbl)?;
                        let targets = if off {
                            self.computed_entry_region(t)?
                        } else {
                            vec![t]
                        };
                        work.extend(targets.into_iter().map(|t| (t, delta)));
                        break;
                    }
                    match effects.flow {
                        ControlFlow::Call {
                            target,
                            conditional,
                        } => {
                            let target = self.resolve_relocated_target(target).unwrap_or(target);
                            let inner_ctx = ctx.filter(|_| delta == 0);
                            let advance =
                                self.register_advance_inner(target, reg, inner_ctx, active)?;
                            if conditional && advance != 0 {
                                return None;
                            }
                            delta = delta.checked_add(advance)?;
                        }
                        _ => match inst {
                            LirInst::Inc16(r) if *r == reg => delta = delta.checked_add(1)?,
                            LirInst::Dec16(r) if *r == reg => delta = delta.checked_sub(1)?,
                            _ if effects.is_reg_opaque()
                                || effects.writes.intersects(RegSet::r16(reg)) =>
                            {
                                return None;
                            }
                            _ => {}
                        },
                    }
                    match effects.flow {
                        ControlFlow::Next | ControlFlow::Call { .. } => {}
                        ControlFlow::Branch {
                            target,
                            conditional,
                        } => {
                            let target = self.resolve_relocated_target(target).unwrap_or(target);
                            if self.duplicates.contains(target) {
                                return None;
                            }
                            let dest = if let Some(rel) = parse_dot_relative_target(target) {
                                resolve_dot_relative_idx(self.items, i, rel)?
                            } else {
                                *self.labels.get(target)?
                            };
                            work.push((dest, delta));
                            if !conditional {
                                break;
                            }
                        }
                        ControlFlow::Return { conditional } => {
                            if exit.is_some_and(|previous| previous != delta) {
                                return None;
                            }
                            exit = Some(delta);
                            if !conditional {
                                break;
                            }
                        }
                        _ => return None,
                    }
                    i += 1;
                }
            }
            exit
        })();
        active.remove(target);
        result
    }
}
