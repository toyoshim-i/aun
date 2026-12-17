//! Coalescing of adjacent `with bank(...)` regions in the same `bank_group` (#673).
//!
//! 1. Same-block coalescing: `BankExit(G, R, E); <bank-transparent ops>; BankEnter(G, B, D)`
//!    switches directly to `B` without restoring `R` or pulsing `ei; di` (when `!E || D`).
//! 2. Loop-level hoisting: when a simple loop body wraps its work in `BankEnter(G, ..., D)`
//!    through `BankExit(G, R, D)` with only bank-transparent loop control outside the region,
//!    hoist `CriticalEnter` (`di`) to the preheader and `BankExit` to the unique exit block so
//!    iterations switch directly between banks and restore the default bank once after the loop.

use crate::cfg::Cfg;
use crate::{ArithMode, BlockId, IrBinOp, IrFunction, IrInst, IrProgram, Terminator};
use std::collections::HashMap;

/// Returns `true` when `inst` cannot touch banked memory, cannot invoke calls/asm/I/O,
/// and cannot trap, so it is safe to execute across a bank switch or `di` region.
fn is_bank_transparent(inst: &IrInst) -> bool {
    match inst {
        IrInst::ConstInt { .. }
        | IrInst::ConstBool { .. }
        | IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::AddrFn { .. }
        | IrInst::FieldAddr { .. }
        | IrInst::IndexAddr { .. }
        | IrInst::LoadLocal { .. }
        | IrInst::StoreLocal { .. }
        | IrInst::UnOp { .. }
        | IrInst::Cast { .. }
        | IrInst::Select { .. }
        | IrInst::Phi { .. } => true,
        IrInst::BinOp { op, mode, .. } => match op {
            IrBinOp::Eq
            | IrBinOp::Ne
            | IrBinOp::Lt
            | IrBinOp::Le
            | IrBinOp::Gt
            | IrBinOp::Ge
            | IrBinOp::BitAnd
            | IrBinOp::BitOr
            | IrBinOp::BitXor
            | IrBinOp::Shl
            | IrBinOp::Shr => true,
            IrBinOp::Div | IrBinOp::Rem => false,
            _ => matches!(mode, ArithMode::Wrapping | ArithMode::Saturating),
        },
        _ => false,
    }
}

/// Coalesces adjacent `BankExit` + `BankEnter` pairs on the same `bank_group` within a BB.
fn coalesce_bb_banks(func: &mut IrFunction) -> bool {
    let mut changed = false;
    for bb in &mut func.blocks {
        let mut i = 0usize;
        while i < bb.insts.len() {
            let (exit_group, restore_ei) = match &bb.insts[i] {
                IrInst::BankExit {
                    group, restore_ei, ..
                } => (group.clone(), *restore_ei),
                _ => {
                    i += 1;
                    continue;
                }
            };
            // Scan forward across bank-transparent instructions for an immediately following
            // `BankEnter` on the same group.
            let mut j = i + 1;
            while j < bb.insts.len() && is_bank_transparent(&bb.insts[j]) {
                j += 1;
            }
            if j < bb.insts.len()
                && let IrInst::BankEnter {
                    group: enter_group,
                    needs_di,
                    ..
                } = &mut bb.insts[j]
                && *enter_group == exit_group
                && (!restore_ei || *needs_di)
            {
                if restore_ei {
                    *needs_di = false;
                }
                bb.insts.remove(i);
                changed = true;
                continue;
            }
            i += 1;
        }
    }
    changed
}

/// Hoists `needs_di` (`CriticalEnter`) to the preheader edge and `BankExit` to the loop exit edge
/// for simple 1-block (rotated) or 2-block loops whose non-banked instructions are bank-transparent.
fn hoist_loop_bank_exits(func: &mut IrFunction) -> bool {
    let cfg = Cfg::build(func);
    let loops = cfg.natural_loops();
    if loops.is_empty() {
        return false;
    }

    let mut changed = false;
    let mut next_bb_id = func.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;

    for lp in loops {
        let id_to_idx: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
        for bb in &func.blocks {
            match bb.term {
                Terminator::Goto(t) => preds.entry(t).or_default().push(bb.id),
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    preds.entry(then_bb).or_default().push(bb.id);
                    if else_bb != then_bb {
                        preds.entry(else_bb).or_default().push(bb.id);
                    }
                }
                Terminator::Return(_) | Terminator::Unreachable => {}
            }
        }

        let (hdr_idx, body_idx, exit_src_idx, exit_id) = if lp.body.len() == 1
            && lp.header == lp.latch
        {
            let Some(&bidx) = id_to_idx.get(&lp.header) else {
                continue;
            };
            let exit_id = match func.blocks[bidx].term {
                Terminator::Branch {
                    then_bb, else_bb, ..
                } if then_bb == lp.header && else_bb != lp.header => else_bb,
                Terminator::Branch {
                    then_bb, else_bb, ..
                } if else_bb == lp.header && then_bb != lp.header => then_bb,
                _ => continue,
            };
            (bidx, bidx, bidx, exit_id)
        } else if lp.body.len() == 2 && lp.header != lp.latch {
            let body_id = lp.latch;
            let (Some(&hidx), Some(&bidx)) = (id_to_idx.get(&lp.header), id_to_idx.get(&body_id))
            else {
                continue;
            };
            let exit_id = match func.blocks[hidx].term {
                Terminator::Branch {
                    then_bb, else_bb, ..
                } if then_bb == body_id && else_bb != body_id => else_bb,
                Terminator::Branch {
                    then_bb, else_bb, ..
                } if else_bb == body_id && then_bb != body_id => then_bb,
                _ => continue,
            };
            if !matches!(func.blocks[bidx].term, Terminator::Goto(t) if t == lp.header) {
                continue;
            }
            if !func.blocks[hidx].insts.iter().all(is_bank_transparent) {
                continue;
            }
            (hidx, bidx, hidx, exit_id)
        } else {
            continue;
        };

        if !id_to_idx.contains_key(&exit_id) {
            continue;
        }
        let hdr_preds = preds.get(&lp.header).map_or(&[][..], Vec::as_slice);
        let outside_preds: Vec<BlockId> = hdr_preds
            .iter()
            .copied()
            .filter(|p| !lp.body.contains(p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let pre_id = outside_preds[0];
        let Some(&pre_idx) = id_to_idx.get(&pre_id) else {
            continue;
        };

        // Inspect `body`: find first `BankEnter` and last `BankExit` on a single group `G`,
        // with no inner `BankExit` or other-group/critical ops, and only bank-transparent
        // instructions before `first_enter` and after `last_exit`.
        let body_insts = &func.blocks[body_idx].insts;
        let Some(first_enter) = body_insts
            .iter()
            .position(|inst| matches!(inst, IrInst::BankEnter { .. }))
        else {
            continue;
        };
        let Some(last_exit) = body_insts
            .iter()
            .rposition(|inst| matches!(inst, IrInst::BankExit { .. }))
        else {
            continue;
        };
        if first_enter >= last_exit {
            continue;
        }
        let (group, needs_di) = match &body_insts[first_enter] {
            IrInst::BankEnter {
                group, needs_di, ..
            } => (group.clone(), *needs_di),
            _ => continue,
        };
        let (exit_group, restore_banks, restore_ei) = match &body_insts[last_exit] {
            IrInst::BankExit {
                group,
                restore_banks,
                restore_ei,
            } => (group.clone(), restore_banks.clone(), *restore_ei),
            _ => continue,
        };
        if group != exit_group || needs_di != restore_ei {
            continue;
        }
        if !body_insts[..first_enter].iter().all(is_bank_transparent)
            || !body_insts[last_exit + 1..].iter().all(is_bank_transparent)
        {
            continue;
        }
        let inner_ok = body_insts[first_enter + 1..last_exit]
            .iter()
            .all(|inst| match inst {
                IrInst::BankEnter {
                    group: g,
                    needs_di: d,
                    ..
                } => *g == group && !*d,
                IrInst::BankExit { .. } | IrInst::CriticalEnter | IrInst::CriticalExit => false,
                _ => true,
            });
        if !inner_ok {
            continue;
        }

        // Hoist `CriticalEnter` onto `pre_id -> lp.header` edge (if `needs_di`).
        if needs_di {
            if matches!(func.blocks[pre_idx].term, Terminator::Goto(t) if t == lp.header) {
                func.blocks[pre_idx].insts.push(IrInst::CriticalEnter);
            } else {
                let pre_bank_id = next_bb_id;
                next_bb_id += 1;
                match &mut func.blocks[pre_idx].term {
                    Terminator::Branch {
                        then_bb, else_bb, ..
                    } => {
                        if *then_bb == lp.header {
                            *then_bb = pre_bank_id;
                        }
                        if *else_bb == lp.header {
                            *else_bb = pre_bank_id;
                        }
                    }
                    _ => continue,
                }
                for inst in &mut func.blocks[hdr_idx].insts {
                    if let IrInst::Phi { incoming, .. } = inst {
                        for (pred, _) in incoming {
                            if *pred == pre_id {
                                *pred = pre_bank_id;
                            }
                        }
                    }
                }
                func.blocks.insert(
                    hdr_idx,
                    crate::BasicBlock {
                        id: pre_bank_id,
                        insts: vec![IrInst::CriticalEnter],
                        term: Terminator::Goto(lp.header),
                    },
                );
            }
        }

        // Recompute indices after potential preheader insertion.
        let new_body_idx = func.blocks.iter().position(|b| b.id == lp.latch).unwrap();
        let new_exit_src_idx = func.blocks.iter().position(|b| b.id == lp.header).unwrap();
        let _ = exit_src_idx;
        let new_exit_idx = func.blocks.iter().position(|b| b.id == exit_id).unwrap();

        if needs_di
            && let IrInst::BankEnter { needs_di: d, .. } =
                &mut func.blocks[new_body_idx].insts[first_enter]
        {
            *d = false;
        }
        func.blocks[new_body_idx].insts.remove(last_exit);

        let bank_exit_inst = IrInst::BankExit {
            group,
            restore_banks,
            restore_ei,
        };
        let exit_preds = preds.get(&exit_id).map_or(&[][..], Vec::as_slice);
        if exit_preds.len() == 1 {
            let insert_pos = func.blocks[new_exit_idx]
                .insts
                .iter()
                .take_while(|i| matches!(i, IrInst::Phi { .. }))
                .count();
            func.blocks[new_exit_idx]
                .insts
                .insert(insert_pos, bank_exit_inst);
        } else {
            let post_bank_id = next_bb_id;
            next_bb_id += 1;
            let exit_src_id = func.blocks[new_exit_src_idx].id;
            match &mut func.blocks[new_exit_src_idx].term {
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    if *then_bb == exit_id {
                        *then_bb = post_bank_id;
                    }
                    if *else_bb == exit_id {
                        *else_bb = post_bank_id;
                    }
                }
                _ => unreachable!(),
            }
            for inst in &mut func.blocks[new_exit_idx].insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    for (pred, _) in incoming {
                        if *pred == exit_src_id {
                            *pred = post_bank_id;
                        }
                    }
                }
            }
            func.blocks.insert(
                new_exit_idx,
                crate::BasicBlock {
                    id: post_bank_id,
                    insts: vec![bank_exit_inst],
                    term: Terminator::Goto(exit_id),
                },
            );
        }
        changed = true;
    }

    changed
}

/// Coalesces adjacent `with bank(...)` regions of the same `bank_group` across the program (#673).
pub fn coalesce_bank_regions(program: &mut IrProgram) -> bool {
    let mut changed = false;
    for func in &mut program.functions {
        if func.blocks.is_empty() {
            continue;
        }
        let has_bank = func.blocks.iter().any(|bb| {
            bb.insts
                .iter()
                .any(|i| matches!(i, IrInst::BankEnter { .. } | IrInst::BankExit { .. }))
        });
        if !has_bank {
            continue;
        }
        changed |= coalesce_bb_banks(func);
        changed |= hoist_loop_bank_exits(func);
    }
    changed
}
