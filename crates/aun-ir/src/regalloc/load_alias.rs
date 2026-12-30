//! Finds `LoadLocal` results that can be read from their slot instead of a separate temporary.

use crate::{BlockId, IrFunction, IrInst, IrType, SlotId, ValueId, cfg::Cfg};
use std::collections::{HashMap, HashSet};

/// Hard cap on `blocks x candidates` bits for the availability sets.
const MAX_STATE_BITS: usize = 1 << 26;

/// Returns loads whose slot still holds the loaded value at every use, on every path.
///
/// This is a forward must-analysis: a load makes its value available and any store to the same
/// slot kills it. Slots whose address is taken and values used by phis are excluded. The caller
/// must keep the slot live up to the uses of the aliased value and, for recursive functions,
/// account for frames that are overwritten by nested calls.
pub fn stable_local_loads(
    func: &IrFunction,
    eligible: impl Fn(ValueId, SlotId, &IrType) -> bool,
) -> HashMap<ValueId, SlotId> {
    let mut addr_taken: HashSet<SlotId> = HashSet::new();
    let mut phi_used: HashSet<ValueId> = HashSet::new();
    for inst in func.blocks.iter().flat_map(|bb| &bb.insts) {
        match inst {
            IrInst::AddrLocal { slot, .. } => {
                addr_taken.insert(*slot);
            }
            IrInst::Phi { .. } => inst.for_each_use(|v| {
                phi_used.insert(v);
            }),
            _ => {}
        }
    }
    let mut cands: Vec<(ValueId, SlotId)> = Vec::new();
    let mut cand_of: HashMap<ValueId, usize> = HashMap::new();
    let mut by_slot: HashMap<SlotId, Vec<usize>> = HashMap::new();
    for inst in func.blocks.iter().flat_map(|bb| &bb.insts) {
        if let IrInst::LoadLocal { dst, slot, ty } = inst
            && !addr_taken.contains(slot)
            && !phi_used.contains(dst)
            && eligible(*dst, *slot, ty)
        {
            cand_of.insert(*dst, cands.len());
            by_slot.entry(*slot).or_default().push(cands.len());
            cands.push((*dst, *slot));
        }
    }
    let n_blocks = func.blocks.len();
    if cands.is_empty() || cands.len().saturating_mul(n_blocks) > MAX_STATE_BITS {
        return HashMap::new();
    }

    let step = |state: &mut [u64], inst: &IrInst| match inst {
        IrInst::StoreLocal { slot, .. } => {
            for &c in by_slot.get(slot).into_iter().flatten() {
                state[c / 64] &= !(1 << (c % 64));
            }
        }
        IrInst::LoadLocal { dst, .. } => {
            if let Some(&c) = cand_of.get(dst) {
                state[c / 64] |= 1 << (c % 64);
            }
        }
        _ => {}
    };

    let cfg = Cfg::build(func);
    let index: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, bb)| (bb.id, i))
        .collect();
    // `None` is the optimistic "not reached yet" state; bits only ever get cleared.
    let mut at_entry: Vec<Option<Vec<u64>>> = vec![None; n_blocks];
    at_entry[0] = Some(vec![0; cands.len().div_ceil(64)]);
    let mut work: Vec<usize> = vec![0];
    while let Some(bi) = work.pop() {
        let mut state = at_entry[bi].clone().expect("queued blocks are reached");
        for inst in &func.blocks[bi].insts {
            step(&mut state, inst);
        }
        for succ in cfg.succs(func.blocks[bi].id) {
            let Some(&si) = index.get(succ) else { continue };
            let changed = match &mut at_entry[si] {
                Some(cur) => {
                    let mut changed = false;
                    for (c, s) in cur.iter_mut().zip(&state) {
                        changed |= *c & !s != 0;
                        *c &= s;
                    }
                    changed
                }
                slot => {
                    *slot = Some(state.clone());
                    true
                }
            };
            if changed {
                work.push(si);
            }
        }
    }

    let mut stable = vec![true; cands.len()];
    for (bi, bb) in func.blocks.iter().enumerate() {
        let Some(mut state) = at_entry[bi].take() else {
            continue;
        };
        let mut check = |state: &[u64], v: ValueId| {
            if let Some(&c) = cand_of.get(&v)
                && state[c / 64] & (1 << (c % 64)) == 0
            {
                stable[c] = false;
            }
        };
        for inst in &bb.insts {
            inst.for_each_use(|v| check(&state, v));
            step(&mut state, inst);
        }
        bb.term.for_each_use(|v| check(&state, v));
    }
    cands
        .into_iter()
        .zip(stable)
        .filter_map(|(cand, ok)| ok.then_some(cand))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BasicBlock, IntType, Terminator};

    const U8: IrType = IrType::Int(IntType::U8);

    fn load(dst: ValueId, slot: SlotId) -> IrInst {
        IrInst::LoadLocal { dst, slot, ty: U8 }
    }
    fn store(slot: SlotId, val: ValueId) -> IrInst {
        IrInst::StoreLocal { slot, val, ty: U8 }
    }
    fn aliases(blocks: Vec<(Vec<IrInst>, Terminator)>) -> Vec<ValueId> {
        let func = IrFunction {
            blocks: blocks
                .into_iter()
                .enumerate()
                .map(|(i, (insts, term))| BasicBlock {
                    id: i as BlockId,
                    insts,
                    term,
                })
                .collect(),
            ..Default::default()
        };
        let mut v: Vec<_> = stable_local_loads(&func, |_, _, _| true)
            .into_keys()
            .collect();
        v.sort_unstable();
        v
    }

    #[test]
    fn stores_invalidate_only_later_uses() {
        // v1 is copied before s0 changes; v2 is still used afterwards.
        let ret = |v| Terminator::Return(Some(v));
        assert_eq!(
            aliases(vec![(vec![load(1, 0), store(1, 1), store(0, 9)], ret(9))]),
            vec![1]
        );
        assert_eq!(
            aliases(vec![(vec![load(2, 0), store(0, 9)], ret(2))]),
            Vec::<ValueId>::new()
        );
        let addr = IrInst::AddrLocal { dst: 5, slot: 0 };
        assert!(aliases(vec![(vec![load(1, 0), addr], ret(1))]).is_empty());
    }

    #[test]
    fn requires_every_path_to_preserve_the_slot() {
        let branch = Terminator::Branch {
            cond: 9,
            then_bb: 1,
            else_bb: 2,
        };
        let diamond = |arm: Vec<IrInst>| {
            aliases(vec![
                (vec![load(1, 0)], branch.clone()),
                (arm, Terminator::Goto(2)),
                (vec![], Terminator::Return(Some(1))),
            ])
        };
        assert_eq!(diamond(vec![]), vec![1]);
        assert!(diamond(vec![store(0, 9)]).is_empty());
        // The back edge carries the store to a use in the loop body.
        let looped = aliases(vec![
            (vec![load(1, 0)], Terminator::Goto(1)),
            (vec![store(1, 1), store(0, 9)], Terminator::Goto(1)),
        ]);
        assert!(looped.is_empty());
    }
}
