//! Local slots that hold a changing pointer, as candidates for address registers.

use super::regalloc::inst_use_allows_areg;
use crate::layout::type_size;
use aun_ir::cfg::Cfg;
use aun_ir::{BasicBlock, IrBinOp, IrFunction, IrInst, IrProgram, IrType, SlotId, ValueId};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Local slots that hold a changing pointer, such as one stepped through an array by a loop: every
/// loaded value is used as an address, moved by an offset, or compared. Mapped to the loaded values.
pub(super) fn pointer_slots(
    program: &IrProgram,
    f: &IrFunction,
    must_be_in_ram: &HashSet<ValueId>,
) -> Vec<(SlotId, Vec<ValueId>)> {
    let escaped = f.escaped_locals();
    let is_word = |ty: &IrType| type_size(program, ty) == 4;
    let mut slot_of: HashMap<ValueId, SlotId> = HashMap::new();
    let mut loads: BTreeMap<SlotId, Vec<ValueId>> = BTreeMap::new();
    let mut bad: HashSet<SlotId> = HashSet::new();
    for inst in f.blocks.iter().flat_map(|bb| &bb.insts) {
        match inst {
            IrInst::LoadLocal { dst, slot, ty } => {
                slot_of.insert(*dst, *slot);
                loads.entry(*slot).or_default().push(*dst);
                let candidate = *slot as usize >= f.param_count
                    && !escaped.get(*slot as usize).copied().unwrap_or(true)
                    && matches!(ty, IrType::Int(_) | IrType::Ref { .. })
                    && is_word(ty)
                    && !must_be_in_ram.contains(dst);
                if !candidate {
                    bad.insert(*slot);
                }
            }
            IrInst::StoreLocal { slot, ty, .. } if !is_word(ty) => {
                bad.insert(*slot);
            }
            _ => {}
        }
    }
    let mut addressed: HashSet<SlotId> = HashSet::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                let Some(&slot) = slot_of.get(&v) else {
                    return;
                };
                match inst {
                    IrInst::LoadPtr { .. }
                    | IrInst::StorePtr { .. }
                    | IrInst::FieldAddr { .. }
                    | IrInst::IndexAddr { .. }
                        if inst_use_allows_areg(program, inst, v) =>
                    {
                        if !matches!(inst, IrInst::StorePtr { addr, .. } if *addr != v) {
                            addressed.insert(slot);
                        }
                    }
                    IrInst::BinOp {
                        op:
                            IrBinOp::Add
                            | IrBinOp::Sub
                            | IrBinOp::Eq
                            | IrBinOp::Ne
                            | IrBinOp::Lt
                            | IrBinOp::Le
                            | IrBinOp::Gt
                            | IrBinOp::Ge,
                        ..
                    } => {}
                    _ if inst_use_allows_areg(program, inst, v) => {}
                    _ => {
                        bad.insert(slot);
                    }
                }
            });
        }
        bb.term.for_each_use(|v| {
            bad.extend(slot_of.get(&v));
        });
    }
    loads.retain(|slot, _| addressed.contains(slot) && !bad.contains(slot));
    loads.into_iter().collect()
}

/// The blocks that keep `slot` in its register, and whether `is_clobber` strikes while it is live.
pub(super) fn slot_live_blocks(
    f: &IrFunction,
    cfg: &Cfg,
    slot: SlotId,
    is_clobber: impl Fn(&IrInst) -> bool,
) -> (HashSet<usize>, bool) {
    let idx: HashMap<_, _> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    // Live before `insts`, given whether the slot is live after them.
    let live_before = |bi: usize, live_out: bool, crosses: &mut bool| {
        let mut live = live_out;
        for inst in f.blocks[bi].insts.iter().rev() {
            match inst {
                IrInst::StoreLocal { slot: s, .. } if *s == slot => live = false,
                IrInst::LoadLocal { slot: s, .. } if *s == slot => live = true,
                _ => *crosses |= live && is_clobber(inst),
            }
        }
        live
    };
    let touches = |bb: &BasicBlock| {
        bb.insts.iter().any(|inst| {
            matches!(inst, IrInst::StoreLocal { slot: s, .. } | IrInst::LoadLocal { slot: s, .. }
                if *s == slot)
        })
    };
    let mut blocks: HashSet<usize> = (0..f.blocks.len())
        .filter(|&bi| touches(&f.blocks[bi]))
        .collect();
    let mut crosses = false;
    let mut live_out: HashSet<usize> = HashSet::new();
    let mut work: Vec<usize> = blocks.iter().copied().collect();
    // Every block enters `live_out` at most once, so each is visited at most twice.
    while let Some(bi) = work.pop() {
        if live_before(bi, live_out.contains(&bi), &mut crosses) {
            for pred in cfg.preds(f.blocks[bi].id) {
                if let Some(&pi) = idx.get(pred)
                    && live_out.insert(pi)
                {
                    work.push(pi);
                }
            }
        }
    }
    blocks.extend(live_out);
    (blocks, crosses)
}
