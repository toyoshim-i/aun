//! Rewrites of address arithmetic into the form that backends fold into addressing modes.

use crate::{ArithMode, IrBinOp, IrFunction, IrInst, IrType, ValueId};
use std::collections::{HashMap, HashSet};

/// Turns `ptr + constant` that is only used as an address into a `FieldAddr`, the form backends
/// fold into a displacement. Strength reduction leaves such sums behind for stepped pointers.
pub fn constant_offsets_to_fields(func: &mut IrFunction, pointer_bytes: u16) {
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    let mut other_uses: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                consts.insert(*dst, *val);
            }
            inst.for_each_use(|v| {
                let is_address = match inst {
                    IrInst::LoadPtr { .. } => true,
                    IrInst::StorePtr { val, .. } => *val != v,
                    IrInst::FieldAddr { .. } => true,
                    IrInst::IndexAddr { index, .. } => *index != v,
                    _ => false,
                };
                if !is_address {
                    other_uses.insert(v);
                }
            });
        }
        bb.term.for_each_use(|v| {
            other_uses.insert(v);
        });
    }
    for inst in func.blocks.iter_mut().flat_map(|bb| &mut bb.insts) {
        if let IrInst::BinOp {
            dst,
            op: IrBinOp::Add,
            mode: ArithMode::Wrapping,
            ty: IrType::Int(ty),
            lhs,
            rhs,
            ..
        } = *inst
            && u16::from(ty.bit_width()) == pointer_bytes * 8
            && !other_uses.contains(&dst)
            && !consts.contains_key(&lhs)
            && let Some(byte_offset) = consts.get(&rhs).and_then(|&c| u16::try_from(c).ok())
        {
            *inst = IrInst::FieldAddr {
                dst,
                base: lhs,
                byte_offset,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BasicBlock, IntType, Terminator};

    #[test]
    fn only_sums_used_as_addresses_become_fields() {
        let u32t = IrType::Int(IntType::U32);
        let konst = |dst, val| IrInst::ConstInt {
            dst,
            ty: u32t.clone(),
            val,
        };
        let add = |dst, rhs| IrInst::BinOp {
            dst,
            op: IrBinOp::Add,
            mode: ArithMode::Wrapping,
            ty: u32t.clone(),
            lhs: 0,
            rhs,
            site_id: 0,
        };
        let load = |dst, addr| IrInst::LoadPtr {
            dst,
            addr,
            ty: u32t.clone(),
            volatile: false,
        };
        let mut func = IrFunction {
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    konst(1, 10),
                    konst(2, 0x1_0000),
                    add(3, 1),
                    add(4, 2),
                    add(5, 1),
                    load(6, 3),
                    load(7, 4),
                    load(8, 5),
                ],
                term: Terminator::Return(Some(5)),
            }],
            ..Default::default()
        };
        constant_offsets_to_fields(&mut func, 4);
        let insts = &func.blocks[0].insts;
        assert!(matches!(
            insts[2],
            IrInst::FieldAddr {
                dst: 3,
                base: 0,
                byte_offset: 10
            }
        ));
        // Too far, and also returned as a number.
        assert!(matches!(insts[3], IrInst::BinOp { dst: 4, .. }));
        assert!(matches!(insts[4], IrInst::BinOp { dst: 5, .. }));
    }
}
