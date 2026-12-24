//! Reserve X across a single-latch loop whose body cannot clobber it.
use aun_ir::*;
use std::collections::HashMap;

pub(super) struct Counter {
    pub header: BlockId,
    pub body: BlockId,
    pub exit: BlockId,
    pub slot: SlotId,
    pub value: ValueId,
    pub step: ValueId,
    pub limit: u8,
    pub down: bool,
}

pub(super) fn find(
    f: &IrFunction,
    constants: &HashMap<ValueId, (u64, u16)>,
    uses: &HashMap<ValueId, usize>,
) -> Vec<Counter> {
    let cfg = cfg::Cfg::build(f);
    let blocks: HashMap<_, _> = f.blocks.iter().map(|b| (b.id, b)).collect();
    let mut loads = HashMap::new();
    for inst in f.blocks.iter().flat_map(|b| &b.insts) {
        if let IrInst::LoadLocal { slot, .. } | IrInst::AddrLocal { slot, .. } = inst {
            *loads.entry(*slot).or_insert(0) += 1;
        }
    }
    let mut result = Vec::new();
    for header in &f.blocks {
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = header.term
        else {
            continue;
        };
        let [
            IrInst::LoadLocal {
                slot,
                dst: value,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::BinOp {
                dst, op, lhs, rhs, ..
            },
        ] = header.insts.as_slice()
        else {
            continue;
        };
        if *dst != cond || lhs != value || loads.get(slot) != Some(&1) || uses.get(dst) != Some(&1)
        {
            continue;
        }
        let Some(&(limit, 1)) = constants.get(rhs) else {
            continue;
        };
        let down = matches!(op, IrBinOp::Ne | IrBinOp::Gt) && limit == 0;
        if !down && *op != IrBinOp::Lt {
            continue;
        }
        let body = blocks[&then_bb];
        if cfg.preds(then_bb) != [header.id]
            || !matches!(body.term,Terminator::Goto(t) if t==header.id)
        {
            continue;
        }
        let [
            prefix @ ..,
            IrInst::BinOp {
                dst: step,
                op: inc,
                lhs: old,
                rhs: one,
                mode: ArithMode::Wrapping,
                ..
            },
            IrInst::StoreLocal { slot: s, val, .. },
        ] = body.insts.as_slice()
        else {
            continue;
        };
        if s != slot
            || old != value
            || step != val
            || uses.get(step) != Some(&1)
            || *inc != if down { IrBinOp::Sub } else { IrBinOp::Add }
            || constants.get(one) != Some(&(1, 1))
        {
            continue;
        }
        // Only accept operations whose lowering never uses X or calls a helper.
        if !prefix.iter().all(|inst| match inst {
            IrInst::ConstInt { .. }
            | IrInst::ConstBool { .. }
            | IrInst::AddrGlobal { .. }
            | IrInst::AddrLocal { .. }
            | IrInst::FieldAddr { .. }
            | IrInst::LoadPtr { .. }
            | IrInst::StorePtr { .. }
            | IrInst::LoadLocal { .. }
            | IrInst::Cast { .. }
            | IrInst::IndexAddr { elem_size: 1, .. } => true,
            IrInst::StoreLocal { slot: s, .. } => s != slot,
            IrInst::BinOp { op, .. } => matches!(
                op,
                IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor
            ),
            _ => false,
        }) {
            continue;
        }
        let mut local_uses = 2;
        for inst in prefix {
            inst.for_each_use(|v| local_uses += usize::from(v == *value));
        }
        if uses.get(value) != Some(&local_uses) {
            continue;
        }
        result.push(Counter {
            header: header.id,
            body: then_bb,
            exit: else_bb,
            slot: *slot,
            value: *value,
            step: *step,
            limit: limit as u8,
            down,
        });
    }
    result
}
