//! Split scalar slots around a loop when only a sibling path takes their address (#520).
use crate::{BasicBlock, IrFunction, IrInst, IrType, SlotId, Terminator, cfg::Cfg};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn split(f: &mut IrFunction) {
    if !f
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| matches!(i, IrInst::AddrLocal { .. }))
    {
        return;
    }
    let mut done_headers = BTreeSet::new();
    loop {
        let cfg = Cfg::build(f);
        let mut did_split = false;
        for lp in cfg.natural_loops() {
            if !done_headers.insert(lp.header) {
                continue;
            }
            let mut outside = cfg.preds(lp.header).iter().filter(|p| !lp.body.contains(p));
            let Some(&pre) = outside.next() else { continue };
            if outside.next().is_some()
                || lp
                    .body
                    .iter()
                    .any(|&b| b != lp.header && cfg.preds(b).iter().any(|p| !lp.body.contains(p)))
            {
                continue;
            }
            // A pointer produced before the loop might still alias the slot, even in a call.
            let mut before = BTreeSet::new();
            let mut work = vec![lp.header];
            while let Some(b) = work.pop() {
                if before.insert(b) {
                    work.extend_from_slice(cfg.preds(b));
                }
            }
            let mut taken = BTreeSet::new();
            let mut blocked = BTreeSet::new();
            let mut writes = BTreeSet::new();
            let mut reads = BTreeSet::new();
            let mut edges = BTreeSet::new();
            let mut has_inline_asm = false;
            for bb in &f.blocks {
                let inside = lp.body.contains(&bb.id);
                if inside {
                    for &to in cfg.succs(bb.id) {
                        if !lp.body.contains(&to) {
                            edges.insert((bb.id, to));
                        }
                    }
                }
                for inst in &bb.insts {
                    match inst {
                        IrInst::AddrLocal { slot, .. } => {
                            taken.insert(*slot);
                            if before.contains(&bb.id) {
                                blocked.insert(*slot);
                            }
                        }
                        IrInst::StoreLocal { slot, .. } if inside => {
                            writes.insert(*slot);
                        }
                        IrInst::LoadLocal { slot, .. } if inside => {
                            reads.insert(*slot);
                        }
                        IrInst::InlineAsm { .. } if inside => {
                            has_inline_asm = true;
                        }
                        _ => {}
                    }
                }
            }
            if has_inline_asm || edges.is_empty() || edges.len() > 4 {
                continue;
            }
            let mut map = BTreeMap::new();
            for slot in taken {
                if blocked.contains(&slot) || !writes.contains(&slot) || !reads.contains(&slot) {
                    continue;
                }
                let mut local = f.locals[slot as usize].clone();
                if !matches!(local.ty, IrType::Int(_)) {
                    continue;
                }
                local.id = f.locals.len() as SlotId;
                local.name.push_str("$loop");
                map.insert(slot, (local.id, local.ty.clone()));
                f.locals.push(local);
            }
            if map.is_empty() {
                continue;
            }
            let mut copies = |out: &mut Vec<IrInst>, enter: bool| {
                for (&orig, &(shadow, ref ty)) in &map {
                    let (src, dest) = if enter {
                        (orig, shadow)
                    } else {
                        (shadow, orig)
                    };
                    let dst = f.next_val;
                    f.next_val += 1;
                    out.push(IrInst::LoadLocal {
                        dst,
                        slot: src,
                        ty: ty.clone(),
                    });
                    out.push(IrInst::StoreLocal {
                        slot: dest,
                        val: dst,
                        ty: ty.clone(),
                    });
                }
            };
            for bb in &mut f.blocks {
                if bb.id == pre {
                    copies(&mut bb.insts, true);
                }
                if lp.body.contains(&bb.id) {
                    for inst in &mut bb.insts {
                        if let IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. } =
                            inst
                            && let Some((s, _)) = map.get(slot)
                        {
                            *slot = *s;
                        }
                    }
                }
            }
            for (from, to) in edges {
                let id = f.blocks.iter().map(|b| b.id).max().unwrap() + 1;
                for bb in &mut f.blocks {
                    if bb.id == from {
                        match &mut bb.term {
                            Terminator::Goto(t) => *t = id,
                            Terminator::Branch {
                                then_bb, else_bb, ..
                            } => {
                                if *then_bb == to {
                                    *then_bb = id;
                                }
                                if *else_bb == to {
                                    *else_bb = id;
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                    if bb.id == to {
                        for inst in &mut bb.insts {
                            if let IrInst::Phi { incoming, .. } = inst {
                                for (p, _) in incoming {
                                    if *p == from {
                                        *p = id;
                                    }
                                }
                            }
                        }
                    }
                }
                let mut insts = vec![];
                copies(&mut insts, false);
                f.blocks.push(BasicBlock {
                    id,
                    insts,
                    term: Terminator::Goto(to),
                });
            }
            did_split = true;
            break;
        }
        if !did_split {
            break;
        }
    }
}
