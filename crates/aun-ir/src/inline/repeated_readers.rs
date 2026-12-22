//! Give repeated small read-only calls the leaf budget before their callees expand.
use super::*;

fn is_reader(program: &IrProgram, fid: usize, active: &mut HashSet<usize>) -> bool {
    if !active.insert(fid) {
        return false;
    }
    let result = program.functions.get(fid).is_some_and(|f| {
        !f.blocks.is_empty()
            && f.blocks.iter().all(|bb| {
                bb.insts.iter().all(|inst| match inst {
                    IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::FixedInt { .. }
                    | IrInst::LoadLocal { .. }
                    | IrInst::StoreLocal { .. }
                    | IrInst::AddrGlobal { .. }
                    | IrInst::IndexAddr { .. }
                    | IrInst::FieldAddr { .. }
                    | IrInst::BinOp { .. }
                    | IrInst::UnOp { .. }
                    | IrInst::Cast { .. }
                    | IrInst::Phi { .. }
                    | IrInst::Select { .. }
                    | IrInst::Assert { .. }
                    | IrInst::LoadPtr {
                        volatile: false, ..
                    } => true,
                    IrInst::Call { func, .. } => is_reader(program, *func as usize, active),
                    _ => false,
                })
            })
    });
    active.remove(&fid);
    result
}

pub(super) fn find(program: &IrProgram, policy: &InlinePolicy) -> HashSet<(usize, usize)> {
    let mut out = HashSet::new();
    // Use the wide-target budget; 8-bit code-size policies retain their existing decisions.
    if policy.max_tiny_leaf_insts < 10 {
        return out;
    }
    for (ci, caller) in program.functions.iter().enumerate() {
        if !caller.is_hot && program.fn_opt_goal(caller.id) != OptGoal::Speed {
            continue;
        }
        for bb in &caller.blocks {
            let mut calls: HashMap<usize, Vec<&[ValueId]>> = HashMap::new();
            for inst in &bb.insts {
                if let IrInst::Call { func, args, .. } = inst {
                    calls.entry(*func as usize).or_default().push(args);
                }
            }
            for (callee, args) in calls {
                if args.len() < 2 || args[0].is_empty() {
                    continue;
                }
                let shared =
                    (0..args[0].len()).any(|p| args.iter().all(|a| a.get(p) == args[0].get(p)));
                let reader = is_reader(program, callee, &mut HashSet::new());
                if shared && reader {
                    out.insert((ci, callee));
                }
            }
        }
    }
    out
}
