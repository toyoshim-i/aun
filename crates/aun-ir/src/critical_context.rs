//! Interprocedural elision of nested `critical { ... }` sections.
//!
//! The front end elides `CriticalEnter`/`CriticalExit` when the enclosing function is known to
//! run with interrupts disabled, but a helper called from an ISR, a `#[requires(di)]` function,
//! or a `critical` block still carries its own pair and would re-enable interrupts on exit.
//! Such calls are redirected to a `#[requires(di)]` clone without the inner pair, so ordinary
//! callers keep the helper unchanged and no interrupt state is saved at run time.
//!
//! Indirect calls (function pointers and machine dispatch) keep their original target.

use crate::{BlockId, IrFunction, IrInst, IrProgram};
use std::collections::{HashMap, HashSet};

fn runs_with_irq_disabled(f: &IrFunction) -> bool {
    f.requires_di || f.is_isr_root()
}

/// Calls `(block index, instruction index, callee)` reached with interrupts disabled.
fn masked_calls(f: &IrFunction) -> Vec<(usize, usize, u32)> {
    let base = runs_with_irq_disabled(f);
    if f.blocks.is_empty()
        || (!base
            && !f
                .blocks
                .iter()
                .flat_map(|bb| &bb.insts)
                .any(|i| matches!(i, IrInst::CriticalEnter)))
    {
        return Vec::new();
    }
    let index: HashMap<BlockId, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, bb)| (bb.id, i))
        .collect();
    let mut calls = Vec::new();
    // Critical scopes are lexical, so every block has one entry state on all incoming edges.
    let mut seen = vec![false; f.blocks.len()];
    let mut work = vec![(0usize, base)];
    while let Some((bi, mut masked)) = work.pop() {
        if std::mem::replace(&mut seen[bi], true) {
            continue;
        }
        let bb = &f.blocks[bi];
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::CriticalEnter => masked = true,
                IrInst::CriticalExit => masked = base,
                IrInst::Call { func, .. } if masked => calls.push((bi, ii, *func)),
                _ => {}
            }
        }
        bb.term.for_each_succ(|succ| {
            if let Some(&si) = index.get(&succ) {
                work.push((si, masked));
            }
        });
    }
    calls
}

/// Functions that may execute `CriticalExit` in themselves or in a direct callee.
fn functions_with_critical(program: &IrProgram) -> HashSet<u32> {
    let mut callers: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut work = Vec::new();
    for f in &program.functions {
        if runs_with_irq_disabled(f) {
            continue;
        }
        for inst in f.blocks.iter().flat_map(|bb| &bb.insts) {
            match inst {
                IrInst::CriticalExit => work.push(f.id),
                IrInst::Call { func, .. } => callers.entry(*func).or_default().push(f.id),
                _ => {}
            }
        }
    }
    let mut reached = HashSet::new();
    while let Some(id) = work.pop() {
        if reached.insert(id)
            && let Some(up) = callers.get(&id)
        {
            work.extend(up);
        }
    }
    reached
}

/// Redirects calls made with interrupts disabled to clones without inner critical sections.
/// Returns the number of clones; at most one is created per original function.
pub fn elide_nested_critical_sections(program: &mut IrProgram) -> usize {
    let critical = functions_with_critical(program);
    if critical.is_empty() {
        return 0;
    }
    let original_count = program.functions.len();
    let mut clones: HashMap<u32, u32> = HashMap::new();
    let mut fi = 0;
    // Appended clones are visited too, which redirects their own calls.
    while fi < program.functions.len() {
        for (bi, ii, callee) in masked_calls(&program.functions[fi]) {
            if !critical.contains(&callee) {
                continue;
            }
            let target = *clones.entry(callee).or_insert_with(|| {
                let id = program.functions.len() as u32;
                let mut clone = program.functions[callee as usize].clone();
                clone.id = id;
                clone.name = format!("{}__di", clone.name);
                clone.is_pub = false;
                clone.is_test = false;
                clone.export_name = None;
                clone.requires_di = true;
                for bb in &mut clone.blocks {
                    bb.insts
                        .retain(|i| !matches!(i, IrInst::CriticalEnter | IrInst::CriticalExit));
                }
                program.functions.push(clone);
                id
            });
            if let IrInst::Call { func, .. } = &mut program.functions[fi].blocks[bi].insts[ii] {
                *func = target;
            }
        }
        fi += 1;
    }
    program.functions.len() - original_count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BasicBlock, Terminator};

    fn call(func: u32) -> IrInst {
        IrInst::Call {
            dst: None,
            func,
            args: vec![],
            site_id: None,
        }
    }

    fn function(id: u32, blocks: Vec<(Vec<IrInst>, Terminator)>) -> IrFunction {
        IrFunction {
            id,
            name: format!("f{id}"),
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
        }
    }

    fn callee(f: &IrFunction, bi: usize, ii: usize) -> u32 {
        match &f.blocks[bi].insts[ii] {
            IrInst::Call { func, .. } => *func,
            other => panic!("expected call, got {other:?}"),
        }
    }

    #[test]
    fn redirects_only_calls_made_with_interrupts_disabled() {
        let ret = || Terminator::Return(None);
        let mut isr = function(0, vec![(vec![call(3)], ret())]);
        isr.interrupt_source = Some("Timer".into());
        let main = function(
            1,
            vec![
                (
                    vec![call(3), IrInst::CriticalEnter, call(2)],
                    Terminator::Goto(1),
                ),
                (vec![call(3), IrInst::CriticalExit, call(3)], ret()),
            ],
        );
        let leaf = function(2, vec![(vec![], ret())]);
        let wrapper = function(3, vec![(vec![call(4)], ret())]);
        let helper = function(
            4,
            vec![(vec![IrInst::CriticalEnter, IrInst::CriticalExit], ret())],
        );
        let mut prog = IrProgram {
            functions: vec![isr, main, leaf, wrapper, helper],
            ..Default::default()
        };
        assert_eq!(elide_nested_critical_sections(&mut prog), 2);
        let fns = &prog.functions;
        assert_eq!(callee(&fns[0], 0, 0), 5);
        assert_eq!(callee(&fns[1], 0, 0), 3);
        assert_eq!(callee(&fns[1], 0, 2), 2, "helper without critical is kept");
        assert_eq!(callee(&fns[1], 1, 0), 5, "scope spans blocks");
        assert_eq!(callee(&fns[1], 1, 2), 3);
        assert_eq!(callee(&fns[3], 0, 0), 4);
        assert_eq!(callee(&fns[5], 0, 0), 6);
        assert!(fns[5].requires_di && fns[6].requires_di);
        assert!(fns[6].blocks[0].insts.is_empty());
        assert_eq!(fns[4].blocks[0].insts.len(), 2);
        assert_eq!(elide_nested_critical_sections(&mut prog), 0);
    }

    #[test]
    fn recursive_helpers_reuse_one_clone() {
        let ret = || Terminator::Return(None);
        let mut root = function(0, vec![(vec![call(1)], ret())]);
        root.requires_di = true;
        let rec = function(
            1,
            vec![(
                vec![IrInst::CriticalEnter, IrInst::CriticalExit, call(1)],
                ret(),
            )],
        );
        let mut prog = IrProgram {
            functions: vec![root, rec],
            ..Default::default()
        };
        assert_eq!(elide_nested_critical_sections(&mut prog), 1);
        assert_eq!(callee(&prog.functions[2], 0, 0), 2);
    }
}
