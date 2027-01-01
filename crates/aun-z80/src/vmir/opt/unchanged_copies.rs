//! Reads a value from its original instead of from a copy made while the original lives on.
//!
//! [`super::propagate_single_def_copies`] needs a single definition on both sides, so the copy
//! `p = cursor` of a loop variable survives it. When the variable neither changes nor ends before
//! the last use of the copy, the copy only occupies a second register.

use super::*;
use crate::vmir::liveness::{VmirCfg, VmirLiveness};
use std::collections::HashSet;

/// Copies of copies resolved, one level per round.
const MAX_ROUNDS: usize = 3;

pub(super) fn read_unchanged_originals(func: &mut VmirFunction) {
    for _ in 0..MAX_ROUNDS {
        if !merge_round(func) {
            break;
        }
    }
}

fn merge_round(func: &mut VmirFunction) -> bool {
    let (_, defs) = compute_vreg_use_def_counts(func);
    let (mut classes, conflict) = infer_operand_eff_classes(func);
    let params: HashSet<VReg> = func.entry_params.iter().map(|p| p.0).collect();
    let usable = |v: VReg| {
        let i = v.0 as usize;
        let info = &func.vregs[i];
        !info.unspillable
            && !conflict[i]
            && !is_pinned_reg_class(info.class)
            && !is_pinned_reg_class(classes[i])
    };
    let mut copies: HashMap<VReg, VReg> = HashMap::new();
    for bb in &func.blocks {
        let mut volatile = false;
        for inst in &bb.insts {
            match inst {
                VmirInst::VolatileBegin => volatile = true,
                VmirInst::VolatileEnd => volatile = false,
                _ => {}
            }
            if let Some((_, dst, src)) = mov_info(inst)
                && !volatile
                && dst != src
                && defs[dst.0 as usize] == 1
                && defs[src.0 as usize] > 1
                && !params.contains(&dst)
                && usable(dst)
                && usable(src)
            {
                copies.insert(dst, src);
            }
        }
    }
    if copies.is_empty() {
        return false;
    }
    let vcfg = VmirCfg::build(func);
    let liveness = VmirLiveness::compute(func, &vcfg);
    // Every point where a copy is live must see its original live and unchanged.
    let mut of: HashMap<VReg, Vec<VReg>> = HashMap::new();
    for (&dst, &src) in &copies {
        of.entry(src).or_default().push(dst);
    }
    let mut bad: HashSet<VReg> = HashSet::new();
    for &bi in &vcfg.rpo {
        let bb = &func.blocks[bi];
        let mut live = liveness.live_out[bi].clone();
        for (&dst, &src) in &copies {
            if live.contains(dst.0 as usize) && !live.contains(src.0 as usize) {
                bad.insert(dst);
            }
        }
        let mut changes = |v: VReg, live: &crate::vmir::liveness::BitSet| {
            for &dst in of.get(&v).into_iter().flatten() {
                if live.contains(dst.0 as usize) {
                    bad.insert(dst);
                }
            }
        };
        bb.term.for_each_def(|v| changes(v, &live));
        bb.term.for_each_def(|v| {
            live.remove(v.0 as usize);
        });
        bb.term.for_each_use(|v| {
            live.insert(v.0 as usize);
        });
        for inst in bb.insts.iter().rev() {
            inst.for_each_def(|v| changes(v, &live));
            inst.for_each_def(|v| {
                live.remove(v.0 as usize);
            });
            inst.for_each_use(|v| {
                live.insert(v.0 as usize);
            });
        }
    }
    let mut order: Vec<(VReg, VReg)> = copies.iter().map(|(d, s)| (*d, *s)).collect();
    order.sort_unstable();
    let mut repl: HashMap<VReg, VReg> = HashMap::new();
    for (dst, src) in order {
        let (di, si) = (dst.0 as usize, src.0 as usize);
        let (Some(class), Some(needed)) = (
            func.vregs[si].class.intersect(func.vregs[di].class),
            classes[si].intersect(classes[di]),
        ) else {
            continue;
        };
        if bad.contains(&dst) || is_pinned_reg_class(needed) || needed == RegClass::BcDe16 {
            continue;
        }
        func.vregs[si].class = class;
        classes[si] = needed;
        repl.insert(dst, src);
    }
    if repl.is_empty() {
        return false;
    }
    for bb in &mut func.blocks {
        bb.insts.retain(
            |i| !matches!(mov_info(i), Some((_, dst, src)) if repl.get(&dst) == Some(&src)),
        );
        for inst in &mut bb.insts {
            rewrite_vreg_uses_in_inst(inst, &repl);
        }
        rewrite_vreg_uses_in_term(&mut bb.term, &repl);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `loop { q = p; [p += 1;] store (q + 2); [p += 1;] }`
    fn walk(step_first: bool) -> VmirFunction {
        let mut f = VmirFunction::new(0, "walk", "walk");
        let [p, q] = std::array::from_fn(|_| f.new_vreg(RegClass::Any16));
        let n = f.new_vreg(RegClass::Any8);
        let step = VmirInst::Inc16 { dst: p, src: p };
        let store = VmirInst::StoreInd8 {
            base: q,
            disp: 2,
            src: VOp8::Imm(1),
        };
        let mut body = vec![VmirInst::Mov16 { dst: q, src: p }];
        body.extend(if step_first {
            [step, store]
        } else {
            [store, step]
        });
        let block = |id, insts, term| VmirBlock {
            id: VBlockId(id),
            label: None,
            insts,
            term,
        };
        f.blocks = vec![
            block(
                0,
                vec![
                    VmirInst::Const16 {
                        dst: p,
                        val: SymExpr::Addr(0x8000),
                    },
                    VmirInst::Const8 { dst: n, val: 9 },
                ],
                VmirTerm::Jump(VBlockId(1)),
            ),
            block(
                1,
                body,
                VmirTerm::Djnz {
                    counter_in: n,
                    counter_out: n,
                    target: VBlockId(1),
                    fallthrough: VBlockId(2),
                },
            ),
            block(
                2,
                Vec::new(),
                VmirTerm::Ret {
                    cond: None,
                    vals: Vec::new(),
                },
            ),
        ];
        f
    }

    #[test]
    fn a_copy_of_a_loop_variable_merges_only_while_the_variable_holds() {
        for step_first in [false, true] {
            let mut f = walk(step_first);
            read_unchanged_originals(&mut f);
            let copies = f.blocks[1]
                .insts
                .iter()
                .filter(|i| mov_info(i).is_some())
                .count();
            assert_eq!(copies, usize::from(step_first), "{:?}", f.blocks[1]);
        }
    }
}
