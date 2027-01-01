//! Reuse of a value that was loaded shortly before, also across a branch.

use super::*;
use crate::vmir::liveness::VmirCfg;

/// Instructions a loaded value may be kept for instead of being read again.
const MAX_REUSE_DIST: usize = 8;

/// Where a load reads from.
#[derive(Clone, PartialEq)]
enum Place {
    Ind(VReg, i8),
    Static(SymExpr),
}

/// A place, whether a word was read from it, the register that got it, and how long ago.
type Held = (Place, bool, VReg, usize);

fn load_info(inst: &VmirInst) -> Option<(Place, bool, VReg)> {
    match inst {
        VmirInst::LoadInd8 { dst, base, disp } => Some((Place::Ind(*base, *disp), false, *dst)),
        VmirInst::LoadInd16 { dst, base, disp } => Some((Place::Ind(*base, *disp), true, *dst)),
        VmirInst::LoadMem8 { dst, addr } => Some((Place::Static(addr.clone()), false, *dst)),
        VmirInst::LoadMem16 { dst, addr } => Some((Place::Static(addr.clone()), true, *dst)),
        _ => None,
    }
}

/// `true` when memory may differ after `inst`.
fn may_write_memory(inst: &VmirInst) -> bool {
    matches!(
        inst,
        VmirInst::StoreInd8 { .. }
            | VmirInst::StoreInd16 { .. }
            | VmirInst::RmwInd { .. }
            | VmirInst::StoreMem8 { .. }
            | VmirInst::StoreMem16 { .. }
            | VmirInst::StoreFrame8 { .. }
            | VmirInst::StoreFrame16 { .. }
            | VmirInst::Call { .. }
            | VmirInst::CallInd { .. }
            | VmirInst::InlineAsm { .. }
            | VmirInst::Ldi
            | VmirInst::Ldir
            | VmirInst::PortIn { .. }
            | VmirInst::PortInReg { .. }
            | VmirInst::PortOut { .. }
            | VmirInst::PortOutReg { .. }
            | VmirInst::Di
            | VmirInst::Ei
            | VmirInst::VolatileBegin
            | VmirInst::VolatileEnd
    )
}

/// Replaces a load by a copy of the register that got the same memory a few instructions earlier,
/// in the same block or in the only block that leads here.
pub(super) fn reuse_recent_loads(func: &mut VmirFunction) {
    let vcfg = VmirCfg::build(func);
    let (_, defs) = compute_vreg_use_def_counts(func);
    let single = |v: VReg| defs[v.0 as usize] == 1;
    let mut at_end: Vec<Option<Vec<Held>>> = vec![None; func.blocks.len()];
    for &bi in &vcfg.rpo {
        let mut held = match vcfg.preds[bi][..] {
            // The entry block also starts from outside.
            [p] if bi != 0 && p != bi => at_end[p].clone().unwrap_or_default(),
            _ => Vec::new(),
        };
        let mut in_volatile = false;
        for inst in &mut func.blocks[bi].insts {
            held.iter_mut().for_each(|h| h.3 += 1);
            held.retain(|h| h.3 <= MAX_REUSE_DIST);
            if may_write_memory(inst) {
                held.clear();
            }
            match inst {
                VmirInst::VolatileBegin => in_volatile = true,
                VmirInst::VolatileEnd => in_volatile = false,
                _ => {}
            }
            let Some((place, word, dst)) = load_info(inst).filter(|_| !in_volatile) else {
                continue;
            };
            if let Some(&(_, _, src, _)) = held.iter().find(|h| h.0 == place && h.1 == word) {
                *inst = make_mov(word, dst, src);
            } else if single(dst) && !matches!(place, Place::Ind(base, _) if !single(base)) {
                held.push((place, word, dst, 0));
            }
        }
        at_end[bi] = Some(held);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_load_is_reused_unless_memory_or_pointer_changed() {
        let store = VmirInst::StoreMem8 {
            addr: SymExpr::Addr(0x9000),
            src: VReg(1),
        };
        let step = VmirInst::Inc16 {
            dst: VReg(0),
            src: VReg(0),
        };
        for (between, loads) in [(None, 1), (Some(store), 2), (Some(step), 2)] {
            let mut f = VmirFunction::new(0, "t", "t");
            let p = f.new_vreg(RegClass::Any16);
            let [a, b] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
            f.entry_params = vec![(p, PhysLoc::Reg16(PhysReg16::DE))];
            let load = |dst| VmirInst::LoadInd8 {
                dst,
                base: p,
                disp: 0,
            };
            let mut insts = vec![load(a)];
            insts.extend(between);
            insts.push(load(b));
            f.blocks = vec![VmirBlock {
                id: VBlockId(0),
                label: None,
                insts,
                term: VmirTerm::Ret {
                    cond: None,
                    vals: vec![
                        (a, PhysLoc::Reg8(PhysReg8::B)),
                        (b, PhysLoc::Reg8(PhysReg8::C)),
                    ],
                },
            }];
            reuse_recent_loads(&mut f);
            let left = f.blocks[0]
                .insts
                .iter()
                .filter(|i| matches!(i, VmirInst::LoadInd8 { .. }))
                .count();
            assert_eq!(left, loads, "{:?}", f.blocks[0]);
        }
    }
}
