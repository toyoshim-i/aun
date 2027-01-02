//! Loads values that a loop reloads on every pass once, in front of the loop.
//!
//! Constants and parameters are cheap to rematerialize, so the allocator puts them next to their
//! uses. A value that lives in a register its user cannot take, for example one of the other bank,
//! is copied there as well. When the register they go to has no other use in the whole loop, one
//! load before the loop does.

use super::*;
use crate::vmir::liveness::{compute_phys_reg_liveness, inst_phys_rw, term_phys_rw};
use crate::vmir::opt::sym_ranges_may_overlap;

/// Registers that can take a value over a loop without switching banks.
const MAIN: RegMask = RegMask(!RegMask::SHADOW_ALL.0);

/// Where a reload gets its value from.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Source {
    Const(u8),
    High(SymExpr),
    Addr(SymExpr),
    Slot(FrameSlotId, i16),
    Frame(FrameSlotId, i16, i32),
    Param(SymExpr, i32),
    Copy(PhysLoc),
}

fn source(func: &VmirFunction, private: &[bool], inst: &VmirInst) -> Option<Source> {
    let private = |slot: FrameSlotId| private[slot.0 as usize];
    let param = |addr: &SymExpr| match addr {
        SymExpr::Sym(s) | SymExpr::SymOffset(s, _) => s.starts_with("__aun_vmir_p"),
        _ => false,
    };
    Some(match inst {
        VmirInst::Const8 { val, .. } => Source::Const(*val),
        VmirInst::ConstHi8 { addr, .. } => Source::High(addr.clone()),
        VmirInst::Const16 { val, .. } => Source::Addr(val.clone()),
        VmirInst::FrameAddr { slot, offset, .. } => Source::Slot(*slot, *offset),
        VmirInst::LoadFrame8 { slot, offset, .. } if private(*slot) => {
            Source::Frame(*slot, *offset, 1)
        }
        VmirInst::LoadFrame16 { slot, offset, .. } if private(*slot) => {
            Source::Frame(*slot, *offset, 2)
        }
        VmirInst::LoadMem8 { addr, .. } if param(addr) => Source::Param(addr.clone(), 1),
        VmirInst::LoadMem16 { addr, .. } if param(addr) => Source::Param(addr.clone(), 2),
        VmirInst::Mov8 { dst, src } | VmirInst::Mov16 { dst, src } => {
            let (to, from) = (func.allocated.get(dst)?, *func.allocated.get(src)?);
            if to.mask().intersects(from.mask()) {
                return None;
            }
            Source::Copy(from)
        }
        _ => return None,
    })
}

/// The instructions that bring one value to one register.
struct Reload {
    from: Source,
    loc: PhysLoc,
    /// Block and instruction indices.
    sites: Vec<(usize, usize)>,
}

/// Memory that the loop may change.
#[derive(Default)]
struct Written {
    slots: Vec<FrameSlotId>,
    addrs: Vec<(SymExpr, i32)>,
    /// A call or inline assembly may run this function's code again.
    anything: bool,
}

impl Written {
    fn add(&mut self, inst: &VmirInst) {
        match inst {
            VmirInst::StoreFrame8 { slot, .. } | VmirInst::StoreFrame16 { slot, .. } => {
                self.slots.push(*slot);
            }
            VmirInst::StoreMem8 { addr, .. } => self.addrs.push((addr.clone(), 1)),
            VmirInst::StoreMem16 { addr, .. } => self.addrs.push((addr.clone(), 2)),
            VmirInst::Call { .. } | VmirInst::CallInd { .. } | VmirInst::InlineAsm { .. } => {
                self.anything = true;
            }
            _ => {}
        }
    }

    fn may_change(&self, from: &Source) -> bool {
        match from {
            Source::Frame(slot, ..) => self.anything || self.slots.contains(slot),
            Source::Param(addr, width) => {
                self.anything
                    || self
                        .addrs
                        .iter()
                        .any(|(a, w)| sym_ranges_may_overlap(a, *w, addr, *width))
            }
            _ => false,
        }
    }
}

/// Moves reloads of unchanged values out of loops, innermost loops first.
pub(super) fn hoist_reloads(func: &mut VmirFunction, vcfg: &VmirCfg) {
    let private = super::reuse::private_slots(func);
    let mut live_out: Option<Vec<RegMask>> = None;
    for lp in &vcfg.loops {
        let Some(pre) = vcfg.outside_pred(lp) else {
            continue;
        };
        // The block may also decide whether to run the loop at all. None of the reloads changes the
        // flags, but the temporary of a byte copy between the banks may need the other `AF`.
        let guarded = vcfg.succs[pre].len() != 1;
        // How many instructions write each register, and the reloads among them.
        let mut writes = [0u32; u16::BITS as usize];
        let mut count = |w: RegMask| {
            for (bit, n) in writes.iter_mut().enumerate() {
                *n += u32::from(w.0 >> bit & 1 != 0);
            }
        };
        let mut written = Written::default();
        let mut index: HashMap<(Source, PhysLoc), usize> = HashMap::new();
        let mut reloads: Vec<Reload> = Vec::new();
        for &bi in &lp.body {
            let mut volatile = 0u32;
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                match inst {
                    VmirInst::VolatileBegin => volatile += 1,
                    VmirInst::VolatileEnd => volatile = volatile.saturating_sub(1),
                    _ => {}
                }
                written.add(inst);
                count(inst_phys_rw(func, inst).1);
                let mut dst = None;
                inst.for_each_def(|v| dst = func.allocated.get(&v).copied());
                if volatile == 0
                    && let (Some(from), Some(loc)) = (source(func, &private, inst), dst)
                    && RegMask(loc.mask().0 & !MAIN.0) == RegMask::NONE
                {
                    let k = *index.entry((from.clone(), loc)).or_insert_with(|| {
                        reloads.push(Reload {
                            from,
                            loc,
                            sites: Vec::new(),
                        });
                        reloads.len() - 1
                    });
                    reloads[k].sites.push((bi, ii));
                }
            }
            count(term_phys_rw(func, &func.blocks[bi].term).1);
        }
        let (read, set) = term_phys_rw(func, &func.blocks[pre].term);
        let mut taken: Vec<(usize, usize)> = Vec::new();
        for Reload { from, loc, sites } in reloads {
            let mask = loc.mask();
            let only_writer = writes
                .iter()
                .enumerate()
                .all(|(bit, &n)| mask.0 >> bit & 1 == 0 || n as usize == sites.len());
            if let Source::Copy(src) = from {
                let banked_byte = loc.width() == Some(VRegWidth::W8)
                    && src.mask().intersects(RegMask::SHADOW_ALL);
                let src = src.mask();
                let changes = writes
                    .iter()
                    .enumerate()
                    .any(|(bit, &n)| n > 0 && src.0 >> bit & 1 != 0);
                if changes || src.intersects(set) || (guarded && banked_byte) {
                    continue;
                }
            }
            if !only_writer || mask.intersects(read.union(set)) || written.may_change(&from) {
                continue;
            }
            let live = live_out.get_or_insert_with(|| compute_phys_reg_liveness(func, vcfg));
            // Live into the loop: the first pass still reads what was there before it.
            if mask.intersects(live[pre]) {
                continue;
            }
            let (bi, ii) = sites[0];
            let inst = func.blocks[bi].insts[ii].clone();
            func.blocks[pre].insts.push(inst);
            taken.extend(sites);
        }
        if taken.is_empty() {
            continue;
        }
        live_out = None;
        taken.sort_unstable();
        for &(bi, ii) in taken.iter().rev() {
            func.blocks[bi].insts.remove(ii);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `HL += slot` in a loop that counts `B` down, with `extra` instructions after the addition.
    fn strided_loop(extra: impl FnOnce(FrameSlotId, VReg) -> Vec<VmirInst>) -> VmirFunction {
        hoisted(stride_loop(false, extra))
    }

    fn hoisted(mut f: VmirFunction) -> VmirFunction {
        let vcfg = VmirCfg::build(&f);
        hoist_reloads(&mut f, &vcfg);
        f
    }

    /// The same with the stride in `DE'` instead of the slot when `banked` is set.
    fn stride_loop(
        banked: bool,
        extra: impl FnOnce(FrameSlotId, VReg) -> Vec<VmirInst>,
    ) -> VmirFunction {
        let mut f = VmirFunction::new(0, "strided", "strided");
        let slot = f.new_frame_slot(2, FrameSlotKind::Spill, "stride", false);
        let mut reg = |class, loc| {
            let v = f.new_vreg(class);
            f.allocated.insert(v, loc);
            v
        };
        let sum = reg(RegClass::Any16, PhysLoc::Reg16(PhysReg16::HL));
        let stride = reg(RegClass::Any16, PhysLoc::Reg16(PhysReg16::DE));
        let count = reg(RegClass::Any8, PhysLoc::Reg8(PhysReg8::B));
        let other = reg(RegClass::Any16, PhysLoc::Reg16(PhysReg16::DEAlt));
        let block = |id, insts, term| VmirBlock {
            id: VBlockId(id),
            label: None,
            insts,
            term,
        };
        let mut body = vec![
            VmirInst::LoadFrame16 {
                dst: stride,
                slot,
                offset: 0,
            },
            VmirInst::Add16 {
                dst: sum,
                lhs: sum,
                rhs: stride,
            },
        ];
        if banked {
            body[0] = VmirInst::Mov16 {
                dst: stride,
                src: other,
            };
        }
        body.extend(extra(slot, if banked { other } else { sum }));
        f.blocks = vec![
            block(0, vec![], VmirTerm::Jump(VBlockId(1))),
            block(
                1,
                body,
                VmirTerm::Djnz {
                    counter_in: count,
                    counter_out: count,
                    target: VBlockId(1),
                    fallthrough: VBlockId(2),
                },
            ),
            block(
                2,
                vec![],
                VmirTerm::Ret {
                    cond: None,
                    vals: vec![(sum, PhysLoc::Reg16(PhysReg16::HL))],
                },
            ),
        ];
        f
    }

    #[test]
    fn an_unchanged_stride_is_loaded_before_the_loop() {
        let f = strided_loop(|_, _| vec![]);
        assert!(matches!(
            f.blocks[0].insts[..],
            [VmirInst::LoadFrame16 { .. }]
        ));
        assert_eq!(f.blocks[1].insts.len(), 1);
    }

    #[test]
    fn an_unchanged_stride_in_the_other_bank_is_copied_before_the_loop() {
        let f = hoisted(stride_loop(true, |_, _| vec![]));
        assert!(matches!(f.blocks[0].insts[..], [VmirInst::Mov16 { .. }]));
        assert_eq!(f.blocks[1].insts.len(), 1);
    }

    #[test]
    fn a_reload_moves_in_front_of_the_test_that_skips_the_loop() {
        let guard = |keep| {
            let mut f = stride_loop(true, |_, _| vec![]);
            f.blocks[0].term = VmirTerm::CondJump {
                cond: Cond::Z,
                then_bb: VBlockId(2),
                else_bb: VBlockId(1),
            };
            if keep {
                // The path around the loop reads the register the stride would go to.
                let VmirInst::Mov16 { dst: stride, .. } = f.blocks[1].insts[0] else {
                    unreachable!()
                };
                f.blocks[2].insts.push(VmirInst::Push16(stride));
            }
            hoisted(f).blocks[0].insts.len()
        };
        assert_eq!(guard(false), 1);
        assert_eq!(guard(true), 0);
    }

    #[test]
    fn a_stride_that_changes_in_the_other_bank_is_copied_again() {
        let f = hoisted(stride_loop(true, |_, other| {
            vec![VmirInst::Inc16 {
                dst: other,
                src: other,
            }]
        }));
        assert!(f.blocks[0].insts.is_empty());
        assert_eq!(f.blocks[1].insts.len(), 3);
    }

    #[test]
    fn a_stride_stored_in_the_loop_is_loaded_again() {
        let f = strided_loop(|slot, src| {
            vec![VmirInst::StoreFrame16 {
                slot,
                offset: 0,
                src,
            }]
        });
        assert!(f.blocks[0].insts.is_empty());
        assert_eq!(f.blocks[1].insts.len(), 3);
    }

    #[test]
    fn a_register_with_another_use_in_the_loop_keeps_its_reload() {
        let f = strided_loop(|_, _| vec![VmirInst::ExDeHl]);
        assert!(f.blocks[0].insts.is_empty());
    }
}
