//! Updates a bit in memory right after a branch on that byte.
//!
//! `if s.seen { s.seen = false; }` reads the byte once, so the update in the arm works on the
//! loaded copy: `ld a, (hl); bit 3, a; jr z; and 0xF7; ld (hl), a`. Nothing wrote the byte in
//! between, so the arm can update it in place, and the test no longer needs the copy either:
//! `bit 3, (hl); jr z; res 3, (hl)`.

use super::*;

/// Where the only definition of a register is.
type DefSites = HashMap<VReg, (usize, usize)>;

/// Follows copies back to the value they started from.
fn copied_from(func: &VmirFunction, sites: &DefSites, mut v: VReg, seen: &mut Vec<VReg>) -> VReg {
    for _ in 0..4 {
        seen.push(v);
        match sites.get(&v).map(|&(bi, ii)| &func.blocks[bi].insts[ii]) {
            Some(&VmirInst::Mov8 { src, .. }) if sites.contains_key(&src) => v = src,
            _ => break,
        }
    }
    v
}

fn blocks_reordering(inst: &VmirInst, base: Option<VReg>) -> bool {
    let mut hit = matches!(inst, VmirInst::VolatileBegin | VmirInst::VolatileEnd)
        || is_mem_write_or_barrier(inst);
    inst.for_each_def(|d| hit |= Some(d) == base);
    hit
}

/// Turns the store in an arm into an in-place bit update.
pub(super) fn update_tested_bits(func: &mut VmirFunction) {
    let (eff_classes, has_conflict) = infer_operand_eff_classes(func);
    let (mut uses, defs) = compute_vreg_use_def_counts(func);
    let mut preds = vec![0usize; func.blocks.len()];
    let mut sites = DefSites::new();
    let mut index = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        index.insert(bb.id, bi);
        for (ii, inst) in bb.insts.iter().enumerate() {
            inst.for_each_def(|d| {
                if defs[d.0 as usize] == 1 {
                    sites.insert(d, (bi, ii));
                }
            });
        }
    }
    for bb in &func.blocks {
        bb.term.for_each_succ(|s| {
            if let Some(&si) = index.get(&s) {
                preds[si] += 1;
            }
        });
    }
    // Inserted at the end, so positions stay valid.
    let mut pointers: Vec<(usize, usize, VmirInst)> = Vec::new();
    let mut changed = false;
    for bi in 0..func.blocks.len() {
        let VmirTerm::CondJump {
            then_bb, else_bb, ..
        } = func.blocks[bi].term
        else {
            continue;
        };
        let insts = &func.blocks[bi].insts;
        let Some(&VmirInst::Bit {
            target: VOp8::VReg(tested),
            ..
        }) = insts.iter().rev().find(|i| inst_writes_flags(i))
        else {
            continue;
        };
        let mut test_copies = Vec::new();
        let value = copied_from(func, &sites, tested, &mut test_copies);
        let Some(&(load_bi, load_ii)) = sites.get(&value) else {
            continue;
        };
        if load_bi != bi {
            continue;
        }
        let in_volatile = insts[..load_ii]
            .iter()
            .rev()
            .find(|i| matches!(i, VmirInst::VolatileBegin | VmirInst::VolatileEnd))
            .is_some_and(|i| matches!(i, VmirInst::VolatileBegin));
        if in_volatile {
            continue;
        }
        let place = match &insts[load_ii] {
            VmirInst::LoadInd8 { base, disp, .. }
                if can_address(&func.vregs, &eff_classes, &has_conflict, *base, *disp) =>
            {
                Ok((*base, *disp))
            }
            VmirInst::LoadMem8 { addr, .. } => Err(addr.clone()),
            _ => continue,
        };
        let base = place.as_ref().ok().map(|p| p.0);
        if insts[load_ii + 1..]
            .iter()
            .any(|i| blocks_reordering(i, base))
        {
            continue;
        }
        let mut updates = Vec::new();
        for succ in [then_bb, else_bb] {
            let Some(&si) = index.get(&succ) else {
                continue;
            };
            if si == 0 || si == bi || preds[si] != 1 {
                continue;
            }
            for (ii, inst) in func.blocks[si].insts.iter().enumerate() {
                let stored = match (inst, &place) {
                    (
                        VmirInst::StoreInd8 {
                            base,
                            disp,
                            src: VOp8::VReg(s),
                        },
                        Ok(p),
                    ) if (*base, *disp) == *p => Some(*s),
                    (VmirInst::StoreMem8 { addr, src }, Err(a)) if addr == a => Some(*src),
                    _ => None,
                };
                if let Some(s) = stored {
                    let mut copies = Vec::new();
                    let new = copied_from(func, &sites, s, &mut copies);
                    if let Some(&(ui, uj)) = sites.get(&new)
                        && let Some((op @ (MemRmw::Set(0..8) | MemRmw::Res(0..8)), _, src)) =
                            MemRmw::of_inst(&func.blocks[ui].insts[uj])
                        && copied_from(func, &sites, src, &mut copies) == value
                    {
                        updates.push((si, ii, op, copies));
                    }
                }
                if blocks_reordering(inst, base) {
                    break;
                }
            }
        }
        if updates.is_empty() {
            continue;
        }
        let (base, disp) = match place {
            Ok(p) => p,
            Err(val) => {
                // A static byte only gains from a pointer when all its readers go through it.
                let mut readers: Vec<VReg> = updates.iter().flat_map(|u| u.3.clone()).collect();
                readers.extend(&test_copies);
                readers.sort_unstable_by_key(|v| v.0);
                readers.dedup();
                let total: u32 = readers.iter().map(|v| uses[v.0 as usize]).sum();
                // Every link of the chains is read once by the next one or by its store or test.
                if total as usize != readers.len() - 1 + updates.len() + 1 {
                    continue;
                }
                let base = func.new_vreg(RegClass::Ptr16);
                func.blocks[bi].insts[load_ii] = VmirInst::LoadInd8 {
                    dst: value,
                    base,
                    disp: 0,
                };
                pointers.push((bi, load_ii, VmirInst::Const16 { dst: base, val }));
                (base, 0)
            }
        };
        for (si, ii, op, copies) in updates {
            func.blocks[si].insts[ii] = VmirInst::RmwInd { op, base, disp };
            // What only led to the store goes away.
            for v in copies {
                let n = &mut uses[v.0 as usize];
                *n -= 1;
                if *n > 0 || v == value {
                    break;
                }
                if let Some(&(di, dj)) = sites.get(&v) {
                    func.blocks[di].insts[dj] = VmirInst::Nop;
                }
            }
        }
        changed = true;
    }
    for (bi, ii, inst) in pointers {
        func.blocks[bi].insts.insert(ii, inst);
    }
    if changed {
        for bb in &mut func.blocks {
            bb.insts.retain(|i| !matches!(i, VmirInst::Nop));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `if *p bit 3 { <between>; *p &= !8 }` with `p` in `HL`.
    fn test_then_clear(between: Vec<VmirInst>) -> VmirFunction {
        let mut f = VmirFunction::new(0, "f", "f");
        let p = f.new_vreg(RegClass::Any16);
        f.entry_params.push((p, PhysLoc::Reg16(PhysReg16::HL)));
        let [v, t, cleared] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
        let ret = || VmirTerm::Ret {
            cond: None,
            vals: Vec::new(),
        };
        let mut arm = between;
        arm.extend([
            VmirInst::Res {
                bit: 3,
                dst: cleared,
                src: v,
            },
            VmirInst::StoreInd8 {
                base: p,
                disp: 0,
                src: VOp8::VReg(cleared),
            },
        ]);
        let test = vec![
            VmirInst::LoadInd8 {
                dst: v,
                base: p,
                disp: 0,
            },
            VmirInst::Mov8 { dst: t, src: v },
            VmirInst::Bit {
                bit: 3,
                target: VOp8::VReg(t),
            },
        ];
        let branch = VmirTerm::CondJump {
            cond: Cond::Z,
            then_bb: VBlockId(1),
            else_bb: VBlockId(2),
        };
        for (id, insts, term) in [(0, test, branch), (1, vec![], ret()), (2, arm, ret())] {
            f.blocks.push(VmirBlock {
                id: VBlockId(id),
                label: None,
                insts,
                term,
            });
        }
        f
    }

    #[test]
    fn clears_a_tested_bit_in_place() {
        let mut f = test_then_clear(vec![]);
        update_tested_bits(&mut f);
        assert!(matches!(
            f.blocks[2].insts[..],
            [VmirInst::RmwInd {
                op: MemRmw::Res(3),
                disp: 0,
                ..
            }]
        ));
    }

    #[test]
    fn keeps_the_loaded_copy_when_memory_may_have_changed() {
        let call = VmirInst::Call {
            target: "g".into(),
            args: vec![],
            rets: vec![],
            clobbers: RegMask::NONE,
            caller_save: RegMask::NONE,
        };
        for between in [call, VmirInst::VolatileBegin] {
            let mut f = test_then_clear(vec![between]);
            let before = f.blocks.clone();
            update_tested_bits(&mut f);
            assert_eq!(f.blocks, before);
        }
    }
}
