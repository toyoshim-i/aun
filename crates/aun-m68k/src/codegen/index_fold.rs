//! Folding of `IndexAddr` into 68000 indexed addressing `d8(An, Xn)`, whose base and index are
//! read at the access instead of at the address computation.

use super::Codegen;
use super::regalloc::{
    FieldChainSummary, RematAddr, SCRATCH_AREGS, inst_clobbers_a_scratch, inst_clobbers_d2,
};
use crate::layout::type_size;
use aun_ir::{BasicBlock, IrInst, IrProgram, SlotId, ValueId};
use std::collections::{HashMap, HashSet};

/// Folded `IndexAddr(..., elem_size=1/2/4)` lowered directly into 68000 `d8(An, Xn.w/l)` (#1002).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FoldedIndexAddr {
    pub(crate) base: ValueId,
    pub(crate) index: ValueId,
    pub(crate) disp8: i8,
    pub(crate) shift: u8,
}

/// Computes same-block `IndexAddr(elem_size=1/2/4)` candidates foldable into 68000 indexed
/// addressing `d8(An, Xn.w/l)` (#1002), along with any block-local `FieldAddr` bases folded
/// into `disp8` (`0..=127`).
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_bb_folded_index_cands(
    program: &IrProgram,
    bb: &BasicBlock,
    emit_end: usize,
    check_bounds: bool,
    chains: &FieldChainSummary,
    fn_val_regs: &HashMap<ValueId, &'static str>,
    phi_vals: &HashSet<ValueId>,
    must_be_in_ram: &HashSet<ValueId>,
    cross_bb_vals: &HashSet<ValueId>,
    even_ptrs: &HashSet<ValueId>,
) -> (
    HashMap<ValueId, FoldedIndexAddr>,
    HashMap<ValueId, (ValueId, i16)>,
) {
    let mut raw_cands: HashMap<ValueId, (ValueId, ValueId, u8)> = HashMap::new();
    let mut term_uses: HashSet<ValueId> = HashSet::new();
    bb.term.for_each_use(|v| {
        term_uses.insert(v);
    });
    for inst in bb.insts.iter().take(emit_end) {
        if let IrInst::IndexAddr {
            dst,
            base,
            index,
            elem_size: elem_size @ (1 | 2 | 4),
            len,
            ..
        } = inst
            && (!check_bounds || *len == 0)
            && !phi_vals.contains(dst)
            && !must_be_in_ram.contains(dst)
            && !cross_bb_vals.contains(dst)
            && !fn_val_regs.contains_key(dst)
            && !term_uses.contains(dst)
        {
            raw_cands.insert(*dst, (*base, *index, elem_size.trailing_zeros() as u8));
        }
    }
    if raw_cands.is_empty() {
        return (HashMap::new(), HashMap::new());
    }

    // Reject any candidate consumed by anything other than an aligned/byte `LoadPtr`/`StorePtr`.
    let mut bad: HashSet<ValueId> = HashSet::new();
    let mut has_use: HashSet<ValueId> = HashSet::new();
    for inst in &bb.insts {
        if let IrInst::Phi { incoming, .. } = inst {
            for &(_, v) in incoming {
                if raw_cands.contains_key(&v) {
                    bad.insert(v);
                }
            }
            continue;
        }
        inst.for_each_use(|v| {
            if !raw_cands.contains_key(&v) {
                return;
            }
            has_use.insert(v);
            let ok = match inst {
                IrInst::LoadPtr {
                    addr, ty, volatile, ..
                } if *addr == v => {
                    let sz = type_size(program, ty);
                    sz == 1 || (matches!(sz, 2 | 4) && (*volatile || even_ptrs.contains(&v)))
                }
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile,
                } if *addr == v && *val != v => {
                    let sz = type_size(program, ty);
                    sz == 1 || (matches!(sz, 2 | 4) && (*volatile || even_ptrs.contains(&v)))
                }
                _ => false,
            };
            if !ok {
                bad.insert(v);
            }
        });
    }
    raw_cands.retain(|k, _| !bad.contains(k) && has_use.contains(k));
    if raw_cands.is_empty() {
        return (HashMap::new(), HashMap::new());
    }

    // Check which block-local `FieldAddr` bases are used ONLY by folded `IndexAddr`s and have
    // a transitive displacement fitting signed 8-bit `0..=127` from an `An`-pinned or immutable
    // root pointer so `self.ram[idx]` folds all the way to `0(a6, d6.l)`.
    let mut field_use_counts: HashMap<ValueId, usize> = HashMap::new();
    let mut field_idx_uses: HashMap<ValueId, usize> = HashMap::new();
    for inst in &bb.insts {
        inst.for_each_use(|v| {
            *field_use_counts.entry(v).or_default() += 1;
        });
    }
    bb.term.for_each_use(|v| {
        *field_use_counts.entry(v).or_default() += 1;
    });
    for &(base, _, _) in raw_cands.values() {
        *field_idx_uses.entry(base).or_default() += 1;
    }

    let mut out: HashMap<ValueId, FoldedIndexAddr> = HashMap::new();
    let mut absorbed_fields: HashMap<ValueId, (ValueId, i16)> = HashMap::new();
    for (dst, (base, index, shift)) in raw_cands {
        if let Some(&(root, disp)) = chains.transitive.get(&base)
            && (0..=127).contains(&disp)
            && (fn_val_regs.get(&root).is_some_and(|r| r.starts_with('a'))
                || chains.imm_ref_slots.contains_key(&root))
        {
            out.insert(
                dst,
                FoldedIndexAddr {
                    base: root,
                    index,
                    shift,
                    disp8: disp as i8,
                },
            );
            if !cross_bb_vals.contains(&base)
                && !phi_vals.contains(&base)
                && !must_be_in_ram.contains(&base)
                && field_use_counts.get(&base).copied() == field_idx_uses.get(&base).copied()
            {
                absorbed_fields.insert(base, (root, disp));
            }
        } else {
            out.insert(
                dst,
                FoldedIndexAddr {
                    base,
                    index,
                    shift,
                    disp8: 0,
                },
            );
        }
    }
    (out, absorbed_fields)
}

/// Verifies lifetime safety for same-block `bb_index_cands` after `plan_bb_regs` completes:
/// both `base` and `index` must remain intact from `def_pos(v)` through `last_use(v)` in `bb` (#1002).
#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_bb_folded_index_addrs(
    program: &IrProgram,
    bb: &BasicBlock,
    bb_index_cands: &HashMap<ValueId, FoldedIndexAddr>,
    chains: &FieldChainSummary,
    fn_val_regs: &HashMap<ValueId, &'static str>,
    fn_remat_addrs: &HashMap<ValueId, RematAddr>,
    fn_folded: &HashMap<ValueId, (ValueId, i16)>,
    bb_dst_regs: &HashMap<ValueId, &'static str>,
    elided_consts: &HashSet<ValueId>,
    slot_regs: &HashMap<SlotId, &'static str>,
    slot_range: impl Fn(SlotId) -> (u32, u32),
    val_addr: impl Fn(ValueId) -> u32,
    val_size: impl Fn(ValueId) -> u16,
) -> HashMap<ValueId, FoldedIndexAddr> {
    if bb_index_cands.is_empty() {
        return HashMap::new();
    }
    let mut def_pos: HashMap<ValueId, usize> = HashMap::new();
    let mut last_use: HashMap<ValueId, usize> = HashMap::new();
    for (i, inst) in bb.insts.iter().enumerate() {
        if let Some(d) = inst.dst() {
            def_pos.insert(d, i);
        }
        inst.for_each_use(|v| {
            last_use.insert(v, i);
        });
    }

    // Register allocation knows nothing of the reads added by folding, so a call may still
    // clobber the register, or a store may change the slot whose register `op` shares.
    let fn_reg_lost = |r: &'static str, inst: &IrInst| match inst {
        IrInst::StoreLocal { slot, .. } => slot_regs.get(slot) == Some(&r),
        _ => match r {
            "d2" => inst_clobbers_d2(program, inst),
            "a2" | "a3" => inst_clobbers_a_scratch(inst),
            _ => false,
        },
    };
    let operand_safe = |op: ValueId,
                        lpos: usize,
                        skip_v: ValueId,
                        is_base: bool,
                        folded: &HashMap<ValueId, FoldedIndexAddr>|
     -> bool {
        let start_pos = def_pos.get(&op).map_or(0, |&p| p + 1);
        if let Some(&r) = fn_val_regs.get(&op) {
            return !bb.insts[start_pos..lpos]
                .iter()
                .any(|inst| fn_reg_lost(r, inst));
        }
        if elided_consts.contains(&op)
            || (is_base
                && (chains.imm_ref_slots.contains_key(&op) || fn_remat_addrs.contains_key(&op)))
        {
            return true;
        }
        if let Some(&op_r) = bb_dst_regs.get(&op) {
            // Ensure no instruction between def(op) and lpos clobbers or reassigns `op_r`.
            for j in start_pos..lpos {
                let inst = &bb.insts[j];
                if op_r.starts_with('a') && inst_clobbers_a_scratch(inst) {
                    return false;
                }
                if op_r == "d2" && inst_clobbers_d2(program, inst) {
                    return false;
                }
                if let Some(d) = inst.dst()
                    && d != op
                    && d != skip_v
                    && bb_dst_regs.get(&d) == Some(&op_r)
                {
                    return false;
                }
            }
            return true;
        }
        if fn_folded.contains_key(&op) || bb_index_cands.contains_key(&op) {
            return false;
        }
        let o_start = val_addr(op);
        let o_end = o_start + u32::from(val_size(op).max(1));
        for j in start_pos..lpos {
            if let IrInst::StoreLocal { slot, .. } = &bb.insts[j]
                && !slot_regs.contains_key(slot)
            {
                let (s_start, s_end) = slot_range(*slot);
                if s_start < o_end && o_start < s_end {
                    return false;
                }
            }
            if let Some(d) = bb.insts[j].dst() {
                if d == skip_v
                    || d == op
                    || elided_consts.contains(&d)
                    || fn_folded.contains_key(&d)
                    || folded.contains_key(&d)
                    || fn_val_regs.contains_key(&d)
                    || fn_remat_addrs.contains_key(&d)
                    || bb_dst_regs.contains_key(&d)
                {
                    continue;
                }
                let d_start = val_addr(d);
                let d_end = d_start + u32::from(val_size(d).max(1));
                if d_start < o_end && o_start < d_end {
                    return false;
                }
            }
        }
        true
    };

    let safe = |v: ValueId, fia: &FoldedIndexAddr, folded: &HashMap<ValueId, FoldedIndexAddr>| {
        def_pos.contains_key(&v)
            && last_use.get(&v).is_some_and(|&lpos| {
                operand_safe(fia.base, lpos, v, true, folded)
                    && operand_safe(fia.index, lpos, v, false, folded)
            })
    };

    // A rejected candidate is stored to its own slot after all, which may overlap an operand of
    // one accepted before. Repeat until nothing changes, then settle by assuming all are stored.
    const MAX_ROUNDS: usize = 4;
    let mut kept = bb_index_cands.clone();
    for _ in 0..MAX_ROUNDS {
        let mut next = kept.clone();
        next.retain(|&v, fia| safe(v, fia, &kept));
        if next.len() == kept.len() {
            return kept;
        }
        kept = next;
    }
    let none = HashMap::new();
    kept.retain(|&v, fia| safe(v, fia, &none));
    kept
}

impl Codegen<'_> {
    /// The last access in `bb` that reads each operand of an address folded into it, or
    /// `usize::MAX` if an access may follow in another block.
    pub(super) fn folded_operand_reads(
        &self,
        bb: &BasicBlock,
        cross_bb_vals: &HashSet<ValueId>,
    ) -> HashMap<ValueId, usize> {
        let mut reads = HashMap::new();
        for (i, inst) in bb.insts.iter().enumerate() {
            let mut access = |v: ValueId, at: usize| {
                let mut read = |operand: ValueId| {
                    let last = reads.entry(operand).or_insert(at);
                    *last = at.max(*last);
                };
                if let Some(&(root, _)) = self.cur_folded_fields.get(&v) {
                    read(root);
                }
                if let Some(folded) = self.cur_folded_index_addrs.get(&v) {
                    read(folded.base);
                    read(folded.index);
                }
            };
            inst.for_each_use(|v| access(v, i));
            if let Some(dst) = inst.dst().filter(|dst| cross_bb_vals.contains(dst)) {
                access(dst, usize::MAX);
            }
        }
        reads
    }

    pub(super) fn inst_changes_reg(&self, inst: &IrInst, reg: &'static str) -> bool {
        let stored = match inst {
            IrInst::StoreLocal { slot, .. } => self.cur_slot_regs.get(slot),
            _ => inst.dst().and_then(|dst| {
                let bb_reg = self.bb_dst_regs.get(&dst);
                self.fn_val_regs.get(&dst).or(bb_reg)
            }),
        };
        stored == Some(&reg)
            || (reg == "d2" && inst_clobbers_d2(self.program, inst))
            || (SCRATCH_AREGS.contains(&reg) && inst_clobbers_a_scratch(inst))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aun_ir::{IntType, IrType, Terminator};

    const BASE: ValueId = 0;
    const IDX: ValueId = 1;

    fn addr(dst: ValueId, index: ValueId) -> IrInst {
        IrInst::IndexAddr {
            dst,
            base: BASE,
            index,
            elem_size: 2,
            len: 0,
            site_id: 0,
        }
    }

    fn load(dst: ValueId, addr: ValueId) -> IrInst {
        IrInst::LoadPtr {
            dst,
            addr,
            ty: IrType::Int(IntType::U16),
            volatile: false,
        }
    }

    /// The addresses in `insts` that stay folded, with `BASE` in `a6`, slot 0 in `d3`, slot 1
    /// at 0x40, and every value at the address given by `slots` or else in a slot of its own.
    fn folded(
        insts: Vec<IrInst>,
        val_regs: &[(ValueId, &'static str)],
        slots: &[(ValueId, u32)],
    ) -> Vec<ValueId> {
        let bb = BasicBlock {
            id: 0,
            insts,
            term: Terminator::Return(None),
        };
        let cands = bb
            .insts
            .iter()
            .filter_map(|inst| match *inst {
                IrInst::IndexAddr {
                    dst, base, index, ..
                } => Some((
                    dst,
                    FoldedIndexAddr {
                        base,
                        index,
                        disp8: 0,
                        shift: 1,
                    },
                )),
                _ => None,
            })
            .collect();
        let mut regs: HashMap<_, _> = val_regs.iter().copied().collect();
        regs.insert(BASE, "a6");
        let slots: HashMap<_, _> = slots.iter().copied().collect();
        let kept = finalize_bb_folded_index_addrs(
            &IrProgram::default(),
            &bb,
            &cands,
            &FieldChainSummary::default(),
            &regs,
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::new(),
            &HashSet::new(),
            &HashMap::from([(0, "d3")]),
            |slot| (0x40 * slot, 0x40 * slot + 2),
            |v| slots.get(&v).copied().unwrap_or(0x1000 + 4 * v),
            |v| if cands.contains_key(&v) { 4 } else { 2 },
        );
        let mut kept: Vec<_> = kept.into_keys().collect();
        kept.sort_unstable();
        kept
    }

    #[test]
    fn rejected_index_address_occupies_its_slot() {
        // v11 loses its index v2 to v20, so it is stored over v1, which v10 still reads.
        let insts = vec![addr(10, IDX), addr(11, 2), load(20, 10), load(21, 11)];
        assert_eq!(
            folded(insts.clone(), &[], &[(11, 0x100), (IDX, 0x102)]),
            [10, 11]
        );
        let slots = [(11, 0x100), (IDX, 0x102), (2, 0x200), (20, 0x200)];
        assert!(folded(insts, &[], &slots).is_empty());
    }

    #[test]
    fn index_must_survive_stores_and_calls_before_the_access() {
        let store = |slot| IrInst::StoreLocal {
            slot,
            val: 5,
            ty: IrType::Int(IntType::U16),
        };
        let call = IrInst::Call {
            dst: None,
            func: 0,
            args: vec![],
            site_id: None,
        };
        let with = |inst: IrInst| vec![addr(10, IDX), inst, load(20, 10)];
        assert_eq!(folded(with(store(1)), &[], &[]), [10]);
        assert!(folded(with(store(1)), &[], &[(IDX, 0x40)]).is_empty());
        assert!(folded(with(store(0)), &[(IDX, "d3")], &[]).is_empty());
        assert_eq!(folded(with(store(0)), &[(IDX, "d4")], &[]), [10]);
        assert_eq!(folded(with(call.clone()), &[(IDX, "d4")], &[]), [10]);
        assert!(folded(with(call), &[(IDX, "d2")], &[]).is_empty());
    }
}
