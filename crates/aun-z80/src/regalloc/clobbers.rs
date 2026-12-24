//! Bottom-up interprocedural register clobber analysis (IPRA) for Z80.

use super::{RegMask, analyze_internal_reg_constraints, fn_modifies_ix_via_ext_or_indirect};
use crate::analysis::FnAnalysis;
use aun_ir::*;
use std::collections::BTreeSet;

/// Computes bottom-up interprocedural clobber masks (`B`, `C`, `IX`, `D`, `E`) for every function.
pub fn compute_fn_clobbers(program: &IrProgram, fns: &[FnAnalysis]) -> Vec<RegMask> {
    let n = program.functions.len();
    let mut clobbers = vec![RegMask::NONE; n];
    let mut callees: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];

    for (i, func) in program.functions.iter().enumerate() {
        if fns[i].is_abs_i16_leaf {
            clobbers[i] = RegMask::NONE;
            continue;
        }
        let (mut mask, _, _, _, _) = analyze_internal_reg_constraints(program, func);
        mask = mask.union(fns[i].reg_alloc.used_mask());
        if program.fixed_abi_stack_params.contains_key(&func.id) {
            // `in stack` prologue pops stack arguments via `pop hl; pop bc; ...; push hl` (#812).
            mask = mask.union(RegMask::BC);
        }
        if fns[i].uses_reg_param1 {
            let p1_sz = program.type_size(&func.locals[1].ty);
            mask = mask.union(if p1_sz == 1 { RegMask::E } else { RegMask::DE });
        }
        if fns[i].uses_reg_param2 {
            let p2_sz = program.type_size(&func.locals[2].ty);
            mask = mask.union(if p2_sz == 1 { RegMask::C } else { RegMask::BC });
        }
        for &(_, reg) in &fns[i].extra_reg_params {
            mask = mask.union(reg.mask());
        }
        for bcl in &fns[i].byte_copy_loops {
            mask = mask.union(if bcl.is_u8_cnt {
                RegMask::B.union(RegMask::DE)
            } else {
                RegMask::BC.union(RegMask::DE)
            });
        }
        if !func.is_pub
            && (func.name.starts_with("__aun_bcd_to_ascii_")
                || func.name.starts_with("__aun_bcd_add_")
                || func.name.starts_with("__aun_bcd_sub_"))
        {
            mask = mask.union(RegMask::BC).union(RegMask::DE);
        } else if !func.is_pub && func.name.starts_with("__aun_bcd_digit_count_") {
            mask = mask.union(RegMask::BC);
        }
        if fns[i].ix_local_slot.is_some() || fns[i].iy_stepped_slot.is_some() {
            // Advancing an IX/IY stepped pointer by a stride > 2 emits `ld de, stride; add ix/iy, de`
            // (and 3-cursor loop promotion repurposes DE for the 3rd cursor), so IPRA must treat DE
            // as clobbered (#734).
            let has_strided_step = func.blocks.iter().any(|bb| {
                bb.insts.iter().any(|inst| {
                    matches!(
                        inst,
                        IrInst::FieldAddr { byte_offset, .. } if *byte_offset > 2
                    ) || matches!(inst, IrInst::BinOp { op: IrBinOp::Add | IrBinOp::Sub, ty, .. } if program.type_size(ty) == 2)
                })
            });
            if has_strided_step {
                mask = mask.union(RegMask::DE);
            }
        }
        clobbers[i] = mask;

        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::Call { func: cid, .. } = inst {
                    callees[i].insert(*cid as usize);
                }
            }
        }

        let calls_ix_in_reg = callees[i]
            .iter()
            .any(|&c| fns.get(c).is_some_and(|cf| cf.ix_in_reg))
            || fn_modifies_ix_via_ext_or_indirect(program, func);
        let pinned_fast_only =
            fns[i].ix_static_only_fast && fns[i].ix_inner_region.as_ref().is_none_or(|r| r.use_iy);
        let modifies_ix = (fns[i].uses_ix() && !fns[i].ix_in_reg && !pinned_fast_only)
            || (!fns[i].uses_ix() && calls_ix_in_reg);
        if modifies_ix && !fns[i].save_ix {
            clobbers[i] = clobbers[i].union(RegMask::IX);
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..n {
            let mut m = clobbers[i];
            for &c in &callees[i] {
                if c < n {
                    m = m.union(clobbers[c]);
                }
            }
            if m != clobbers[i] {
                clobbers[i] = m;
                changed = true;
            }
        }
    }
    clobbers
}
