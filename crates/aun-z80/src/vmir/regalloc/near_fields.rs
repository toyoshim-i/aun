//! Frees `IX`/`IY` for the pointers that need them most.
//!
//! Every access at a displacement asks for an index register. When there are more such pointers
//! than registers, the ones that only reach the first few bytes do as well with a copy in `HL`
//! that `inc` moves to the field: `ld hl, (slot); inc hl; ld a, (hl)` is no longer than
//! `ld ix, (slot); ld a, (ix + 1)`.

use super::*;
use crate::vmir::opt::pointer::{mem_base, set_mem_base, use_count};

/// Last byte that a near pointer reaches.
const MAX_REACH: i8 = 3;
/// Instructions between two accesses through the same copy.
const MAX_SPAN: usize = 6;

/// Rewrites the near pointers that compete with a spilled pointer for the index registers.
pub(super) fn walk_near_fields(
    func: &mut VmirFunction,
    graph: &InterferenceGraph,
    spilled: &[VReg],
) -> bool {
    let indexed = |v: VReg| {
        let info = &func.vregs[v.0 as usize];
        info.class == RegClass::Index16 && !info.unspillable
    };
    let mut rivals: Vec<VReg> = spilled.iter().copied().filter(|&v| indexed(v)).collect();
    let lost = rivals.len();
    for k in 0..lost {
        for n in graph.adj.neighbors(rivals[k].0 as usize) {
            let n = VReg(n as u32);
            if indexed(n) && !rivals.contains(&n) {
                rivals.push(n);
            }
        }
    }
    // (accesses at a displacement, all within reach)
    let mut reach: HashMap<VReg, (u32, bool)> = rivals.iter().map(|&v| (v, (0, true))).collect();
    for inst in func.blocks.iter().flat_map(|b| &b.insts) {
        if let Some((base, disp)) = mem_base(inst)
            && let Some((fields, near)) = reach.get_mut(&base)
        {
            *fields += u32::from(disp != 0);
            *near &=
                (0..=MAX_REACH + 1 - width(inst)).contains(&disp) && use_count(inst, base) == 1;
        }
    }
    for (v, _) in &func.entry_params {
        reach.remove(v);
    }
    let all_near = rivals
        .iter()
        .all(|v| reach.get(v).is_some_and(|(_, near)| *near));
    // Without a pointer that reaches further, those with a register may keep it.
    let (class, through) = if all_near {
        reach.retain(|v, _| spilled.contains(v));
        (RegClass::Any16, RegClass::Ptr16)
    } else {
        (RegClass::Gpr16, RegClass::Hl16)
    };
    reach.retain(|_, (fields, near)| *near && *fields > 0);
    if reach.is_empty() {
        return false;
    }
    for &v in reach.keys() {
        func.vregs[v.0 as usize].class = class;
    }
    for bi in 0..func.blocks.len() {
        let old = std::mem::take(&mut func.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        // Copy in use, the pointer it was made from, its offset and when it was last used.
        let mut cursor: Option<(VReg, VReg, i8, usize)> = None;
        for (ii, mut inst) in old.into_iter().enumerate() {
            if let Some((p, disp)) = mem_base(&inst)
                && reach.contains_key(&p)
            {
                let (t, at) = match cursor {
                    Some((t, from, at, last))
                        if from == p && at <= disp && ii - last <= MAX_SPAN =>
                    {
                        (t, at)
                    }
                    _ => {
                        let t = func.new_vreg(through);
                        out.push(VmirInst::Mov16 { dst: t, src: p });
                        (t, 0)
                    }
                };
                out.extend((at..disp).map(|_| VmirInst::Inc16 { dst: t, src: t }));
                set_mem_base(&mut inst, t, 0);
                cursor = Some((t, p, disp, ii));
            }
            if inst.extra_clobbers() != RegMask::NONE {
                cursor = None;
            }
            inst.for_each_def(|d| cursor = cursor.filter(|c| c.1 != d));
            out.push(inst);
        }
        func.blocks[bi].insts = out;
    }
    true
}

/// Bytes that a memory access covers.
fn width(inst: &VmirInst) -> i8 {
    match inst {
        VmirInst::LoadInd16 { .. } | VmirInst::StoreInd16 { .. } => 2,
        _ => 1,
    }
}
