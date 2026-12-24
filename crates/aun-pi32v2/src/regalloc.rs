//! Intra-block SSA register allocation and 16-bit LE load coalescing for `pi32v2`.
//!
//! Complements `aun_ir::regalloc::allocate_cross_block_regs` (which handles cross-block
//! locals and SSA values in `r4..r13`) by assigning intra-block SSA temporaries to:
//! 1. Caller-saved `r3` (zero prologue/epilogue cost) when the live interval does not
//!    cross an `r3`-clobbering instruction (`Call`, `MemCopy`, 32-bit fixed mul/div, etc.).
//! 2. Any unused callee-saved registers in `avail_pool` (`r4..r13`).

use crate::layout::{GlobalLoc, LayoutPi32v2, type_size};
use aun_ir::{
    BasicBlock, BlockId, IrBinOp, IrFunction, IrInst, IrProgram, IrType, SlotId, Terminator,
    ValueId,
};
use std::collections::{HashMap, HashSet};

pub(crate) use aun_ir::le16::CoalescedLe16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RematAddr {
    /// `rD = r15 + off` (`off <= 4095`, 1-cycle ALU, zero memory access).
    RamOff(u32),
    /// `rD = __aun_ro_{idx}` (1-cycle ALU, zero memory access).
    RomSym(usize),
}

pub(crate) type SlotAliasMap = HashMap<ValueId, (SlotId, u16, bool)>;

/// #537: Collects spilled address values that are 1-cycle rematerializable (`AddrGlobal` /
/// `AddrLocal` within `r15 + 0..=4095` or ROM symbols) and spilled `LoadLocal` / same-width
/// 4-byte `Cast` values that alias an immutable parameter slot (avoiding duplicate `[r15]` copies).
pub(crate) fn collect_remat_and_aliases(
    program: &IrProgram,
    layout: &LayoutPi32v2,
    fid: u32,
    f: &IrFunction,
    cross_slot_regs: &HashMap<SlotId, u8>,
) -> (HashMap<ValueId, RematAddr>, SlotAliasMap) {
    let mut remat_addrs = HashMap::new();
    let mut written_or_escaped: HashSet<SlotId> = HashSet::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::AddrLocal { dst, slot } => {
                    written_or_escaped.insert(*slot);
                    let off = layout.slot_offs[fid as usize][*slot as usize];
                    if off <= 4095 {
                        remat_addrs.insert(*dst, RematAddr::RamOff(off));
                    }
                }
                IrInst::AddrGlobal { dst, global } => {
                    match layout.global_locs[&(*global as usize)] {
                        GlobalLoc::Ram(off) if off <= 4095 => {
                            remat_addrs.insert(*dst, RematAddr::RamOff(off));
                        }
                        GlobalLoc::Rom(idx) => {
                            remat_addrs.insert(*dst, RematAddr::RomSym(idx));
                        }
                        _ => {}
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    written_or_escaped.insert(*slot);
                }
                _ => {}
            }
        }
    }

    let is_signed = |ty: &IrType| -> bool {
        match ty {
            IrType::Int(it) => it.is_signed(),
            IrType::Fixed { base, .. } => base.is_signed(),
            _ => false,
        }
    };

    let mut slot_aliases: HashMap<ValueId, (SlotId, u16, bool)> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let IrInst::LoadLocal { dst, slot, ty } = inst
                && (*slot as usize) < f.param_count
                && !written_or_escaped.contains(slot)
                && !cross_slot_regs.contains_key(slot)
            {
                let slot_ty = &f.locals[*slot as usize].ty;
                let s_sz = type_size(program, slot_ty);
                let l_sz = type_size(program, ty);
                if matches!(s_sz, 1 | 2 | 4)
                    && s_sz == l_sz
                    && (s_sz == 4 || is_signed(slot_ty) == is_signed(ty))
                {
                    slot_aliases.insert(*dst, (*slot, s_sz, is_signed(slot_ty)));
                }
            }
        }
    }
    // Propagate through same-width 4-byte `Cast`s (e.g. `l as u32` of an immutable `i32` param).
    let mut changed = true;
    while changed {
        changed = false;
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty,
                } = inst
                    && !slot_aliases.contains_key(dst)
                    && type_size(program, from_ty) == 4
                    && type_size(program, to_ty) == 4
                    && let Some(&(slot, 4, s_signed)) = slot_aliases.get(val)
                {
                    slot_aliases.insert(*dst, (slot, 4, s_signed));
                    changed = true;
                }
            }
        }
    }

    (remat_addrs, slot_aliases)
}

/// Returns the number of leading scalar parameters (`<= 4` bytes, up to 4) passed in `r0..r3`
/// under the internal `pi32v2` register ABI (#465).
pub(crate) fn internal_reg_param_count(program: &IrProgram, f: &IrFunction) -> usize {
    f.locals
        .iter()
        .take(f.param_count.min(4))
        .take_while(|l| matches!(type_size(program, &l.ty), 1 | 2 | 4))
        .count()
}

pub(crate) fn inst_clobbers_r3(program: &IrProgram, inst: &IrInst) -> bool {
    match inst {
        IrInst::Call { .. }
        | IrInst::ExternCall { .. }
        | IrInst::CallIndirect { .. }
        | IrInst::StateTransition { .. }
        | IrInst::StateDispatch { .. }
        | IrInst::InlineAsm { .. }
        | IrInst::MemCopy { .. }
        | IrInst::MemSet { .. } => true,
        IrInst::BinOp { op, ty, .. } => {
            matches!(op, IrBinOp::MulFixedTrunc | IrBinOp::Div)
                && matches!(ty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0)
                && type_size(program, ty) == 4
        }
        _ => false,
    }
}

/// Returns `true` if `inst` may use `r14` as a scratch register (for `c > start && c <= end`),
/// or is a `LoadPtr` (which may require `r14` for `shared_le16`/`shared_idx` or large offsets).
pub(crate) fn inst_clobbers_r14(program: &IrProgram, inst: &IrInst) -> bool {
    inst_clobbers_r2(program, inst)
        || matches!(
            inst,
            IrInst::LoadPtr { .. }
                | IrInst::BinOp {
                    op: IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge,
                    ..
                }
        )
}

pub(crate) fn inst_clobbers_r2(program: &IrProgram, inst: &IrInst) -> bool {
    inst_clobbers_r3(program, inst)
        || matches!(
            inst,
            IrInst::MemFill { .. }
                | IrInst::StorePtr { .. }
                | IrInst::Select { .. }
                | IrInst::StateTag { .. }
                | IrInst::BinOp {
                    op: IrBinOp::MulFixedTrunc | IrBinOp::Div | IrBinOp::Rem,
                    ..
                }
        )
        || matches!(inst, IrInst::IndexAddr { elem_size, .. } if !elem_size.is_power_of_two())
        || matches!(inst, IrInst::LoadPtr { ty, .. } if type_size(program, ty) > 4)
}

/// Collects narrowing `Cast` values (`to_sz` in `1|2`, non-`Bool`, `to_sz < from_sz`) whose
/// every use in `f` is a sub-word `StorePtr` (or non-canonical `StoreLocal`) of width `<= to_sz`.
/// Because those stores only write the low `to_sz` bytes, sign/zero extension on the cast result
/// is unobservable and can be skipped (#917).
pub(crate) fn collect_trunc_store_only_casts(
    program: &IrProgram,
    f: &IrFunction,
    canon_slots: &HashSet<SlotId>,
) -> HashSet<ValueId> {
    let mut cands: HashMap<ValueId, u16> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let IrInst::Cast {
                dst,
                from_ty,
                to_ty,
                ..
            } = inst
                && !matches!(to_ty, IrType::Bool)
            {
                let from_sz = type_size(program, from_ty);
                let to_sz = type_size(program, to_ty);
                if matches!(to_sz, 1 | 2) && to_sz < from_sz {
                    cands.insert(*dst, to_sz);
                }
            }
        }
    }
    if cands.is_empty() {
        return HashSet::new();
    }
    let mut has_valid_use: HashSet<ValueId> = HashSet::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::StorePtr { addr, val, ty, .. } => {
                    cands.remove(addr);
                    if let Some(&to_sz) = cands.get(val) {
                        if type_size(program, ty) <= to_sz {
                            has_valid_use.insert(*val);
                        } else {
                            cands.remove(val);
                        }
                    }
                }
                IrInst::StoreLocal { slot, val, ty } => {
                    if let Some(&to_sz) = cands.get(val) {
                        if type_size(program, ty) <= to_sz && !canon_slots.contains(slot) {
                            has_valid_use.insert(*val);
                        } else {
                            cands.remove(val);
                        }
                    }
                }
                _ => {
                    inst.for_each_use(|u| {
                        cands.remove(&u);
                    });
                }
            }
        }
        match &bb.term {
            aun_ir::Terminator::Branch { cond, .. } => {
                cands.remove(cond);
            }
            aun_ir::Terminator::Return(Some(v)) => {
                cands.remove(v);
            }
            _ => {}
        }
    }
    cands
        .into_keys()
        .filter(|v| has_valid_use.contains(v))
        .collect()
}

/// Collects SSA values whose defining instruction is guaranteed to leave the value
/// already sign- or zero-extended to 32 bits for its `(byte_size, signed)` type (#455, #456).
pub(crate) fn collect_known_val_exts(
    program: &IrProgram,
    f: &IrFunction,
) -> HashMap<ValueId, (u16, bool)> {
    let mut out = HashMap::new();
    let is_signed = |ty: &IrType| -> bool {
        match ty {
            IrType::Int(it) => it.is_signed(),
            IrType::Fixed { base, .. } => base.is_signed(),
            _ => false,
        }
    };
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::LoadPtr { dst, ty, .. }
                | IrInst::LoadLocal { dst, ty, .. }
                | IrInst::Select { dst, ty, .. }
                | IrInst::ConstInt { dst, ty, .. } => {
                    let sz = type_size(program, ty);
                    if sz < 4 {
                        out.insert(*dst, (sz, is_signed(ty)));
                    }
                }
                IrInst::Cast { dst, to_ty, .. } => {
                    let sz = type_size(program, to_ty);
                    if sz < 4 {
                        out.insert(*dst, (sz, is_signed(to_ty)));
                    }
                }
                IrInst::ConstBool { dst, .. }
                | IrInst::BinOp {
                    dst,
                    op:
                        IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge,
                    ..
                } => {
                    out.insert(*dst, (1, false));
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Shr | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor,
                    ty,
                    ..
                } => {
                    let sz = type_size(program, ty);
                    let signed = is_signed(ty);
                    if sz < 4 && !signed {
                        out.insert(*dst, (sz, false));
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// #540: Per-function Uchiguri frame layout metadata used by [`alloc_bb`] to detect
/// instructions that clobber `r14` as a large-offset frame scratch (`off > 255/510/1020`).
pub(crate) struct R14LayoutInfo {
    slot_offs: Vec<u32>,
    val_needs_r14: HashSet<ValueId>,
    alias_slot: HashMap<ValueId, (SlotId, u16)>,
}

impl R14LayoutInfo {
    fn fits_imm(off: u32, sz: u16) -> bool {
        match sz {
            1 => off <= 255,
            2 => off <= 510 && off.is_multiple_of(2),
            4 => off <= 1020 && off.is_multiple_of(4),
            _ => false,
        }
    }

    pub(crate) fn build(
        program: &IrProgram,
        layout: &LayoutPi32v2,
        fid: u32,
        f: &IrFunction,
    ) -> Self {
        let slot_offs = layout
            .slot_offs
            .get(fid as usize)
            .cloned()
            .unwrap_or_default();
        let (remat_addrs, all_aliases) =
            collect_remat_and_aliases(program, layout, fid, f, &HashMap::new());
        let mut val_needs_r14 = HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst()
                    && !remat_addrs.contains_key(&d)
                    && let Some(&off) = layout.val_offs.get(&(fid, d))
                {
                    let sz = layout.val_sizes.get(&(fid, d)).copied().unwrap_or(4);
                    if !Self::fits_imm(off, sz) {
                        val_needs_r14.insert(d);
                    }
                }
            }
        }
        let alias_slot = all_aliases
            .into_iter()
            .map(|(v, (s, sz, _))| (v, (s, sz)))
            .collect();
        Self {
            slot_offs,
            val_needs_r14,
            alias_slot,
        }
    }

    #[cfg(test)]
    fn empty() -> Self {
        Self {
            slot_offs: Vec::new(),
            val_needs_r14: HashSet::new(),
            alias_slot: HashMap::new(),
        }
    }

    fn slot_clobbers(&self, slot: SlotId, sz: u16, cross_slot_regs: &HashMap<SlotId, u8>) -> bool {
        !cross_slot_regs.contains_key(&slot)
            && self
                .slot_offs
                .get(slot as usize)
                .is_some_and(|&off| !Self::fits_imm(off, sz))
    }
}

/// Allocates intra-block SSA temporaries for every block in `f`, returning:
/// - `per_bb_regs[bi]`: map of intra-block `ValueId -> reg` (`r3` or free `r4..r13`)
/// - `max_callee_reg`: highest callee-saved register (`4..=13`) used by intra-block allocation (0 if none)
#[allow(clippy::too_many_arguments)]
pub(crate) fn allocate_intra_block_regs(
    program: &IrProgram,
    layout: &LayoutPi32v2,
    fid: u32,
    f: &IrFunction,
    fn_val_sizes: &HashMap<ValueId, u16>,
    avail_pool: &[u8],
    used_cross_regs: &HashSet<u8>,
    cross_slot_regs: &HashMap<SlotId, u8>,
    cross_val_regs: &HashMap<ValueId, u8>,
    cur_consts: &HashMap<ValueId, (u64, u16)>,
) -> (Vec<HashMap<ValueId, u8>>, u8, IntraRealloc) {
    let r14_info = R14LayoutInfo::build(program, layout, fid, f);
    // Identify all values used in >1 block (or in any Phi). Those are cross-block and excluded.
    let mut def_block: HashMap<ValueId, usize> = HashMap::new();
    for (bi, bb) in f.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                def_block.insert(d, bi);
            }
        }
    }
    let mut cross_block_vals: HashSet<ValueId> = HashSet::new();
    for (bi, bb) in f.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if let IrInst::Phi { dst, incoming, .. } = inst {
                cross_block_vals.insert(*dst);
                for &(_, v) in incoming {
                    cross_block_vals.insert(v);
                }
                continue;
            }
            inst.for_each_use(|v| {
                if def_block.get(&v).copied() != Some(bi) {
                    cross_block_vals.insert(v);
                }
            });
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                if def_block.get(&v).copied() != Some(bi) {
                    cross_block_vals.insert(v);
                }
            }
            _ => {}
        }
    }

    // #448 / #520: Compute per-BB cross-block register liveness (`live_in`, `live_out`, `touched`)
    // so compute-dense blocks reuse both completely-free callee-saved registers AND dead holes
    // of cross-block registers (e.g. before a block's Phi stores or after a block's last use).
    let (live_in_cross, live_out_cross, touch_cross) =
        compute_cross_reg_liveness(f, cross_slot_regs, cross_val_regs);

    let mut per_bb_regs: Vec<HashMap<ValueId, u8>> = Vec::with_capacity(f.blocks.len());
    let mut per_bb_free: Vec<Vec<u8>> = Vec::with_capacity(f.blocks.len());
    let mut per_bb_hole_pool: Vec<Vec<u8>> = Vec::with_capacity(f.blocks.len());
    let mut max_callee_reg: u8 = 0;

    for (bi, bb) in f.blocks.iter().enumerate() {
        let busy = live_in_cross[bi] | live_out_cross[bi] | touch_cross[bi];
        let mut bb_free_callee: Vec<u8> = Vec::with_capacity(avail_pool.len());
        let mut bb_hole_callee: Vec<u8> = Vec::new();
        // Prefer registers already saved in prologue (zero extra push/pop cost), then fresh ones.
        for &r in avail_pool {
            if (busy & (1u16 << r)) == 0 && used_cross_regs.contains(&r) {
                bb_free_callee.push(r);
            } else if (busy & (1u16 << r)) != 0 && used_cross_regs.contains(&r) {
                // Cross-block register may have dead holes within `bb` (before first def,
                // after last use, or between a last use and a later redefinition).
                bb_hole_callee.push(r);
            }
        }
        for &r in avail_pool {
            if (busy & (1u16 << r)) == 0 && !used_cross_regs.contains(&r) {
                bb_free_callee.push(r);
            }
        }
        let (bb_map, bb_max) = alloc_bb(
            program,
            bb,
            fn_val_sizes,
            &bb_free_callee,
            &bb_hole_callee,
            live_out_cross[bi],
            cross_slot_regs,
            cross_val_regs,
            cur_consts,
            &cross_block_vals,
            &r14_info,
        );
        max_callee_reg = max_callee_reg.max(bb_max);
        per_bb_regs.push(bb_map);
        per_bb_free.push(bb_free_callee);
        per_bb_hole_pool.push(bb_hole_callee);
    }

    (
        per_bb_regs,
        max_callee_reg,
        IntraRealloc {
            cross_block_vals,
            per_bb_free,
            per_bb_hole_pool,
            live_out_cross,
            r14_info,
        },
    )
}

/// What [`allocate_intra_block_regs`] needs to re-run one block's allocation with a smaller
/// callee-saved pool (#501: [`hoist_per_loop_spills`] trades intra temps for loop invariants).
pub(crate) struct IntraRealloc {
    cross_block_vals: HashSet<ValueId>,
    per_bb_free: Vec<Vec<u8>>,
    per_bb_hole_pool: Vec<Vec<u8>>,
    live_out_cross: Vec<u16>,
    r14_info: R14LayoutInfo,
}

/// Computes per-block bitmasks `(live_in, live_out, touched)` of cross-block registers
/// (`cross_slot_regs` and `cross_val_regs`).
fn compute_cross_reg_liveness(
    f: &IrFunction,
    cross_slot_regs: &HashMap<SlotId, u8>,
    cross_val_regs: &HashMap<ValueId, u8>,
) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let nb = f.blocks.len();
    let id_to_idx: HashMap<BlockId, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    let mut use_m = vec![0u16; nb];
    let mut def_m = vec![0u16; nb];
    let mut touch_m = vec![0u16; nb];
    let mut phi_edge_use = vec![0u16; nb];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];

    for (bi, bb) in f.blocks.iter().enumerate() {
        let mark_use = |r: u8, um: &mut u16, dm: u16, tm: &mut u16| {
            let bit = 1u16 << r;
            *tm |= bit;
            if (dm & bit) == 0 {
                *um |= bit;
            }
        };
        let mark_def = |r: u8, dm: &mut u16, tm: &mut u16| {
            let bit = 1u16 << r;
            *tm |= bit;
            *dm |= bit;
        };

        for inst in &bb.insts {
            if let IrInst::Phi { dst, incoming, .. } = inst {
                if let Some(&dr) = cross_val_regs.get(dst) {
                    mark_def(dr, &mut def_m[bi], &mut touch_m[bi]);
                }
                for &(pred_id, v) in incoming {
                    if let Some(&pi) = id_to_idx.get(&pred_id) {
                        if let Some(&vr) = cross_val_regs.get(&v) {
                            phi_edge_use[pi] |= 1u16 << vr;
                            touch_m[pi] |= 1u16 << vr;
                        }
                        if let Some(&dr) = cross_val_regs.get(dst) {
                            touch_m[pi] |= 1u16 << dr;
                        }
                    }
                }
                continue;
            }
            if let IrInst::LoadLocal { slot, .. } = inst
                && let Some(&sr) = cross_slot_regs.get(slot)
            {
                mark_use(sr, &mut use_m[bi], def_m[bi], &mut touch_m[bi]);
            }
            inst.for_each_use(|v| {
                if let Some(&vr) = cross_val_regs.get(&v) {
                    mark_use(vr, &mut use_m[bi], def_m[bi], &mut touch_m[bi]);
                }
            });
            if let IrInst::StoreLocal { slot, .. } = inst
                && let Some(&sr) = cross_slot_regs.get(slot)
            {
                mark_def(sr, &mut def_m[bi], &mut touch_m[bi]);
            }
            if let Some(d) = inst.dst()
                && let Some(&dr) = cross_val_regs.get(&d)
            {
                mark_def(dr, &mut def_m[bi], &mut touch_m[bi]);
            }
        }
        match &bb.term {
            Terminator::Return(Some(v)) => {
                if let Some(&vr) = cross_val_regs.get(v) {
                    mark_use(vr, &mut use_m[bi], def_m[bi], &mut touch_m[bi]);
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                if let Some(&vr) = cross_val_regs.get(cond) {
                    mark_use(vr, &mut use_m[bi], def_m[bi], &mut touch_m[bi]);
                }
                if let Some(&ti) = id_to_idx.get(then_bb) {
                    succs[bi].push(ti);
                }
                if let Some(&ei) = id_to_idx.get(else_bb) {
                    succs[bi].push(ei);
                }
            }
            Terminator::Goto(t) => {
                if let Some(&ti) = id_to_idx.get(t) {
                    succs[bi].push(ti);
                }
            }
            Terminator::Return(None) | Terminator::Unreachable => {}
        }
    }

    let mut live_in = vec![0u16; nb];
    let mut live_out = vec![0u16; nb];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..nb).rev() {
            let mut out = phi_edge_use[bi];
            for &si in &succs[bi] {
                out |= live_in[si];
            }
            let lin = use_m[bi] | (out & !def_m[bi]);
            if out != live_out[bi] || lin != live_in[bi] {
                live_out[bi] = out;
                live_in[bi] = lin;
                changed = true;
            }
        }
    }

    (live_in, live_out, touch_m)
}

#[allow(clippy::too_many_arguments)]
fn alloc_bb(
    program: &IrProgram,
    bb: &BasicBlock,
    fn_val_sizes: &HashMap<ValueId, u16>,
    free_callee: &[u8],
    hole_callee: &[u8],
    live_out_cross: u16,
    cross_slot_regs: &HashMap<SlotId, u8>,
    cross_val_regs: &HashMap<ValueId, u8>,
    cur_consts: &HashMap<ValueId, (u64, u16)>,
    cross_block_vals: &HashSet<ValueId>,
    r14_info: &R14LayoutInfo,
) -> (HashMap<ValueId, u8>, u8) {
    let n = bb.insts.len();
    let mut def_pos: HashMap<ValueId, usize> = HashMap::new();
    let mut last_use: HashMap<ValueId, usize> = HashMap::new();
    let mut r3_clobbers: Vec<usize> = Vec::new();
    let mut r2_clobbers: Vec<usize> = Vec::new();
    let mut r14_clobbers_set: Vec<bool> = vec![false; n];
    // Track intra-BB `Cmp` operands and `Cast(i32 -> i16)` sources so that deferred `Cmp + Select`
    // (#446/#447) keeps `lhs`/`rhs`/`cast_val` live until the consuming `Select`.
    let mut bb_cmp_ops: HashMap<ValueId, (ValueId, ValueId)> = HashMap::new();
    let mut bb_cast_src: HashMap<ValueId, ValueId> = HashMap::new();

    for (ii, inst) in bb.insts.iter().enumerate() {
        if inst_clobbers_r3(program, inst) {
            r3_clobbers.push(ii);
        }
        if inst_clobbers_r2(program, inst) {
            r2_clobbers.push(ii);
        }
        if inst_clobbers_r14(program, inst) {
            r14_clobbers_set[ii] = true;
        }
        inst.for_each_use(|v| {
            if def_pos.contains_key(&v) {
                last_use.insert(v, ii);
            }
        });
        if let IrInst::Select {
            cond,
            true_val,
            false_val,
            ..
        } = inst
        {
            if let Some(&(cl, cr)) = bb_cmp_ops.get(cond) {
                if def_pos.contains_key(&cl) {
                    last_use.insert(cl, ii);
                }
                if def_pos.contains_key(&cr) {
                    last_use.insert(cr, ii);
                }
            }
            for &arm in &[true_val, false_val] {
                if let Some(&src) = bb_cast_src.get(arm)
                    && def_pos.contains_key(&src)
                {
                    last_use.insert(src, ii);
                }
            }
        }
        match inst {
            IrInst::BinOp {
                dst,
                op:
                    IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge,
                lhs,
                rhs,
                ..
            } => {
                bb_cmp_ops.insert(*dst, (*lhs, *rhs));
            }
            IrInst::Cast { dst, val, .. } => {
                bb_cast_src.insert(*dst, *val);
            }
            _ => {}
        }
        if let Some(d) = inst.dst()
            && !matches!(inst, IrInst::Phi { .. })
            && !cross_val_regs.contains_key(&d)
            && !cur_consts.contains_key(&d)
            && !cross_block_vals.contains(&d)
            && matches!(fn_val_sizes.get(&d).copied().unwrap_or(4), 1 | 2 | 4)
        {
            def_pos.insert(d, ii);
        }
    }
    // #500: a 1-use compare consumed as a `Select` condition in this block is deferred and
    // fused into the `Select` (`smin`/`smax` or predicated `if`), so the boolean itself is never
    // materialized; giving it a register only blocks loop-wide register reuse.
    let mut bb_uses: HashMap<ValueId, usize> = HashMap::new();
    let mut select_conds: HashSet<ValueId> = HashSet::new();
    for inst in &bb.insts {
        inst.for_each_use(|v| *bb_uses.entry(v).or_default() += 1);
        if let IrInst::Select { cond, .. } = inst {
            select_conds.insert(*cond);
        }
    }
    if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
        *bb_uses.entry(v).or_default() += 1;
    }
    for d in bb_cmp_ops.keys() {
        if select_conds.contains(d) && bb_uses.get(d).copied() == Some(1) {
            def_pos.remove(d);
        }
    }
    // #500: clamp-shaped `Select(cmp(x, C1), C2, a)` with `a` = `x` or `x as T`. In a 2-sided
    // clamp the inner clamp `Select` (and the `Cast` arm) are emitted straight into the outer
    // `smin`/`smax` destination, so they never need a register of their own.
    let is_const = |v: ValueId| cur_consts.contains_key(&v);
    let signed_sz = |ty: &IrType| -> Option<u16> {
        let signed = match ty {
            IrType::Int(it) => it.is_signed(),
            IrType::Fixed { base, .. } => base.is_signed(),
            _ => false,
        };
        signed.then(|| type_size(program, ty))
    };
    // Signed 32-bit ordered compares: the only ones `select_fuse` turns into `smin`/`smax`.
    let s32_cmps: HashSet<ValueId> = bb
        .insts
        .iter()
        .filter_map(|inst| match inst {
            IrInst::BinOp {
                dst,
                op: IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge,
                ty,
                ..
            } if signed_sz(ty) == Some(4) => Some(*dst),
            _ => None,
        })
        .collect();
    let mut clamp: HashMap<ValueId, (ValueId, ValueId)> = HashMap::new(); // dst -> (x, arm)
    for inst in &bb.insts {
        if let IrInst::Select {
            dst,
            cond,
            true_val,
            false_val,
            ty,
        } = inst
            && s32_cmps.contains(cond)
            && matches!(signed_sz(ty), Some(2 | 4))
            && let Some(&(cl, cr)) = bb_cmp_ops.get(cond)
            && is_const(cl) != is_const(cr)
            && is_const(*true_val) != is_const(*false_val)
        {
            let x = if is_const(cl) { cr } else { cl };
            let arm = if is_const(*true_val) {
                *false_val
            } else {
                *true_val
            };
            if arm == x
                || bb_cast_src.get(&arm) == Some(&x)
                || clamp.get(&arm).is_some_and(|c| c.0 == x)
            {
                clamp.insert(*dst, (x, arm));
            }
        }
    }
    let single_use = |v: &ValueId| bb_uses.get(v).copied() == Some(1);
    // Only the signed `i32 -> i16` cast arm is fused (`x as| i16`); narrower clamps still
    // materialize their cast.
    let fused_cast = |arm: &ValueId| {
        bb_cast_src.get(arm).is_some_and(|src| {
            fn_val_sizes.get(arm).copied() == Some(2) && fn_val_sizes.get(src).copied() == Some(4)
        }) && single_use(arm)
    };
    for &(x, arm) in clamp.values() {
        if let Some(&(_, inner_arm)) = clamp.get(&arm)
            && single_use(&arm)
        {
            def_pos.remove(&arm);
            if inner_arm != x && fused_cast(&inner_arm) {
                def_pos.remove(&inner_arm);
            }
        } else if arm != x && fused_cast(&arm) {
            def_pos.remove(&arm);
        }
    }
    // #501: mirror the codegen fusions that never materialize a value, so they hold no
    // register: the #453 RMW accumulate (`ld; ...; sum = ld + d; [addr] = sum` ->
    // `[rA+off] += rD`) and #450/#488 constant-offset addresses folded into `[rBase+imm]`.
    let mut rmw_ld: HashSet<usize> = HashSet::new();
    let mut rmw_add: HashMap<usize, ValueId> = HashMap::new(); // k_add -> addr
    for (k_ld, inst) in bb.insts.iter().enumerate() {
        let IrInst::LoadPtr {
            dst: ld,
            addr,
            ty,
            volatile: false,
        } = inst
        else {
            continue;
        };
        if type_size(program, ty) != 4 || !single_use(ld) || !def_pos.contains_key(ld) {
            continue;
        }
        for k_add in (k_ld + 1)..n.saturating_sub(1) {
            if let IrInst::BinOp {
                dst: sum,
                op: IrBinOp::Add,
                ty: add_ty,
                lhs,
                rhs,
                ..
            } = &bb.insts[k_add]
                && (lhs == ld || rhs == ld)
            {
                if type_size(program, add_ty) == 4
                    && single_use(sum)
                    && def_pos.contains_key(sum)
                    && matches!(&bb.insts[k_add + 1], IrInst::StorePtr {
                        addr: st_addr,
                        val: st_val,
                        ty: st_ty,
                        volatile: false,
                    } if st_addr == addr && st_val == sum && type_size(program, st_ty) == 4)
                {
                    def_pos.remove(ld);
                    def_pos.remove(sum);
                    rmw_ld.insert(k_ld);
                    rmw_add.insert(k_add, *addr);
                }
                break;
            }
            if !crate::select_fuse::is_pure_rhs_for_rmw(&bb.insts[k_add]) {
                break;
            }
        }
    }
    let mut addr_defs: HashMap<ValueId, (usize, ValueId, u32)> = HashMap::new();
    for (ii, inst) in bb.insts.iter().enumerate() {
        let cand = match inst {
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => Some((*dst, *base, u32::from(*byte_offset))),
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                ..
            } => cur_consts
                .get(index)
                .and_then(|&(c, _)| (c as u32).checked_mul(u32::from(*elem_size)))
                .map(|off| (*dst, *base, off)),
            IrInst::BinOp {
                dst,
                op: IrBinOp::Add,
                ty,
                lhs,
                rhs,
                ..
            } if type_size(program, ty) == 4 => {
                if let Some(&(c, _)) = cur_consts.get(rhs)
                    && (c as u32) <= 1020
                {
                    Some((*dst, *lhs, c as u32))
                } else if let Some(&(c, _)) = cur_consts.get(lhs)
                    && (c as u32) <= 1020
                {
                    Some((*dst, *rhs, c as u32))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((d, base, off)) = cand
            && def_pos.contains_key(&d)
        {
            addr_defs.insert(d, (ii, base, off));
        }
    }
    let mut folded: HashMap<ValueId, usize> = HashMap::new();
    for (ii, inst) in bb.insts.iter().enumerate() {
        if let Some(addr) = rmw_add.get(&ii) {
            if let Some(&(def_ii, _, off)) = addr_defs.get(addr)
                && def_ii < ii
                && off <= 4095
                && off.is_multiple_of(4)
            {
                *folded.entry(*addr).or_default() += 2;
            }
            continue;
        }
        if rmw_ld.contains(&ii) || (ii > 0 && rmw_add.contains_key(&(ii - 1))) {
            continue;
        }
        let (addr, sz) = match inst {
            IrInst::LoadPtr {
                addr,
                ty,
                volatile: false,
                ..
            }
            | IrInst::StorePtr {
                addr,
                ty,
                volatile: false,
                ..
            } => (*addr, type_size(program, ty)),
            _ => continue,
        };
        let fits_imm = |off: u32| match sz {
            1 => off <= 255,
            2 => off <= 510 && off.is_multiple_of(2),
            4 => off <= 1020 && off.is_multiple_of(4),
            _ => false,
        };
        if let Some(&(def_ii, _, off)) = addr_defs.get(&addr)
            && def_ii < ii
            && fits_imm(off)
        {
            *folded.entry(addr).or_default() += 1;
        }
    }
    let mut folded_addr_base: HashMap<ValueId, ValueId> = HashMap::new();
    for (addr, (_, base, _)) in addr_defs {
        if bb_uses.get(&addr).copied().unwrap_or(0) > 0
            && folded.get(&addr).copied() == bb_uses.get(&addr).copied()
        {
            def_pos.remove(&addr);
            folded_addr_base.insert(addr, base);
            // The folded `[rBase+imm]` reads `base` at the addresses' last use.
            if let Some(&e) = last_use.get(&addr)
                && def_pos.contains_key(&base)
            {
                let be = last_use.entry(base).or_insert(e);
                *be = (*be).max(e);
            }
        }
    }
    match bb.term {
        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
            if def_pos.contains_key(&v) {
                last_use.insert(v, n);
            }
        }
        _ => {}
    }

    // Build sorted intervals `(start, end, vid)` for values actually used within this BB.
    // #467 / #468: If an intra-BB `LoadLocal(slot)` loads a register-allocated local
    // (`cross_slot_regs[slot] = sreg`) and no `StoreLocal(slot, ...)` overwrites `slot`
    // strictly before `last_use`, alias `vid -> sreg` directly (0 copy, 0 spill, 0 pool reg!).
    let mut bb_regs: HashMap<ValueId, u8> = HashMap::new();
    let mut intervals: Vec<(usize, usize, ValueId)> = Vec::with_capacity(def_pos.len());
    for (v, s) in def_pos {
        let Some(&e) = last_use.get(&v) else {
            continue;
        };
        if let IrInst::LoadLocal { slot, .. } = &bb.insts[s]
            && let Some(&sreg) = cross_slot_regs.get(slot)
        {
            let store_end = e.min(bb.insts.len());
            let sreg_overwritten = bb.insts[(s + 1)..store_end].iter().any(|inst| {
                matches!(inst, IrInst::StoreLocal { slot: st, .. } if cross_slot_regs.get(st) == Some(&sreg))
                    || inst
                        .dst()
                        .is_some_and(|d| cross_val_regs.get(&d) == Some(&sreg))
            });
            if !sreg_overwritten {
                bb_regs.insert(v, sreg);
                continue;
            }
        }
        intervals.push((s, e, v));
    }
    intervals.sort_unstable_by_key(|&(s, e, v)| (s, e, v));

    // Linear scan: track `active: Vec<(end, reg, vid)>`.
    let mut uses_in_bb: HashMap<ValueId, usize> = HashMap::new();
    for inst in &bb.insts {
        inst.for_each_use(|v| *uses_in_bb.entry(v).or_default() += 1);
    }
    match bb.term {
        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
            *uses_in_bb.entry(v).or_default() += 1;
        }
        _ => {}
    }

    // #520: Compute per-instruction cross-block register liveness inside `bb` so intra-block
    // temps can reuse callee-saved registers in `hole_callee` before their first def (e.g.
    // before Phi stores) or after their last use (e.g. dead Catmull-Rom inputs).
    let (x_use, x_def, x_live_before, x_live_after, x_term_live) =
        if hole_callee.is_empty() || n == 0 {
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                live_out_cross,
            )
        } else {
            let mut x_use = vec![0u16; n];
            let mut x_def = vec![0u16; n];
            let mut x_term_use = 0u16;
            // Track LoadLocal aliases (`dst -> cross reg`) so aliased reads keep `r` live to last use.
            // Seed with `bb_regs`, which currently contains only aliased `LoadLocal`s.
            let mut aliased_load_reg: HashMap<ValueId, u8> = bb_regs.clone();
            let mark_cross_use = |v: ValueId, mask: &mut u16, aliases: &HashMap<ValueId, u8>| {
                let mut cur = v;
                for _ in 0..4 {
                    if let Some(&r) = cross_val_regs.get(&cur).or_else(|| aliases.get(&cur)) {
                        *mask |= 1u16 << r;
                    }
                    if let Some(&base) = folded_addr_base.get(&cur) {
                        cur = base;
                    } else {
                        break;
                    }
                }
            };
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let IrInst::Phi { dst, .. } = inst {
                    if let Some(&r) = cross_val_regs.get(dst) {
                        x_def[ii] |= 1u16 << r;
                    }
                    continue;
                }
                if let IrInst::LoadLocal { dst, slot, .. } = inst
                    && let Some(&r) = cross_slot_regs.get(slot)
                {
                    x_use[ii] |= 1u16 << r;
                    if aun_ir::regalloc::can_alias_load_local_to_fn_reg(
                        bb,
                        ii,
                        *dst,
                        *slot,
                        r,
                        cross_slot_regs,
                        cross_val_regs,
                    ) {
                        aliased_load_reg.insert(*dst, r);
                    }
                }
                inst.for_each_use(|v| mark_cross_use(v, &mut x_use[ii], &aliased_load_reg));
                if let Some(&addr) = rmw_add.get(&ii) {
                    mark_cross_use(addr, &mut x_use[ii], &aliased_load_reg);
                }
                if let IrInst::Select {
                    cond,
                    true_val,
                    false_val,
                    ..
                } = inst
                {
                    if let Some(&(cl, cr)) = bb_cmp_ops.get(cond) {
                        mark_cross_use(cl, &mut x_use[ii], &aliased_load_reg);
                        mark_cross_use(cr, &mut x_use[ii], &aliased_load_reg);
                    }
                    for &arm in &[true_val, false_val] {
                        if let Some(&src) = bb_cast_src.get(arm) {
                            mark_cross_use(src, &mut x_use[ii], &aliased_load_reg);
                        }
                    }
                }
                if let IrInst::StoreLocal { slot, .. } = inst
                    && let Some(&r) = cross_slot_regs.get(slot)
                {
                    x_def[ii] |= 1u16 << r;
                }
                if let Some(d) = inst.dst()
                    && let Some(&r) = cross_val_regs.get(&d)
                {
                    x_def[ii] |= 1u16 << r;
                }
            }
            match bb.term {
                Terminator::Return(Some(v)) => {
                    mark_cross_use(v, &mut x_term_use, &aliased_load_reg);
                }
                Terminator::Branch { cond: v, .. } => {
                    mark_cross_use(v, &mut x_term_use, &aliased_load_reg);
                    if let Some(&(cl, cr)) = bb_cmp_ops.get(&v) {
                        mark_cross_use(cl, &mut x_term_use, &aliased_load_reg);
                        mark_cross_use(cr, &mut x_term_use, &aliased_load_reg);
                    }
                }
                _ => {}
            }
            let x_term_live = live_out_cross | x_term_use;
            let mut x_live_before = vec![0u16; n];
            let mut x_live_after = vec![0u16; n];
            let mut live = x_term_live;
            for ii in (0..n).rev() {
                x_live_after[ii] = live;
                live = (live & !x_def[ii]) | x_use[ii];
                x_live_before[ii] = live;
            }
            (x_use, x_def, x_live_before, x_live_after, x_term_live)
        };
    let is_multi_step_inst = |inst: &IrInst| {
        matches!(
            inst,
            IrInst::Select { .. }
                | IrInst::InlineAsm { .. }
                | IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::BinOp {
                    op: IrBinOp::Div | IrBinOp::Rem | IrBinOp::MulFixedTrunc,
                    ..
                }
        )
    };
    let hole_ok = |r: u8, start: usize, end: usize| -> bool {
        if !hole_callee.contains(&r) || x_live_after.is_empty() {
            return false;
        }
        let bit = 1u16 << r;
        if ((x_live_after[start] | x_def[start]) & bit) != 0 {
            return false;
        }
        if is_multi_step_inst(&bb.insts[start]) && (x_use[start] & bit) != 0 {
            return false;
        }
        for k in (start + 1)..end.min(n) {
            if ((x_live_before[k] | x_def[k] | x_live_after[k]) & bit) != 0 {
                return false;
            }
        }
        if end < n {
            if ((x_use[end] | x_live_before[end]) & bit) != 0 {
                return false;
            }
            if is_multi_step_inst(&bb.insts[end]) && (x_def[end] & bit) != 0 {
                return false;
            }
            true
        } else {
            (x_term_live & bit) == 0
        }
    };

    // #537: Track which `hole_callee` registers are wanted as `StoreLocal` destinations by
    // later intervals in this BB so unrelated temps avoid stealing them and spilling a tap.
    let mut store_hole_wants: Vec<(usize, usize, u8)> = Vec::new();
    for &(s, e, vid) in &intervals {
        if e < n
            && let IrInst::StoreLocal { slot, val, .. } = &bb.insts[e]
            && *val == vid
            && let Some(&r) = cross_slot_regs.get(slot)
            && hole_callee.contains(&r)
        {
            store_hole_wants.push((s, e, r));
        }
    }

    let val_frame_clobbers_r14 = |v: ValueId, regs: &HashMap<ValueId, u8>| -> bool {
        if cross_val_regs.contains_key(&v) || cur_consts.contains_key(&v) || regs.contains_key(&v) {
            return false;
        }
        r14_info.val_needs_r14.contains(&v)
            || r14_info
                .alias_slot
                .get(&v)
                .is_some_and(|&(slot, a_sz)| r14_info.slot_clobbers(slot, a_sz, cross_slot_regs))
    };
    let inst_frame_clobbers_r14 = |inst: &IrInst, regs: &HashMap<ValueId, u8>| -> bool {
        match inst {
            IrInst::Phi { .. } => return false,
            IrInst::LoadLocal { dst, slot, ty } => {
                if r14_info.slot_clobbers(*slot, type_size(program, ty), cross_slot_regs) {
                    return true;
                }
                return val_frame_clobbers_r14(*dst, regs);
            }
            IrInst::StoreLocal { slot, val, ty } => {
                if r14_info.slot_clobbers(*slot, type_size(program, ty), cross_slot_regs) {
                    return true;
                }
                return val_frame_clobbers_r14(*val, regs);
            }
            _ => {}
        }
        if let Some(d) = inst.dst()
            && val_frame_clobbers_r14(d, regs)
        {
            return true;
        }
        let mut op_clobbers = false;
        inst.for_each_use(|u| {
            if val_frame_clobbers_r14(u, regs) {
                op_clobbers = true;
            }
        });
        op_clobbers
    };

    // #540: Fixed-point linear scan. Any instruction that loads or stores an actually-spilled
    // value or unpromoted local slot at an offset exceeding pi32v2 immediate range (> 255/510/1020)
    // clobbers `r14`; mark such sites and re-run if any `r14`-allocated interval crossed one.
    let aliased_bb_regs = bb_regs;
    loop {
        let mut bb_regs: HashMap<ValueId, u8> = aliased_bb_regs.clone();
        let mut active: Vec<(usize, u8, ValueId)> = Vec::new();
        let mut max_callee_reg: u8 = 0;

        for &(start, end, vid) in &intervals {
            // Expire intervals whose last use is `<= start` (a register freed at `start` can be
            // reused for the destination defined at `start`, since inputs are read before dst write).
            active.retain(|&(a_end, _, _)| a_end > start);

            // Include `c == end`: instructions like `InlineAsm` (outputs read after asm body) or
            // `StorePtr` (scratch use while evaluating operands) can clobber `r2`/`r3`/`r14` at `end`.
            let crosses_r3 = r3_clobbers.iter().any(|&c| c > start && c <= end);
            let crosses_r2 = r2_clobbers.iter().any(|&c| c > start && c <= end);
            let r14_end = end.min(n.saturating_sub(1));
            let crosses_r14 =
                start < r14_end && r14_clobbers_set[(start + 1)..=r14_end].iter().any(|&b| b);
            let reg_in_use = |r: u8| active.iter().any(|&(_, ar, _)| ar == r);

            let reg_ok = |r: u8| {
                !reg_in_use(r)
                    && match r {
                        3 => !crosses_r3,
                        2 => !crosses_r2,
                        14 => !crosses_r14,
                        _ => free_callee.contains(&r) || hole_ok(r, start, end),
                    }
            };
            // #501: a `Cast` whose source dies here reuses the source register, so a no-op
            // sign/zero extension is not emitted as a copy.
            // #520: a single-use temp whose only consumer is `StoreLocal { slot -> r, val: vid }`
            // prefers `r` when `r` is in `hole_callee` and free across `[start, end]`, eliminating
            // both spill and final register-to-register move!
            let coalesce = match &bb.insts[start] {
                IrInst::Cast { val, .. } if last_use.get(val) == Some(&start) => {
                    bb_regs.get(val).copied().filter(|&r| reg_ok(r))
                }
                _ => None,
            }
            .or_else(|| {
                if end < n
                    && let IrInst::StoreLocal { slot, val, .. } = &bb.insts[end]
                    && *val == vid
                    && let Some(&r) = cross_slot_regs.get(slot)
                    && reg_ok(r)
                {
                    Some(r)
                } else {
                    None
                }
            });
            let hole_conflicts_want = |r: u8| {
                store_hole_wants
                    .iter()
                    .any(|&(ws, we, wr)| wr == r && start < we && ws < end)
            };
            let chosen = if coalesce.is_some() {
                coalesce
            } else if !crosses_r3 && !reg_in_use(3) {
                Some(3u8)
            } else if !crosses_r2 && !reg_in_use(2) {
                Some(2u8)
            } else if let Some(r) = free_callee.iter().copied().find(|&r| !reg_in_use(r)) {
                Some(r)
            } else if let Some(r) = hole_callee
                .iter()
                .copied()
                .find(|&r| !reg_in_use(r) && hole_ok(r, start, end) && !hole_conflicts_want(r))
                .or_else(|| {
                    hole_callee
                        .iter()
                        .copied()
                        .find(|&r| !reg_in_use(r) && hole_ok(r, start, end))
                })
            {
                Some(r)
            } else if !crosses_r14 && !reg_in_use(14) {
                // #476: Use caller-saved `r14` as last-resort intra-BB temporary when `r2..r13` are full.
                Some(14u8)
            } else if !crosses_r14
                && let Some(&(a_end, _, a_vid)) = active.iter().find(|&&(_, ar, _)| ar == 14)
                && uses_in_bb.get(&a_vid).copied().unwrap_or(1)
                    <= uses_in_bb.get(&vid).copied().unwrap_or(1)
                && a_end > end + 2
            {
                // #478: Evict a long-lived low-use `r14` holder in favor of a shorter-lived temp
                // so short accumulator chains don't spill 10x to `[r15]`.
                bb_regs.remove(&a_vid);
                active.retain(|&(_, ar, _)| ar != 14);
                Some(14u8)
            } else if let Some(&(_, a_reg, a_vid)) = active
                .iter()
                .filter(|&&(a_end, ar, a_vid)| {
                    a_end > end + 2
                        && uses_in_bb.get(&a_vid).copied().unwrap_or(1)
                            <= uses_in_bb.get(&vid).copied().unwrap_or(1)
                        && match ar {
                            3 => !crosses_r3,
                            2 => !crosses_r2,
                            14 => !crosses_r14,
                            _ => free_callee.contains(&ar) || hole_ok(ar, start, end),
                        }
                })
                .max_by_key(|&&(a_end, ar, _)| (a_end, ar))
            {
                // #523: Generalize the #478 eviction to every register: when the pool is full,
                // spill the furthest-ending, no-more-used holder so short temps stay in registers.
                bb_regs.remove(&a_vid);
                active.retain(|&(_, ar, _)| ar != a_reg);
                Some(a_reg)
            } else {
                None
            };

            if let Some(r) = chosen {
                bb_regs.insert(vid, r);
                active.push((end, r, vid));
                if (4..=13).contains(&r) {
                    max_callee_reg = max_callee_reg.max(r);
                }
            }
        }

        let mut newly_clobbered = false;
        for (ii, inst) in bb.insts.iter().enumerate() {
            if !r14_clobbers_set[ii] && inst_frame_clobbers_r14(inst, &bb_regs) {
                r14_clobbers_set[ii] = true;
                newly_clobbered = true;
            }
        }
        let r14_conflict = newly_clobbered
            && intervals.iter().any(|&(s, e, vid)| {
                let r14_end = e.min(n.saturating_sub(1));
                bb_regs.get(&vid) == Some(&14)
                    && s < r14_end
                    && r14_clobbers_set[(s + 1)..=r14_end].iter().any(|&b| b)
            });
        if !r14_conflict {
            return (bb_regs, max_callee_reg);
        }
    }
}

/// Thin `pi32v2` wrapper around [`aun_ir::le16::detect_le16_loads`] (max immediate halfword
/// offset 510 bytes).
pub(crate) fn detect_le16_loads(
    program: &IrProgram,
    layout: &LayoutPi32v2,
    fid: u32,
    insts: &[IrInst],
    total_uses: &HashMap<ValueId, usize>,
    cur_consts: &HashMap<ValueId, (u64, u16)>,
    cur_val_regs: &HashMap<ValueId, u8>,
) -> (HashSet<usize>, HashMap<usize, CoalescedLe16>) {
    let fn_consts32: HashMap<ValueId, (u32, u16)> = cur_consts
        .iter()
        .map(|(&v, &(c, sz))| (v, (c as u32, sz)))
        .collect();
    aun_ir::le16::detect_le16_loads(
        program,
        insts,
        total_uses,
        &fn_consts32,
        510,
        |d, target| {
            let d_reg = cur_val_regs.get(&d).copied();
            let t_reg = cur_val_regs.get(&target).copied();
            if d_reg.is_some() && d_reg == t_reg {
                return true;
            }
            if t_reg.is_none()
                && let (Some(da), Some(ta)) = (
                    layout.val_offs.get(&(fid, d)).copied(),
                    layout.val_offs.get(&(fid, target)).copied(),
                )
            {
                let dsz = u32::from(layout.val_sizes.get(&(fid, d)).copied().unwrap_or(4));
                let tsz = u32::from(layout.val_sizes.get(&(fid, target)).copied().unwrap_or(4));
                if da < ta + tsz && ta < da + dsz {
                    return true;
                }
            }
            false
        },
    )
}

/// #486: Assigns unused callee-saved registers in `avail_pool` to 32-bit constants
/// (`val > 15`) used multiple times inside natural loops, returning `(reg, u32_val)` pairs
/// to materialize once in the function prologue.
pub(crate) fn hoist_loop_consts(
    f: &IrFunction,
    avail_pool: &[u8],
    used_cross_regs: &HashSet<u8>,
    per_bb_intra_regs: &[HashMap<ValueId, u8>],
    cur_consts: &mut HashMap<ValueId, (u64, u16)>,
    cur_val_regs: &mut HashMap<ValueId, u8>,
) -> (Vec<(u8, u32)>, HashSet<ValueId>) {
    if cur_consts.is_empty() {
        return (Vec::new(), HashSet::new());
    }
    let mut used = used_cross_regs.clone();
    for m in per_bb_intra_regs {
        used.extend(m.values().copied());
    }
    let free: Vec<u8> = avail_pool
        .iter()
        .copied()
        .filter(|r| !used.contains(r))
        .collect();
    if free.is_empty() {
        return (Vec::new(), HashSet::new());
    }
    let cfg = aun_ir::cfg::Cfg::build(f);
    let loops = cfg.natural_loops();
    if loops.is_empty() {
        return (Vec::new(), HashSet::new());
    }
    let mut loop_bbs: HashSet<BlockId> = HashSet::new();
    for lp in loops {
        loop_bbs.extend(lp.body.iter().copied());
    }

    let mut val_uses: HashMap<u32, usize> = HashMap::new();
    let mut count_use = |v: ValueId| {
        if let Some(&(c, sz)) = cur_consts.get(&v)
            && sz == 4
            && (c as u32) > 31
        {
            *val_uses.entry(c as u32).or_default() += 1;
        }
    };
    for bb in &f.blocks {
        if !loop_bbs.contains(&bb.id) {
            continue;
        }
        for inst in &bb.insts {
            inst.for_each_use(&mut count_use);
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => count_use(v),
            _ => {}
        }
    }

    let mut cands: Vec<(usize, u32)> = val_uses
        .into_iter()
        .filter(|&(_, cnt)| cnt >= 2)
        .map(|(val, cnt)| (cnt, val))
        .collect();
    if cands.is_empty() {
        return (Vec::new(), HashSet::new());
    }
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut hoisted = Vec::new();
    let mut hoisted_vids = HashSet::new();
    for ((_, val_u32), reg) in cands.into_iter().zip(free) {
        let matching_vids: Vec<ValueId> = cur_consts
            .iter()
            .filter_map(|(&vid, &(c, sz))| (sz == 4 && (c as u32) == val_u32).then_some(vid))
            .collect();
        for vid in matching_vids {
            cur_consts.remove(&vid);
            cur_val_regs.insert(vid, reg);
            hoisted_vids.insert(vid);
        }
        hoisted.push((reg, val_u32));
    }
    (hoisted, hoisted_vids)
}

/// #479: Collects function-private `[r15+off]` offsets (spilled SSA values and
/// non-address-taken non-parameter local slots) for dead-store elimination.
pub(crate) fn collect_fn_ssa_offs(
    program: &IrProgram,
    layout: &LayoutPi32v2,
    fn_labels: &[String],
) -> HashMap<String, HashSet<u32>> {
    let mut fn_ssa_offs: HashMap<String, HashSet<u32>> = HashMap::new();
    for (&(fid, _), &off) in &layout.val_offs {
        fn_ssa_offs
            .entry(fn_labels[fid as usize].clone())
            .or_default()
            .insert(off);
    }
    for (fid_idx, f) in program.functions.iter().enumerate() {
        let mut addr_taken = HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::AddrLocal { slot, .. } = inst {
                    addr_taken.insert(*slot);
                }
            }
        }
        let entry = fn_ssa_offs.entry(fn_labels[fid_idx].clone()).or_default();
        for (slot_idx, &off) in layout.slot_offs[fid_idx].iter().enumerate() {
            if slot_idx >= f.param_count && !addr_taken.contains(&(slot_idx as SlotId)) {
                entry.insert(off);
            }
        }
    }
    fn_ssa_offs
}

/// #488 / #489: Promotes spilled read-only parameters and `bb0`-defined scalar values used
/// inside natural loops into unused callee-saved registers in `avail_pool`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn promote_loop_spills(
    program: &IrProgram,
    f: &IrFunction,
    val_sizes: &HashMap<ValueId, u16>,
    avail_pool: &[u8],
    per_bb_intra_regs: &[HashMap<ValueId, u8>],
    cur_consts: &HashMap<ValueId, (u64, u16)>,
    cur_slot_regs: &mut HashMap<SlotId, u8>,
    cur_val_regs: &mut HashMap<ValueId, u8>,
) -> u8 {
    let mut used: HashSet<u8> = cur_slot_regs
        .values()
        .chain(cur_val_regs.values())
        .copied()
        .collect();
    for m in per_bb_intra_regs {
        used.extend(m.values().copied());
    }
    let free: Vec<u8> = avail_pool
        .iter()
        .copied()
        .filter(|r| !used.contains(r))
        .collect();
    if free.is_empty() || f.blocks.is_empty() {
        return 0;
    }

    let cfg = aun_ir::cfg::Cfg::build(f);
    let loops = cfg.natural_loops();
    if loops.is_empty() {
        return 0;
    }
    let mut loop_bbs: HashSet<BlockId> = HashSet::new();
    for lp in loops {
        loop_bbs.extend(lp.body.iter().copied());
    }

    let mut escaped_slots: HashSet<SlotId> = HashSet::new();
    let mut written_slots: HashSet<SlotId> = HashSet::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    escaped_slots.insert(*slot);
                }
                IrInst::StoreLocal { slot, .. } => {
                    written_slots.insert(*slot);
                }
                _ => {}
            }
        }
    }

    let mut bb0_vals: HashSet<ValueId> = HashSet::new();
    for inst in &f.blocks[0].insts {
        if let Some(d) = inst.dst()
            && !matches!(inst, IrInst::Phi { .. })
            && !cur_val_regs.contains_key(&d)
            && !cur_consts.contains_key(&d)
            && matches!(val_sizes.get(&d).copied().unwrap_or(4), 1 | 2 | 4)
        {
            bb0_vals.insert(d);
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    enum Cand {
        Slot(SlotId),
        Val(ValueId),
    }
    let mut uses: HashMap<Cand, usize> = HashMap::new();
    for bb in &f.blocks {
        if !loop_bbs.contains(&bb.id) {
            continue;
        }
        for inst in &bb.insts {
            if let IrInst::LoadLocal { slot, .. } = inst
                && (*slot as usize) < f.param_count
                && !cur_slot_regs.contains_key(slot)
                && !escaped_slots.contains(slot)
                && !written_slots.contains(slot)
                && matches!(type_size(program, &f.locals[*slot as usize].ty), 1 | 2 | 4)
            {
                *uses.entry(Cand::Slot(*slot)).or_default() += 1;
            }
            inst.for_each_use(|v| {
                if bb0_vals.contains(&v) {
                    *uses.entry(Cand::Val(v)).or_default() += 1;
                }
            });
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                if bb0_vals.contains(&v) =>
            {
                *uses.entry(Cand::Val(v)).or_default() += 1;
            }
            _ => {}
        }
    }

    let mut cands: Vec<(usize, Cand)> = uses.into_iter().map(|(c, n)| (n, c)).collect();
    if cands.is_empty() {
        return 0;
    }
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut max_reg = 0u8;
    for ((_, cand), reg) in cands.into_iter().zip(free) {
        match cand {
            Cand::Slot(slot) => {
                cur_slot_regs.insert(slot, reg);
            }
            Cand::Val(vid) => {
                cur_val_regs.insert(vid, reg);
            }
        }
        max_reg = max_reg.max(reg);
    }
    max_reg
}

/// #486 / #488 / #489: Runs `promote_loop_spills` followed by `hoist_loop_consts` using
/// remaining unused callee-saved registers in `avail_pool`, returning
/// `(hoisted_consts, hoisted_vids, max_promoted_reg)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn promote_loop_spills_and_consts(
    program: &IrProgram,
    f: &IrFunction,
    val_sizes: &HashMap<ValueId, u16>,
    avail_pool: &[u8],
    per_bb_intra_regs: &[HashMap<ValueId, u8>],
    cur_consts: &mut HashMap<ValueId, (u64, u16)>,
    cur_slot_regs: &mut HashMap<SlotId, u8>,
    cur_val_regs: &mut HashMap<ValueId, u8>,
) -> (Vec<(u8, u32)>, HashSet<ValueId>, u8) {
    let spill_max = promote_loop_spills(
        program,
        f,
        val_sizes,
        avail_pool,
        per_bb_intra_regs,
        cur_consts,
        cur_slot_regs,
        cur_val_regs,
    );
    let used_after: HashSet<u8> = cur_slot_regs
        .values()
        .chain(cur_val_regs.values())
        .copied()
        .collect();
    let (hoisted_consts, hoisted_vids) = hoist_loop_consts(
        f,
        avail_pool,
        &used_after,
        per_bb_intra_regs,
        cur_consts,
        cur_val_regs,
    );
    let mut max_reg = spill_max;
    for &(r, _) in &hoisted_consts {
        max_reg = max_reg.max(r);
    }
    (hoisted_consts, hoisted_vids, max_reg)
}

#[derive(Clone, Copy)]
pub(crate) enum LoopPreloadSrc {
    Slot(SlotId, u16, bool),
    Val(ValueId, u16, bool),
    /// #500: 32-bit constant used repeatedly inside the loop (e.g. clamp bounds).
    Const(u32),
}

pub(crate) struct PerLoopSpillPlan {
    pub(crate) preheader_loads: HashMap<usize, Vec<(u8, LoopPreloadSrc)>>,
    pub(crate) bb_slot_overrides: HashMap<usize, HashMap<SlotId, u8>>,
    pub(crate) bb_val_overrides: HashMap<usize, HashMap<ValueId, u8>>,
    pub(crate) max_reg: u8,
}

impl PerLoopSpillPlan {
    pub(crate) fn apply_bb(
        &self,
        bi: usize,
        slot_regs: &mut HashMap<SlotId, u8>,
        val_regs: &mut HashMap<ValueId, u8>,
    ) {
        if let Some(sov) = self.bb_slot_overrides.get(&bi) {
            slot_regs.extend(sov.iter().map(|(&s, &r)| (s, r)));
        }
        if let Some(vov) = self.bb_val_overrides.get(&bi) {
            val_regs.extend(vov.iter().map(|(&v, &r)| (v, r)));
        }
    }

    pub(crate) fn restore_bb(
        &self,
        bi: usize,
        slot_regs: &mut HashMap<SlotId, u8>,
        val_regs: &mut HashMap<ValueId, u8>,
    ) {
        if let Some(sov) = self.bb_slot_overrides.get(&bi) {
            for s in sov.keys() {
                slot_regs.remove(s);
            }
        }
        if let Some(vov) = self.bb_val_overrides.get(&bi) {
            for v in vov.keys() {
                val_regs.remove(v);
            }
        }
    }
}

pub(crate) fn collect_fn_total_uses(f: &IrFunction) -> HashMap<ValueId, usize> {
    let mut total_uses: HashMap<ValueId, usize> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| *total_uses.entry(v).or_default() += 1);
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                *total_uses.entry(v).or_default() += 1;
            }
            _ => {}
        }
    }
    total_uses
}

/// #497: Hoists loop-invariant spilled reads (`LoadLocal` / outside-loop `ValueId`) into
/// callee-saved registers (`r4..=r13`) that are provably dead across that specific loop.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hoist_per_loop_spills(
    program: &IrProgram,
    f: &IrFunction,
    val_sizes: &HashMap<ValueId, u16>,
    avail_pool: &[u8],
    per_bb_intra_regs: &mut [HashMap<ValueId, u8>],
    intra: &IntraRealloc,
    cur_consts: &HashMap<ValueId, (u64, u16)>,
    cur_slot_regs: &HashMap<SlotId, u8>,
    cur_val_regs: &HashMap<ValueId, u8>,
) -> PerLoopSpillPlan {
    let mut plan = PerLoopSpillPlan {
        preheader_loads: HashMap::new(),
        bb_slot_overrides: HashMap::new(),
        bb_val_overrides: HashMap::new(),
        max_reg: 0,
    };
    let cfg = aun_ir::cfg::Cfg::build(f);
    let loops = cfg.natural_loops();
    if loops.is_empty() || avail_pool.is_empty() || f.blocks.is_empty() {
        return plan;
    }

    let n_bbs = f.blocks.len();
    let bb_idx: HashMap<BlockId, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let reg_bit = |r: u8| -> u16 {
        if (4..=13).contains(&r) {
            1u16 << (r - 4)
        } else {
            0
        }
    };

    // 1. Compute 10-bit callee-saved register liveness across `f.blocks`.
    let mut bb_use = vec![0u16; n_bbs];
    let mut bb_def = vec![0u16; n_bbs];
    let mut bb_intra = vec![0u16; n_bbs];
    let mut phi_edge_uses: HashMap<(usize, usize), u16> = HashMap::new();
    let mut phi_defs = vec![0u16; n_bbs];

    for (bi, bb) in f.blocks.iter().enumerate() {
        for &r in per_bb_intra_regs[bi].values() {
            bb_intra[bi] |= reg_bit(r);
        }
        for inst in &bb.insts {
            if let IrInst::Phi { dst, incoming, .. } = inst {
                if let Some(&r) = cur_val_regs.get(dst) {
                    phi_defs[bi] |= reg_bit(r);
                }
                for &(pred_id, v) in incoming {
                    if let (Some(&pi), Some(&r)) = (bb_idx.get(&pred_id), cur_val_regs.get(&v)) {
                        *phi_edge_uses.entry((pi, bi)).or_default() |= reg_bit(r);
                    }
                }
                continue;
            }
            if let IrInst::LoadLocal { slot, .. } = inst
                && let Some(&r) = cur_slot_regs.get(slot)
            {
                let b = reg_bit(r);
                if (bb_def[bi] & b) == 0 {
                    bb_use[bi] |= b;
                }
            }
            inst.for_each_use(|v| {
                if let Some(&r) = cur_val_regs.get(&v) {
                    let b = reg_bit(r);
                    if (bb_def[bi] & b) == 0 {
                        bb_use[bi] |= b;
                    }
                }
            });
            if let IrInst::StoreLocal { slot, .. } = inst
                && let Some(&r) = cur_slot_regs.get(slot)
            {
                bb_def[bi] |= reg_bit(r);
            }
            if !matches!(inst, IrInst::ConstInt { .. } | IrInst::ConstBool { .. })
                && let Some(d) = inst.dst()
                && let Some(&r) = cur_val_regs.get(&d)
            {
                bb_def[bi] |= reg_bit(r);
            }
        }
        match bb.term {
            Terminator::Branch { cond: v, .. } | Terminator::Return(Some(v)) => {
                if let Some(&r) = cur_val_regs.get(&v) {
                    let b = reg_bit(r);
                    if (bb_def[bi] & b) == 0 {
                        bb_use[bi] |= b;
                    }
                }
            }
            _ => {}
        }
    }

    let mut live_in = vec![0u16; n_bbs];
    let mut live_out = vec![0u16; n_bbs];
    loop {
        let mut changed = false;
        for bi in (0..n_bbs).rev() {
            let mut new_out = 0u16;
            for &succ_id in cfg.succs(f.blocks[bi].id) {
                if let Some(&si) = bb_idx.get(&succ_id) {
                    new_out |= live_in[si];
                    if let Some(&pe) = phi_edge_uses.get(&(bi, si)) {
                        new_out |= pe;
                    }
                }
            }
            if new_out != live_out[bi] {
                live_out[bi] = new_out;
                changed = true;
            }
            let new_in = bb_use[bi] | ((live_out[bi] & !bb_def[bi]) & !phi_defs[bi]);
            if new_in != live_in[bi] {
                live_in[bi] = new_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut escaped_slots: HashSet<SlotId> = HashSet::new();
    let mut val_def_bb: HashMap<ValueId, usize> = HashMap::new();
    for (bi, bb) in f.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst {
                escaped_slots.insert(*slot);
            }
            if let Some(d) = inst.dst() {
                val_def_bb.insert(d, bi);
            }
        }
    }

    // 2. Process innermost single-preheader loops (disjoint loop bodies).
    let mut claimed_bbs: HashSet<usize> = HashSet::new();
    let mut sorted_loops: Vec<_> = loops.to_vec();
    sorted_loops.sort_unstable_by_key(|lp| (lp.body.len(), lp.header));

    for lp in sorted_loops {
        let Some(&h_bi) = bb_idx.get(&lp.header) else {
            continue;
        };
        let body_bis: Vec<usize> = lp
            .body
            .iter()
            .filter_map(|id| bb_idx.get(id).copied())
            .collect();
        if body_bis.iter().any(|bi| claimed_bbs.contains(bi)) {
            continue;
        }
        let preds_outside: Vec<usize> = cfg
            .preds(lp.header)
            .iter()
            .filter_map(|p| bb_idx.get(p).copied())
            .filter(|&pi| !lp.body.contains(&f.blocks[pi].id))
            .collect();
        if preds_outside.len() != 1 {
            continue;
        }
        let pre_bi = preds_outside[0];
        let pre_is_goto = matches!(f.blocks[pre_bi].term, Terminator::Goto(t) if t == lp.header);
        let pre_is_guard = matches!(
            f.blocks[pre_bi].term,
            Terminator::Branch {
                then_bb,
                else_bb,
                ..
            } if (then_bb == lp.header) ^ (else_bb == lp.header)
        );
        if !pre_is_goto && !pre_is_guard {
            continue;
        }
        if plan.preheader_loads.contains_key(&pre_bi) {
            continue;
        }

        let mut cross_busy = live_in[h_bi];
        // #539: `preheader_loads` runs before `pre_bi`'s terminator / Phi edge copies, so never
        // clobber any register read by a header Phi on the `(pre_bi -> h_bi)` entry edge.
        if let Some(&pe) = phi_edge_uses.get(&(pre_bi, h_bi)) {
            cross_busy |= pe;
        }
        if pre_is_guard {
            // Guard block falls through/branches to an exit path too; never clobber any register
            // live on the guard's terminator or the non-loop exit edge.
            cross_busy |= live_out[pre_bi] | bb_def[pre_bi] | bb_use[pre_bi] | bb_intra[pre_bi];
        }
        let mut intra_mask = 0u16;
        for &bi in &body_bis {
            cross_busy |= live_out[bi] | bb_def[bi] | bb_use[bi] | phi_defs[bi];
            intra_mask |= bb_intra[bi];
        }
        let busy_mask = cross_busy | intra_mask;
        let free_in_loop: Vec<u8> = avail_pool
            .iter()
            .copied()
            .filter(|&r| (busy_mask & reg_bit(r)) == 0)
            .collect();
        // #501: registers the loop's intra-block temps could give up without new spills.
        let stealable: Vec<u8> = avail_pool
            .iter()
            .rev()
            .copied()
            .filter(|&r| (cross_busy & reg_bit(r)) == 0 && (intra_mask & reg_bit(r)) != 0)
            .collect();
        if free_in_loop.is_empty() && stealable.is_empty() {
            continue;
        }

        let mut written_in_loop: HashSet<SlotId> = HashSet::new();
        for &bi in &body_bis {
            for inst in &f.blocks[bi].insts {
                if let IrInst::StoreLocal { slot, .. } = inst {
                    written_in_loop.insert(*slot);
                }
            }
        }

        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        enum Cand {
            Slot(SlotId, u16, bool),
            Val(ValueId, u16, bool),
            Const(u32),
        }
        let mut uses: HashMap<Cand, usize> = HashMap::new();
        let mut signed_zero_uses = 0usize;
        // Count downstream IR uses per SSA value inside the loop so a GVN-deduplicated
        // `LoadLocal(m)` used 8 times inside the loop ranks above a 1-use load (#537).
        let mut loop_val_uses: HashMap<ValueId, usize> = HashMap::new();
        for &bi in &body_bis {
            for inst in &f.blocks[bi].insts {
                inst.for_each_use(|v| *loop_val_uses.entry(v).or_default() += 1);
            }
            if let Terminator::Branch { cond: v, .. } | Terminator::Return(Some(v)) =
                f.blocks[bi].term
            {
                *loop_val_uses.entry(v).or_default() += 1;
            }
        }
        for &bi in &body_bis {
            for inst in &f.blocks[bi].insts {
                if let IrInst::LoadLocal { dst, slot, ty } = inst
                    && !cur_slot_regs.contains_key(slot)
                    && !escaped_slots.contains(slot)
                    && !written_in_loop.contains(slot)
                    && let sz = type_size(program, ty)
                    && matches!(sz, 1 | 2 | 4)
                {
                    let signed = match ty {
                        IrType::Int(it) => it.is_signed(),
                        IrType::Fixed { base, .. } => base.is_signed(),
                        _ => false,
                    };
                    let weight = loop_val_uses.get(dst).copied().unwrap_or(1).max(1);
                    *uses.entry(Cand::Slot(*slot, sz, signed)).or_default() += weight;
                }
                if let IrInst::BinOp {
                    op: IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge,
                    ty,
                    lhs,
                    rhs,
                    ..
                } = inst
                    && matches!(ty, IrType::Int(it) if it.is_signed())
                    && type_size(program, ty) == 4
                    && (cur_consts.get(lhs) == Some(&(0, 4))
                        || cur_consts.get(rhs) == Some(&(0, 4)))
                {
                    signed_zero_uses += 1;
                }
                inst.for_each_use(|v| {
                    // #500: wide 32-bit constants need a multi-word immediate load at each use.
                    if !cur_val_regs.contains_key(&v)
                        && let Some(&(c, 4)) = cur_consts.get(&v)
                        && (c as u32) > 31
                    {
                        *uses.entry(Cand::Const(c as u32)).or_default() += 1;
                    }
                    if !cur_val_regs.contains_key(&v)
                        && !cur_consts.contains_key(&v)
                        && let Some(&def_bi) = val_def_bb.get(&v)
                        && !body_bis.contains(&def_bi)
                        && let sz = val_sizes.get(&v).copied().unwrap_or(4)
                        && sz == 4
                    {
                        *uses.entry(Cand::Val(v, sz, false)).or_default() += 1;
                    }
                });
            }
        }
        if signed_zero_uses >= 2 {
            uses.insert(Cand::Const(0), signed_zero_uses);
        }

        let mut cands: Vec<(usize, Cand)> = uses
            .into_iter()
            .filter(|&(c, cnt)| match c {
                Cand::Slot(_, _, _) | Cand::Val(_, _, _) => cnt >= 1,
                Cand::Const(0) => cnt >= 2,
                Cand::Const(_) => cnt >= 1,
            })
            .map(|(c, cnt)| (cnt, c))
            .collect();
        if cands.is_empty() {
            continue;
        }
        cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        // #501 / #537: Assign free registers first, then greedily steal intra-BB registers for
        // remaining invariants one candidate at a time whenever re-running `alloc_bb` with the
        // hoisted invariant in `trial_slot_regs`/`trial_val_regs` introduces zero new spills.
        let mut chosen: Vec<(Cand, u8)> = Vec::new();
        let mut claimed_slots: HashSet<SlotId> = HashSet::new();
        let mut excl = cross_busy;
        let mut trial_slot_regs = cur_slot_regs.clone();
        let mut trial_val_regs = cur_val_regs.clone();
        let mut free_iter = free_in_loop.iter().copied();
        let mut steal_idx = 0usize;

        for (_, cand) in cands {
            if let Cand::Slot(slot, _, _) = cand
                && claimed_slots.contains(&slot)
            {
                continue;
            }
            if let Some(reg) = free_iter.next() {
                excl |= reg_bit(reg);
                match cand {
                    Cand::Slot(slot, _, _) => {
                        claimed_slots.insert(slot);
                        trial_slot_regs.insert(slot, reg);
                    }
                    Cand::Val(vid, _, _) => {
                        trial_val_regs.insert(vid, reg);
                    }
                    Cand::Const(c) => {
                        for (&vid, &(cv, sz)) in cur_consts {
                            if sz == 4 && cv as u32 == c && !trial_val_regs.contains_key(&vid) {
                                trial_val_regs.insert(vid, reg);
                            }
                        }
                    }
                }
                chosen.push((cand, reg));
                continue;
            }
            if steal_idx >= stealable.len() {
                break;
            }
            let reg = stealable[steal_idx];
            let next_excl = excl | reg_bit(reg);
            let mut next_slot_regs = trial_slot_regs.clone();
            let mut next_val_regs = trial_val_regs.clone();
            match cand {
                Cand::Slot(slot, _, _) => {
                    next_slot_regs.insert(slot, reg);
                }
                Cand::Val(vid, _, _) => {
                    next_val_regs.insert(vid, reg);
                }
                Cand::Const(c) => {
                    for (&vid, &(cv, sz)) in cur_consts {
                        if sz == 4 && cv as u32 == c && !next_val_regs.contains_key(&vid) {
                            next_val_regs.insert(vid, reg);
                        }
                    }
                }
            }
            let mut new_maps = Vec::with_capacity(body_bis.len());
            let fits = body_bis.iter().all(|&bi| {
                let pool: Vec<u8> = intra.per_bb_free[bi]
                    .iter()
                    .copied()
                    .filter(|&r| (next_excl & reg_bit(r)) == 0)
                    .collect();
                let holes: Vec<u8> = intra.per_bb_hole_pool[bi]
                    .iter()
                    .copied()
                    .filter(|&r| (next_excl & reg_bit(r)) == 0)
                    .collect();
                let (m, _) = alloc_bb(
                    program,
                    &f.blocks[bi],
                    val_sizes,
                    &pool,
                    &holes,
                    intra.live_out_cross[bi],
                    &next_slot_regs,
                    &next_val_regs,
                    cur_consts,
                    &intra.cross_block_vals,
                    &intra.r14_info,
                );
                let ok = m.len() >= per_bb_intra_regs[bi].len();
                new_maps.push((bi, m));
                ok
            });
            if fits {
                for (bi, m) in new_maps {
                    per_bb_intra_regs[bi] = m;
                }
                excl = next_excl;
                trial_slot_regs = next_slot_regs;
                trial_val_regs = next_val_regs;
                if let Cand::Slot(slot, _, _) = cand {
                    claimed_slots.insert(slot);
                }
                chosen.push((cand, reg));
                steal_idx += 1;
            }
        }
        if chosen.is_empty() {
            continue;
        }

        let mut preloads = Vec::new();
        let mut slot_ov = HashMap::new();
        let mut val_ov = HashMap::new();
        for (cand, reg) in chosen {
            match cand {
                Cand::Slot(slot, sz, signed) => {
                    slot_ov.insert(slot, reg);
                    preloads.push((reg, LoopPreloadSrc::Slot(slot, sz, signed)));
                }
                Cand::Val(vid, sz, signed) => {
                    val_ov.insert(vid, reg);
                    preloads.push((reg, LoopPreloadSrc::Val(vid, sz, signed)));
                }
                Cand::Const(c) => {
                    for (&vid, &(cv, sz)) in cur_consts {
                        if sz == 4 && cv as u32 == c && !cur_val_regs.contains_key(&vid) {
                            val_ov.insert(vid, reg);
                        }
                    }
                    preloads.push((reg, LoopPreloadSrc::Const(c)));
                }
            }
            plan.max_reg = plan.max_reg.max(reg);
        }
        if !preloads.is_empty() {
            plan.preheader_loads.insert(pre_bi, preloads);
            for &bi in &body_bis {
                claimed_bbs.insert(bi);
                if !slot_ov.is_empty() {
                    plan.bb_slot_overrides.insert(bi, slot_ov.clone());
                }
                if !val_ov.is_empty() {
                    plan.bb_val_overrides.insert(bi, val_ov.clone());
                }
            }
        }
    }

    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    use aun_ir::{ArithMode, IntType, LocalSlot};

    #[test]
    fn issue539_hoist_per_loop_spills_preserves_goto_preheader_phi_edge_reg() {
        let u32t = IrType::Int(IntType::U32);
        // `bb0` (Goto preheader) defines `v0` in `r5` (ONLY used as incoming Phi value on
        // edge `bb0 -> bb1`) and `v1` (spilled loop-invariant used in `bb1`).
        // `bb1` has Phi `v2` in `r4`; `r5` is NOT in `live_in[bb1]` or `body`, so
        // `hoist_per_loop_spills` MUST NOT overwrite `r5` in `preheader_loads[bb0]`!
        let f = IrFunction {
            id: 0,
            name: "f".into(),
            is_pub: true,
            inline_hint: Default::default(),
            is_hot: true,
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![LocalSlot {
                id: 0,
                name: "inv".into(),
                ty: u32t.clone(),
                mutable: false,
            }],
            ret_ty: u32t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: u32t.clone(),
                            val: 99,
                        },
                        IrInst::ConstInt {
                            dst: 5,
                            ty: u32t.clone(),
                            val: 32,
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::Phi {
                            dst: 2,
                            ty: u32t.clone(),
                            incoming: vec![(0, 0), (1, 3)],
                        },
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 0,
                            ty: u32t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 3,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 2,
                            rhs: 1,
                            site_id: 0,
                        },
                        IrInst::BinOp {
                            dst: 4,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: u32t,
                            lhs: 3,
                            rhs: 5,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 4,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Return(Some(3)),
                },
            ],
            next_val: 6,
        };
        let prog = IrProgram {
            functions: vec![f.clone()],
            ..Default::default()
        };
        let val_sizes = HashMap::from([(0, 4), (1, 4), (2, 4), (3, 4), (4, 1), (5, 4)]);
        let cur_consts = HashMap::from([(5, (32u64, 4u16))]);
        let cur_slot_regs = HashMap::new();
        // `v0` (Phi entry incoming on `bb0 -> bb1`) lives in `r5`; `v2` & `v3` live in `r4`.
        let cur_val_regs = HashMap::from([(0, 5u8), (2, 4u8), (3, 4u8)]);
        let mut per_bb_intra = vec![HashMap::new(); 3];
        let intra = IntraRealloc {
            per_bb_free: vec![vec![5]; 3],
            per_bb_hole_pool: vec![vec![]; 3],
            live_out_cross: vec![1 << 5, 1 << 4, 0],
            cross_block_vals: HashSet::from([0, 2, 3]),
            r14_info: R14LayoutInfo::empty(),
        };
        // Only `r5` is in `avail_pool` besides `r4`; `r5` is read by `bb0 -> bb1` Phi copy!
        let plan = hoist_per_loop_spills(
            &prog,
            &f,
            &val_sizes,
            &[4, 5],
            &mut per_bb_intra,
            &intra,
            &cur_consts,
            &cur_slot_regs,
            &cur_val_regs,
        );
        let pre_regs: Vec<u8> = plan
            .preheader_loads
            .get(&0)
            .map(|v| v.iter().map(|&(r, _)| r).collect())
            .unwrap_or_default();
        assert!(
            !pre_regs.contains(&5),
            "#539: must not hoist into r5 which is live on Goto preheader Phi edge: {pre_regs:?}"
        );
    }
}
