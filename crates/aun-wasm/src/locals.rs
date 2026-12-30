//! Per-function WebAssembly local allocation, constant/address inlining, bool tracking,
//! and block-local slot coloring (#381, #383, #384).

use crate::codegen::StateModel;
use crate::layout::{GlobalLoc, LayoutWasm, is_scalar_i32_ty, type_size};
use crate::wasm_enc::ValType;
use aun_ir::codegen_util::{ValExt, is_signed_ty};
use aun_ir::{
    BlockId, IrBinOp, IrFunction, IrInst, IrProgram, IrType, IrUnOp, SlotId, Terminator, ValueId,
};
use std::collections::{HashMap, HashSet};

/// Base root for a deferred constant-offset address (`root + offset`) folded into Wasm `memarg.offset` (#964).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AddrRoot {
    /// Dynamic SSA pointer value.
    Val(ValueId),
    /// Function `ctx` parameter (`StateModel::Context`).
    Ctx,
}

/// Per-function local allocation table and value metadata.
pub(crate) struct FnLocals {
    pub(crate) ctx_local: Option<u32>,
    pub(crate) sret_local: Option<u32>,
    /// Param `LocalSlot` -> Wasm param local index (or `(ptr, len)` for slices).
    pub(crate) param_locals: HashMap<SlotId, (u32, Option<u32>)>,
    /// Non-escaped scalar `LocalSlot` -> Wasm `i32` local index.
    pub(crate) slot_local: HashMap<SlotId, u32>,
    /// Known upper-bit extension state of scalar `LocalSlot`s in `slot_local` (#964).
    pub(crate) slot_ext: HashMap<SlotId, ValExt>,
    /// Non-escaping read-only slice parameter `SlotId` -> Wasm param local pair `(ptr, len)` (#964).
    pub(crate) slice_slot_locals: HashMap<SlotId, (u32, u32)>,
    /// Non-escaping slice `ValueId` -> Wasm local pair `(ptr, len)` (#964).
    pub(crate) slice_val_locals: HashMap<ValueId, (u32, u32)>,
    /// `SlicePtr` / `SliceLen` outputs aliased directly to an immutable slice param local (#964).
    pub(crate) elided_slice_extracts: HashSet<ValueId>,
    /// Scalar `ValueId` -> Wasm `i32` local index (colored across non-overlapping block-local defs).
    pub(crate) val_local: HashMap<ValueId, u32>,
    /// Known upper-bit extension state of scalar SSA `ValueId`s in `val_local` (#964).
    pub(crate) val_ext: HashMap<ValueId, ValExt>,
    /// Compile-time `ConstInt`/`ConstBool` values inlined directly at use sites (#381).
    pub(crate) fn_consts: HashMap<ValueId, (u64, u16)>,
    /// Compile-time linear-memory addresses (`AddrGlobal` / `AddrLocal` / `FieldAddr` chains in non-relocatable mode, #384).
    pub(crate) const_addrs: HashMap<ValueId, u32>,
    /// Deferred `(root, byte_offset)` expressions folded into `load`/`store` `offset=N` (#964).
    pub(crate) addr_offsets: HashMap<ValueId, (AddrRoot, u32)>,
    /// `FieldAddr`/`AddrGlobal`/`AddrLocal` definitions completely elided into `addr_offsets` (#964).
    pub(crate) elided_addrs: HashSet<ValueId>,
    /// `IndexAddr` definitions whose constant base offset was stripped into `addr_offsets[dst]` (#964).
    /// Maps `dst -> Option<AddrRoot>` (`None` when the base was a constant address folded into `offset`).
    pub(crate) stripped_index_addrs: HashMap<ValueId, Option<AddrRoot>>,
    /// Total use count of each SSA value across the function.
    pub(crate) total_uses: HashMap<ValueId, usize>,
    /// Block-local single-use SSA values eligible for zero-instruction stack forwarding (#381).
    pub(crate) single_use_vals: HashSet<ValueId>,
    /// Basic-block dispatch variable `$bb` (for `br_table` lowering).
    pub(crate) bb_local: u32,
    /// Scratch `i32` locals (`tmp0`, `tmp1`, `tmp2`, `tmp3`) for memcopy/div/phi.
    pub(crate) tmp0: u32,
    pub(crate) tmp1: u32,
    pub(crate) tmp2: u32,
    pub(crate) tmp3: u32,
    /// Scratch `i64` local for fixed-point multiply/divide.
    pub(crate) tmp64: u32,
    /// Scratch `v128` locals for `wasm32(simd128)` memory ops and vectorized loops (#400, #419, #421).
    pub(crate) tmp_v128: Option<u32>,
    pub(crate) tmp_v128_b: Option<u32>,
    /// Start index and count of extra `v128` pool locals for loop-invariant splat LICM & load CSE (#421).
    pub(crate) tmp_v128_pool_start: Option<u32>,
    pub(crate) tmp_v128_pool_len: u32,
    /// Extra locals declared after parameters: `(count, ValType)`.
    pub(crate) extra_locals: Vec<(u32, ValType)>,
}

/// Returns `true` if every use of `v` in `f` is a slice-pair consumer (`SlicePtr`, `SliceLen`,
/// or a slice argument to a call).
fn all_uses_are_slice_consumers(program: &IrProgram, f: &IrFunction, v: ValueId) -> bool {
    for bb in &f.blocks {
        for inst in &bb.insts {
            let mut used = false;
            inst.for_each_use(|u| {
                if u == v {
                    used = true;
                }
            });
            if !used {
                continue;
            }
            let ok = match inst {
                IrInst::SlicePtr { slice, .. } | IrInst::SliceLen { slice, .. } => *slice == v,
                IrInst::Call { func, args, .. } => {
                    let callee = &program.functions[*func as usize];
                    args.iter().enumerate().all(|(i, &a)| {
                        a != v || matches!(callee.locals[i].ty, IrType::Slice { .. })
                    })
                }
                IrInst::ExternCall {
                    extern_fn, args, ..
                } => {
                    let ef = &program.externs[*extern_fn as usize];
                    args.iter()
                        .enumerate()
                        .all(|(i, &a)| a != v || matches!(ef.params[i].1, IrType::Slice { .. }))
                }
                IrInst::CallIndirect { addr, args, .. } => {
                    *addr != v
                        && args
                            .iter()
                            .all(|(a, pty)| *a != v || matches!(pty, IrType::Slice { .. }))
                }
                IrInst::StateDispatch {
                    machine_id,
                    machine_addr,
                    method,
                    args,
                    ..
                } => {
                    if *machine_addr == v {
                        false
                    } else {
                        let mdef = &program.machines[*machine_id as usize];
                        mdef.states.iter().all(|st| {
                            let Some(&cfid) = st.methods.get(method) else {
                                return true;
                            };
                            let callee = &program.functions[cfid as usize];
                            args.iter().enumerate().all(|(i, &a)| {
                                a != v || matches!(callee.locals[i + 1].ty, IrType::Slice { .. })
                            })
                        })
                    }
                }
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        if let Terminator::Return(Some(u)) | Terminator::Branch { cond: u, .. } = bb.term
            && u == v
        {
            return false;
        }
    }
    true
}

/// Computes the set of pointer `ValueId`s whose every transitive consumer is a scalar
/// `LoadPtr`/`StorePtr` (or a `FieldAddr`/`IndexAddr` base feeding only such consumers) (#964).
fn compute_offset_only_vals(
    program: &IrProgram,
    f: &IrFunction,
    const_addrs: &HashMap<ValueId, u32>,
) -> HashSet<ValueId> {
    let mut def_inst: HashMap<ValueId, &IrInst> = HashMap::new();
    let mut candidates: HashSet<ValueId> = HashSet::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                def_inst.insert(d, inst);
            }
            match inst {
                IrInst::FieldAddr { dst, .. }
                | IrInst::IndexAddr { dst, .. }
                | IrInst::AddrGlobal { dst, .. }
                | IrInst::AddrLocal { dst, .. } => {
                    if !const_addrs.contains_key(dst) {
                        candidates.insert(*dst);
                    }
                }
                _ => {}
            }
        }
    }
    if candidates.is_empty() {
        return candidates;
    }
    let mut ok = candidates;
    loop {
        let mut removed = Vec::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                inst.for_each_use(|v| {
                    if !ok.contains(&v) {
                        return;
                    }
                    let use_ok = match inst {
                        IrInst::LoadPtr { addr, ty, .. } => {
                            *addr == v && is_scalar_i32_ty(program, ty)
                        }
                        IrInst::StorePtr { addr, val, ty, .. } => {
                            *addr == v && *val != v && is_scalar_i32_ty(program, ty)
                        }
                        IrInst::FieldAddr { dst, base, .. } => {
                            *base == v && (const_addrs.contains_key(dst) || ok.contains(dst))
                        }
                        IrInst::IndexAddr {
                            dst, base, index, ..
                        } => *base == v && *index != v && ok.contains(dst),
                        _ => false,
                    };
                    if !use_ok {
                        removed.push(v);
                    }
                });
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && ok.contains(&v)
            {
                removed.push(v);
            }
        }
        if removed.is_empty() {
            break;
        }
        for v in removed {
            ok.remove(&v);
        }
    }
    ok
}

impl FnLocals {
    pub(crate) fn build(
        program: &IrProgram,
        layout: &LayoutWasm,
        state_model: StateModel,
        relocatable: bool,
        externally_callable: bool,
        f: &IrFunction,
    ) -> Self {
        let mut next_idx = 0u32;
        let ctx_local = if state_model == StateModel::Context {
            let i = next_idx;
            next_idx += 1;
            Some(i)
        } else {
            None
        };
        let ret_sz = type_size(program, &f.ret_ty);
        let sret_local = if ret_sz > 4 {
            let i = next_idx;
            next_idx += 1;
            Some(i)
        } else {
            None
        };
        let mut param_locals = HashMap::new();
        let mut slot_local = HashMap::new();
        let escaped = &layout.fn_escaped_locals[&f.id];

        for i in 0..f.param_count {
            let loc = &f.locals[i];
            if matches!(loc.ty, IrType::Slice { .. }) {
                let p = next_idx;
                let l = next_idx + 1;
                next_idx += 2;
                param_locals.insert(loc.id, (p, Some(l)));
            } else {
                let p = next_idx;
                next_idx += 1;
                param_locals.insert(loc.id, (p, None));
                if !escaped.contains(&loc.id) && is_scalar_i32_ty(program, &loc.ty) {
                    slot_local.insert(loc.id, p);
                }
            }
        }

        let extra_start = next_idx;
        for loc in f.locals.iter().skip(f.param_count) {
            if !escaped.contains(&loc.id) && is_scalar_i32_ty(program, &loc.ty) {
                slot_local.insert(loc.id, next_idx);
                next_idx += 1;
            }
        }

        // Determine non-escaping slice parameter slots and slice values that can stay in Wasm locals (#964).
        let mut addr_taken_slots: HashSet<SlotId> = HashSet::new();
        let mut written_slots: HashSet<SlotId> = HashSet::new();
        let mut slot_store_mismatch: HashSet<SlotId> = HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrLocal { slot, .. } => {
                        addr_taken_slots.insert(*slot);
                    }
                    IrInst::StoreLocal { slot, ty, .. } => {
                        written_slots.insert(*slot);
                        if let Some(loc) = f.locals.get(*slot as usize) {
                            let s_sz = type_size(program, &loc.ty);
                            let s_sgn = is_signed_ty(&loc.ty);
                            if type_size(program, ty) != s_sz || is_signed_ty(ty) != s_sgn {
                                slot_store_mismatch.insert(*slot);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Compute `slot_ext` for non-escaped scalar locals (#964).
        let mut slot_ext: HashMap<SlotId, ValExt> = HashMap::new();
        for &slot in slot_local.keys() {
            if slot_store_mismatch.contains(&slot) {
                continue;
            }
            let is_param = (slot as usize) < f.param_count;
            if is_param && externally_callable {
                continue;
            }
            let loc = &f.locals[slot as usize];
            let sz = type_size(program, &loc.ty);
            slot_ext.insert(slot, ValExt::from_load(sz, is_signed_ty(&loc.ty)));
        }

        let mut slice_slot_locals: HashMap<SlotId, (u32, u32)> = HashMap::new();
        let mut slice_val_locals: HashMap<ValueId, (u32, u32)> = HashMap::new();
        for i in 0..f.param_count {
            let loc = &f.locals[i];
            if !matches!(loc.ty, IrType::Slice { .. })
                || addr_taken_slots.contains(&loc.id)
                || written_slots.contains(&loc.id)
            {
                continue;
            }
            let Some(&(p_ptr, Some(p_len))) = param_locals.get(&loc.id) else {
                continue;
            };
            let mut loads = Vec::new();
            let mut all_ok = true;
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let IrInst::LoadLocal { dst, slot, .. } = inst
                        && *slot == loc.id
                    {
                        if all_uses_are_slice_consumers(program, f, *dst) {
                            loads.push(*dst);
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                }
                if !all_ok {
                    break;
                }
            }
            if all_ok {
                slice_slot_locals.insert(loc.id, (p_ptr, p_len));
                for d in loads {
                    slice_val_locals.insert(d, (p_ptr, p_len));
                }
            }
        }

        // Also keep non-escaping `MakeSlice` values in a Wasm local pair `(ptr, len)` (#964).
        let mut immutable_slice_vals: HashSet<ValueId> = slice_val_locals.keys().copied().collect();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::MakeSlice { dst, .. } = inst
                    && all_uses_are_slice_consumers(program, f, *dst)
                {
                    let p_l = next_idx;
                    let len_l = next_idx + 1;
                    next_idx += 2;
                    slice_val_locals.insert(*dst, (p_l, len_l));
                }
            }
        }

        // Alias `SlicePtr`/`SliceLen` of immutable slice param values directly to their Wasm param local.
        let mut elided_slice_extracts: HashSet<ValueId> = HashSet::new();
        let mut aliased_val_local: HashMap<ValueId, u32> = HashMap::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::SlicePtr { dst, slice, .. } if immutable_slice_vals.contains(slice) => {
                        elided_slice_extracts.insert(*dst);
                        aliased_val_local.insert(*dst, slice_val_locals[slice].0);
                    }
                    IrInst::SliceLen { dst, slice, .. } if immutable_slice_vals.contains(slice) => {
                        elided_slice_extracts.insert(*dst);
                        aliased_val_local.insert(*dst, slice_val_locals[slice].1);
                    }
                    _ => {}
                }
            }
        }
        let _ = &mut immutable_slice_vals;

        // Collect defining blocks, Phi membership, constant addresses, and value extensions.
        let mut def_bb: HashMap<ValueId, BlockId> = HashMap::new();
        let mut cross_block_vals: HashSet<ValueId> = HashSet::new();
        let mut phi_vals: HashSet<ValueId> = HashSet::new();
        let mut val_ext: HashMap<ValueId, ValExt> = HashMap::new();
        let mut const_addrs: HashMap<ValueId, u32> = HashMap::new();

        for bb in &f.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    def_bb.insert(d, bb.id);
                }
                match inst {
                    IrInst::Phi {
                        dst, ty, incoming, ..
                    } => {
                        phi_vals.insert(*dst);
                        cross_block_vals.insert(*dst);
                        for &(_, v) in incoming {
                            phi_vals.insert(v);
                            cross_block_vals.insert(v);
                        }
                        if is_scalar_i32_ty(program, ty) {
                            let sz = type_size(program, ty);
                            val_ext.insert(*dst, ValExt::from_load(sz, is_signed_ty(ty)));
                        }
                    }
                    IrInst::ConstBool { dst, .. }
                    | IrInst::QueueIsEmpty { dst, .. }
                    | IrInst::QueuePush { dst, .. }
                    | IrInst::QueuePop { dst, .. }
                    | IrInst::QueueLen { dst, .. }
                    | IrInst::PoolAlloc { dst, .. }
                    | IrInst::PortBitIn { dst, .. }
                    | IrInst::BitCount { dst, .. } => {
                        val_ext.insert(*dst, ValExt::ZeroExt8);
                    }
                    IrInst::LoadLocal { dst, ty, .. } | IrInst::LoadPtr { dst, ty, .. } => {
                        if is_scalar_i32_ty(program, ty) {
                            let sz = type_size(program, ty);
                            val_ext.insert(*dst, ValExt::from_load(sz, is_signed_ty(ty)));
                        }
                    }
                    IrInst::FixedInt { dst, base, .. } => {
                        val_ext.insert(*dst, ValExt::from_load(base.byte_size(), base.is_signed()));
                    }
                    IrInst::Cast { dst, to_ty, .. } => {
                        if matches!(to_ty, IrType::Bool) {
                            val_ext.insert(*dst, ValExt::ZeroExt8);
                        } else if is_scalar_i32_ty(program, to_ty) {
                            let sz = type_size(program, to_ty);
                            val_ext.insert(*dst, ValExt::from_load(sz, is_signed_ty(to_ty)));
                        }
                    }
                    IrInst::UnOp { dst, op, ty, .. } => {
                        if *op == IrUnOp::Not && matches!(ty, IrType::Bool) {
                            val_ext.insert(*dst, ValExt::ZeroExt8);
                        } else if is_scalar_i32_ty(program, ty) {
                            let sz = type_size(program, ty);
                            val_ext.insert(*dst, ValExt::from_load(sz, is_signed_ty(ty)));
                        }
                    }
                    IrInst::BinOp { dst, op, ty, .. } => match op {
                        IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge => {
                            val_ext.insert(*dst, ValExt::ZeroExt8);
                        }
                        _ if is_scalar_i32_ty(program, ty) => {
                            let sz = type_size(program, ty);
                            val_ext.insert(*dst, ValExt::from_load(sz, is_signed_ty(ty)));
                        }
                        _ => {}
                    },
                    IrInst::Select { dst, ty, .. } => {
                        if is_scalar_i32_ty(program, ty) {
                            let sz = type_size(program, ty);
                            val_ext.insert(*dst, ValExt::from_load(sz, is_signed_ty(ty)));
                        }
                    }
                    IrInst::Call {
                        dst: Some(dst),
                        func: cfid,
                        ..
                    } => {
                        let rty = &program.functions[*cfid as usize].ret_ty;
                        if is_scalar_i32_ty(program, rty) {
                            let sz = type_size(program, rty);
                            val_ext.insert(*dst, ValExt::from_load(sz, is_signed_ty(rty)));
                        }
                    }
                    IrInst::AddrLocal { dst, slot } => {
                        val_ext.insert(*dst, ValExt::Full);
                        if !relocatable && state_model == StateModel::StaticBss {
                            let off = layout.slot_offs[f.id as usize][*slot as usize];
                            const_addrs.insert(*dst, layout.ram_base + off);
                        }
                    }
                    IrInst::AddrGlobal { dst, global } => {
                        val_ext.insert(*dst, ValExt::Full);
                        if !relocatable {
                            match layout.global_locs[&(*global as usize)] {
                                GlobalLoc::RoData(addr) => {
                                    const_addrs.insert(*dst, addr);
                                }
                                GlobalLoc::Ram(off) if state_model == StateModel::StaticBss => {
                                    const_addrs.insert(*dst, layout.ram_base + off);
                                }
                                GlobalLoc::Fixed(addr) => {
                                    const_addrs.insert(*dst, addr);
                                }
                                _ => {}
                            }
                        }
                    }
                    IrInst::AddrFn { dst, .. }
                    | IrInst::FieldAddr { dst, .. }
                    | IrInst::IndexAddr { dst, .. }
                    | IrInst::SlicePtr { dst, .. }
                    | IrInst::SliceLen { dst, .. }
                    | IrInst::PoolElemAddr { dst, .. } => {
                        val_ext.insert(*dst, ValExt::Full);
                    }
                    _ => {}
                }
            }
        }
        // Propagate constant addresses through `FieldAddr` chains (fixpoint across blocks).
        loop {
            let before = const_addrs.len();
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } = inst
                        && !const_addrs.contains_key(dst)
                        && let Some(&base_addr) = const_addrs.get(base)
                        && let Some(sum) = base_addr.checked_add(u32::from(*byte_offset))
                    {
                        const_addrs.insert(*dst, sum);
                    }
                }
            }
            if const_addrs.len() == before {
                break;
            }
        }

        // Fold constant struct/array/context offsets into Wasm `load`/`store` `memarg.offset` (#964).
        let offset_only = compute_offset_only_vals(program, f, &const_addrs);
        let mut addr_offsets: HashMap<ValueId, (AddrRoot, u32)> = HashMap::new();
        let mut elided_addrs: HashSet<ValueId> = HashSet::new();
        let mut stripped_index_addrs: HashMap<ValueId, Option<AddrRoot>> = HashMap::new();
        if !offset_only.is_empty() {
            // Seed Context-mode RAM `AddrGlobal` / `AddrLocal` in `offset_only`.
            if state_model == StateModel::Context {
                for bb in &f.blocks {
                    for inst in &bb.insts {
                        match inst {
                            IrInst::AddrGlobal { dst, global } if offset_only.contains(dst) => {
                                if let GlobalLoc::Ram(off) = layout.global_locs[&(*global as usize)]
                                {
                                    addr_offsets.insert(*dst, (AddrRoot::Ctx, off));
                                    elided_addrs.insert(*dst);
                                }
                            }
                            IrInst::AddrLocal { dst, slot } if offset_only.contains(dst) => {
                                let off = layout.slot_offs[f.id as usize][*slot as usize];
                                addr_offsets.insert(*dst, (AddrRoot::Ctx, off));
                                elided_addrs.insert(*dst);
                            }
                            _ => {}
                        }
                    }
                }
            }
            // Propagate through `FieldAddr` and `IndexAddr` chains until fixpoint.
            loop {
                let before = addr_offsets.len();
                for bb in &f.blocks {
                    for inst in &bb.insts {
                        match inst {
                            IrInst::FieldAddr {
                                dst,
                                base,
                                byte_offset,
                            } if offset_only.contains(dst) && !addr_offsets.contains_key(dst) => {
                                let (root, base_off) = addr_offsets
                                    .get(base)
                                    .copied()
                                    .unwrap_or((AddrRoot::Val(*base), 0));
                                if let Some(total) = base_off.checked_add(u32::from(*byte_offset)) {
                                    addr_offsets.insert(*dst, (root, total));
                                    elided_addrs.insert(*dst);
                                }
                            }
                            IrInst::IndexAddr { dst, base, .. }
                                if offset_only.contains(dst) && !addr_offsets.contains_key(dst) =>
                            {
                                if let Some(&base_addr) = const_addrs.get(base) {
                                    stripped_index_addrs.insert(*dst, None);
                                    addr_offsets.insert(*dst, (AddrRoot::Val(*dst), base_addr));
                                } else if let Some(&(root, off)) = addr_offsets.get(base) {
                                    stripped_index_addrs.insert(*dst, Some(root));
                                    addr_offsets.insert(*dst, (AddrRoot::Val(*dst), off));
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if addr_offsets.len() == before {
                    break;
                }
            }
        }

        // Count total uses and identify cross-block SSA values, resolving elided `addr_offsets`
        // to their underlying `AddrRoot::Val` so liveness & coloring keep roots alive.
        let mut total_uses: HashMap<ValueId, usize> = HashMap::new();
        let resolve_addr_use = |v: ValueId| -> Option<ValueId> {
            if elided_addrs.contains(&v) {
                match addr_offsets.get(&v).copied() {
                    Some((AddrRoot::Val(root), _)) => Some(root),
                    Some((AddrRoot::Ctx, _)) => None,
                    None => Some(v),
                }
            } else {
                Some(v)
            }
        };
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst()
                    && (elided_addrs.contains(&d)
                        || elided_slice_extracts.contains(&d)
                        || const_addrs.contains_key(&d))
                {
                    continue;
                }
                if let IrInst::LoadLocal { dst, .. } = inst
                    && slice_val_locals.contains_key(dst)
                {
                    continue;
                }
                // A dispatch reads its operands once for the tag and once per candidate state.
                let reads = if matches!(inst, IrInst::StateDispatch { .. }) {
                    2
                } else {
                    1
                };
                inst.for_each_use(|v| {
                    if let Some(rv) = resolve_addr_use(v) {
                        *total_uses.entry(rv).or_default() += reads;
                        if def_bb.get(&rv).copied() != Some(bb.id) {
                            cross_block_vals.insert(rv);
                        }
                    }
                });
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && let Some(rv) = resolve_addr_use(v)
            {
                *total_uses.entry(rv).or_default() += 1;
                if def_bb.get(&rv).copied() != Some(bb.id) {
                    cross_block_vals.insert(rv);
                }
            }
        }

        let fn_consts = aun_ir::regalloc::collect_fn_consts(program, f, 4, &HashSet::new());
        let mem_vals = &layout.fn_mem_vals[&f.id];

        let mut val_local: HashMap<ValueId, u32> = aliased_val_local;
        let mut single_use_vals: HashSet<ValueId> = HashSet::new();
        let skip_val_alloc = |d: ValueId| -> bool {
            mem_vals.contains(&d)
                || fn_consts.contains_key(&d)
                || const_addrs.contains_key(&d)
                || elided_addrs.contains(&d)
                || elided_slice_extracts.contains(&d)
                || slice_val_locals.contains_key(&d)
        };

        // 1. Cross-block scalar SSA values get dedicated Wasm locals.
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst()
                    && !skip_val_alloc(d)
                    && cross_block_vals.contains(&d)
                    && !val_local.contains_key(&d)
                {
                    val_local.insert(d, next_idx);
                    next_idx += 1;
                }
            }
        }

        // 2. Block-local scalar SSA values share a reusable per-BB pool via linear-scan coloring (#381).
        let mut local_pool: Vec<u32> = Vec::new();
        for bb in &f.blocks {
            // Compute last use instruction index (or `usize::MAX` if used in terminator) for each
            // block-local value in this BB.
            let mut last_use: HashMap<ValueId, usize> = HashMap::new();
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let Some(d) = inst.dst()
                    && (elided_addrs.contains(&d)
                        || elided_slice_extracts.contains(&d)
                        || const_addrs.contains_key(&d))
                {
                    continue;
                }
                inst.for_each_use(|v| {
                    if let Some(rv) = resolve_addr_use(v)
                        && !cross_block_vals.contains(&rv)
                        && def_bb.get(&rv).copied() == Some(bb.id)
                    {
                        last_use.insert(rv, ii);
                    }
                });
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && let Some(rv) = resolve_addr_use(v)
                && !cross_block_vals.contains(&rv)
                && def_bb.get(&rv).copied() == Some(bb.id)
            {
                last_use.insert(rv, usize::MAX);
            }

            let mut free_pool: Vec<u32> = local_pool.clone();
            // Sort descending so `pop()` always picks the lowest local index (< 128 -> 1B LEB128).
            free_pool.sort_unstable_by(|a, b| b.cmp(a));
            let mut active: Vec<(ValueId, u32, usize)> = Vec::new(); // (val, local_idx, last_use_ii)

            for (ii, inst) in bb.insts.iter().enumerate() {
                let mut i = 0;
                while i < active.len() {
                    if active[i].2 < ii {
                        let (_, lidx, _) = active.swap_remove(i);
                        free_pool.push(lidx);
                    } else {
                        i += 1;
                    }
                }
                if let Some(d) = inst.dst()
                    && !skip_val_alloc(d)
                    && !cross_block_vals.contains(&d)
                    && !val_local.contains_key(&d)
                {
                    if total_uses.get(&d).copied().unwrap_or(0) == 1 && !phi_vals.contains(&d) {
                        single_use_vals.insert(d);
                    }
                    let lidx = if let Some(l) = free_pool.pop() {
                        l
                    } else {
                        let l = next_idx;
                        next_idx += 1;
                        local_pool.push(l);
                        l
                    };
                    val_local.insert(d, lidx);
                    let lu = last_use.get(&d).copied().unwrap_or(ii);
                    active.push((d, lidx, lu));
                }
            }
        }

        let bb_local = next_idx;
        let tmp0 = next_idx + 1;
        let tmp1 = next_idx + 2;
        let tmp2 = next_idx + 3;
        let tmp3 = next_idx + 4;
        next_idx += 5;

        let i32_extras = next_idx - extra_start;
        let tmp64 = next_idx;
        let mut extra_locals = Vec::new();
        if i32_extras > 0 {
            extra_locals.push((i32_extras, ValType::I32));
        }
        extra_locals.push((1, ValType::I64));
        let (tmp_v128, tmp_v128_b, tmp_v128_pool_start, tmp_v128_pool_len) =
            if layout.variant == aun_ir::Wasm32Variant::Simd128 {
                let idx = tmp64 + 1;
                const POOL_LEN: u32 = 8;
                extra_locals.push((2 + POOL_LEN, ValType::V128));
                (Some(idx), Some(idx + 1), Some(idx + 2), POOL_LEN)
            } else {
                (None, None, None, 0)
            };

        Self {
            ctx_local,
            sret_local,
            param_locals,
            slot_local,
            slot_ext,
            slice_slot_locals,
            slice_val_locals,
            elided_slice_extracts,
            val_local,
            val_ext,
            fn_consts,
            const_addrs,
            addr_offsets,
            elided_addrs,
            stripped_index_addrs,
            total_uses,
            single_use_vals,
            bb_local,
            tmp0,
            tmp1,
            tmp2,
            tmp3,
            tmp64,
            tmp_v128,
            tmp_v128_b,
            tmp_v128_pool_start,
            tmp_v128_pool_len,
            extra_locals,
        }
    }
}
