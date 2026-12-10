//! Per-function WebAssembly local allocation, constant/address inlining, bool tracking,
//! and block-local slot coloring (#381, #383, #384).

use crate::codegen::StateModel;
use crate::layout::{GlobalLoc, LayoutWasm, is_scalar_i32_ty, type_size};
use crate::wasm_enc::ValType;
use aun_ir::{
    BlockId, IrBinOp, IrFunction, IrInst, IrProgram, IrType, IrUnOp, SlotId, Terminator, ValueId,
};
use std::collections::{HashMap, HashSet};

/// Per-function local allocation table and value metadata.
pub(crate) struct FnLocals {
    pub(crate) ctx_local: Option<u32>,
    pub(crate) sret_local: Option<u32>,
    /// Param `LocalSlot` -> Wasm param local index (or `(ptr, len)` for slices).
    pub(crate) param_locals: HashMap<SlotId, (u32, Option<u32>)>,
    /// Non-escaped scalar `LocalSlot` -> Wasm `i32` local index.
    pub(crate) slot_local: HashMap<SlotId, u32>,
    /// Scalar `ValueId` -> Wasm `i32` local index (colored across non-overlapping block-local defs).
    pub(crate) val_local: HashMap<ValueId, u32>,
    /// Compile-time `ConstInt`/`ConstBool` values inlined directly at use sites (#381).
    pub(crate) fn_consts: HashMap<ValueId, (u64, u16)>,
    /// Compile-time linear-memory addresses (`AddrGlobal` / `FieldAddr` chains in non-relocatable mode, #384).
    pub(crate) const_addrs: HashMap<ValueId, u32>,
    /// SSA values guaranteed to already hold `0` or `1` (skip redundant `& 255` masks, #383).
    pub(crate) bool_vals: HashSet<ValueId>,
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

impl FnLocals {
    pub(crate) fn build(
        program: &IrProgram,
        layout: &LayoutWasm,
        state_model: StateModel,
        relocatable: bool,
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

        // Collect SSA use counts, defining blocks, Phi membership, bool values, and constant addresses.
        let mut total_uses: HashMap<ValueId, usize> = HashMap::new();
        let mut def_bb: HashMap<ValueId, BlockId> = HashMap::new();
        let mut cross_block_vals: HashSet<ValueId> = HashSet::new();
        let mut phi_vals: HashSet<ValueId> = HashSet::new();
        let mut bool_vals: HashSet<ValueId> = HashSet::new();
        let mut const_addrs: HashMap<ValueId, u32> = HashMap::new();

        for bb in &f.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    def_bb.insert(d, bb.id);
                }
                match inst {
                    IrInst::Phi { dst, incoming, .. } => {
                        phi_vals.insert(*dst);
                        cross_block_vals.insert(*dst);
                        for &(_, v) in incoming {
                            phi_vals.insert(v);
                            cross_block_vals.insert(v);
                        }
                    }
                    IrInst::ConstBool { dst, .. }
                    | IrInst::QueueIsEmpty { dst, .. }
                    | IrInst::PortBitIn { dst, .. } => {
                        bool_vals.insert(*dst);
                    }
                    IrInst::BinOp {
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
                        bool_vals.insert(*dst);
                    }
                    IrInst::UnOp {
                        dst,
                        op: IrUnOp::Not,
                        ty: IrType::Bool,
                        ..
                    }
                    | IrInst::Cast {
                        dst,
                        to_ty: IrType::Bool,
                        ..
                    }
                    | IrInst::Select {
                        dst,
                        ty: IrType::Bool,
                        ..
                    } => {
                        bool_vals.insert(*dst);
                    }
                    IrInst::AddrGlobal { dst, global } if !relocatable => {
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
                    _ => {}
                }
            }
        }
        // Propagate constant addresses through `FieldAddr` chains (RPO/forward order).
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } = inst
                    && let Some(&base_addr) = const_addrs.get(base)
                    && let Some(sum) = base_addr.checked_add(u32::from(*byte_offset))
                {
                    const_addrs.insert(*dst, sum);
                }
            }
        }

        // Count total uses and identify cross-block SSA values.
        for bb in &f.blocks {
            for inst in &bb.insts {
                inst.for_each_use(|v| {
                    *total_uses.entry(v).or_default() += 1;
                    if def_bb.get(&v).copied() != Some(bb.id) {
                        cross_block_vals.insert(v);
                    }
                });
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
                *total_uses.entry(v).or_default() += 1;
                if def_bb.get(&v).copied() != Some(bb.id) {
                    cross_block_vals.insert(v);
                }
            }
        }

        let fn_consts = aun_ir::regalloc::collect_fn_consts(program, f, 4, &HashSet::new());
        let mem_vals = &layout.fn_mem_vals[&f.id];

        let mut val_local: HashMap<ValueId, u32> = HashMap::new();
        let mut single_use_vals: HashSet<ValueId> = HashSet::new();

        // 1. Cross-block scalar SSA values get dedicated Wasm locals.
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst()
                    && !mem_vals.contains(&d)
                    && !fn_consts.contains_key(&d)
                    && !const_addrs.contains_key(&d)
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
                inst.for_each_use(|v| {
                    if !cross_block_vals.contains(&v) && def_bb.get(&v).copied() == Some(bb.id) {
                        last_use.insert(v, ii);
                    }
                });
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && !cross_block_vals.contains(&v)
                && def_bb.get(&v).copied() == Some(bb.id)
            {
                last_use.insert(v, usize::MAX);
            }

            let mut free_pool: Vec<u32> = local_pool.clone();
            // Sort descending so `pop()` always picks the lowest local index (< 128 -> 1B LEB128).
            free_pool.sort_unstable_by(|a, b| b.cmp(a));
            let mut active: Vec<(ValueId, u32, usize)> = Vec::new(); // (val, local_idx, last_use_ii)

            for (ii, inst) in bb.insts.iter().enumerate() {
                // Release any block-local values whose last use was strictly before `ii`
                // (Wait: values whose last use IS `ii` are read before `inst.dst()` is written,
                // so we can even reuse them after releasing `< ii`, or safely release `< ii` first).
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
                    && !mem_vals.contains(&d)
                    && !fn_consts.contains_key(&d)
                    && !const_addrs.contains_key(&d)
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
            val_local,
            fn_consts,
            const_addrs,
            bool_vals,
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
