//! Intra-block SSA temporary register allocation for Motorola 68000.
//!
//! Reuses shared `aun_ir::regalloc::intra::collect_bb_local_uses` to keep block-local
//! pointer/address temporaries in caller-saved address registers (`a2`, `a3`, `a4`) and
//! block-local scalar temporaries in caller-saved data register `d2` with zero prologue
//! save/restore cost.

use crate::layout::type_size;
use aun_ir::regalloc::intra::collect_bb_local_uses;
use aun_ir::{BasicBlock, IrBinOp, IrInst, IrProgram, IrType, SlotId, Terminator, ValueId};
use std::collections::{HashMap, HashSet};

/// Caller-saved address registers kept free of non-call instruction clobbers.
pub(super) const SCRATCH_AREGS: [&str; 3] = ["a2", "a3", "a4"];

/// Returns `true` if `inst` may clobber caller-saved address registers `a2..a4`.
pub(super) fn inst_clobbers_a_scratch(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::InlineAsm(_)
    )
}

/// Returns `true` if `inst` may clobber caller-saved data register `d2` during execution
/// (after reading its own inputs, before producing its own `dst`).
pub(super) fn inst_clobbers_d2(program: &IrProgram, inst: &IrInst) -> bool {
    match inst {
        IrInst::Call { .. }
        | IrInst::CallIndirect { .. }
        | IrInst::ExternCall { .. }
        | IrInst::StateDispatch { .. }
        | IrInst::InlineAsm(_)
        | IrInst::PoolAlloc { .. }
        | IrInst::PoolFree { .. }
        | IrInst::PoolElemAddr { .. }
        | IrInst::QueuePush { .. }
        | IrInst::QueuePop { .. }
        | IrInst::MemSet { .. }
        | IrInst::FixedInt { .. } => true,
        IrInst::Cast { from_ty, to_ty, .. } => {
            matches!(from_ty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0)
                || matches!(to_ty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0)
        }
        IrInst::BinOp { op, ty, .. } => {
            matches!(
                op,
                IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div | IrBinOp::Rem
            ) || matches!(ty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0)
                || (matches!(op, IrBinOp::Shl | IrBinOp::Shr) && type_size(program, ty) == 4)
        }
        _ => false,
    }
}

/// Returns `true` if `inst` must not read an input operand from `d2` because it loads
/// arbitrary user-specified registers (potentially overwriting `d2` before reading it).
fn inst_forbids_d2_input(program: &IrProgram, inst: &IrInst) -> bool {
    match inst {
        IrInst::InlineAsm(_) | IrInst::ExternCall { .. } => true,
        IrInst::CallIndirect { sig, .. } => sig
            .map(|sid| {
                !program.fn_ptr_sigs[sid as usize]
                    .params
                    .iter()
                    .all(|(_, r)| r.is_empty())
            })
            .unwrap_or(true),
        _ => false,
    }
}

/// Returns `true` if `v` is only consumed in positions where an M68k address register
/// (`a2..a4`) is legal on plain 68000 (no byte moves, no `tst`/`cmpi`/`and`/`or`/`eor` on `An`).
fn all_uses_allow_areg(
    program: &IrProgram,
    bb: &BasicBlock,
    use_positions: &[usize],
    v: ValueId,
) -> bool {
    for &pos in use_positions {
        if pos >= bb.insts.len() {
            match &bb.term {
                Terminator::Return(Some(rv)) if *rv == v => continue,
                _ => return false,
            }
        }
        let ok = match &bb.insts[pos] {
            IrInst::FieldAddr { base, .. } => *base == v,
            IrInst::IndexAddr { base, index, .. } => *base == v && *index != v,
            IrInst::LoadPtr { addr, .. } => *addr == v,
            IrInst::StorePtr { addr, val, .. } => *addr == v || *val == v,
            IrInst::MemCopy {
                dst_addr, src_addr, ..
            } => *dst_addr == v || *src_addr == v,
            IrInst::MemSet { dst_addr, val, .. } => *dst_addr == v && *val != v,
            IrInst::MemFill { dst_addr, .. } => *dst_addr == v,
            IrInst::MakeSlice { ptr, len, .. } => *ptr == v && *len != v,
            IrInst::StoreLocal { val, .. } => *val == v,
            IrInst::Call { args, .. } => args.contains(&v),
            IrInst::CallIndirect {
                addr, args, sig, ..
            } => {
                sig.is_some_and(|sid| {
                    program.fn_ptr_sigs[sid as usize]
                        .params
                        .iter()
                        .all(|(_, r)| r.is_empty())
                }) && (*addr == v || args.iter().any(|&(a, _)| a == v))
            }
            IrInst::StateTag { machine_addr, .. } => *machine_addr == v,
            IrInst::StateTransition {
                machine_addr,
                field_vals,
                ..
            } => *machine_addr == v && field_vals.iter().all(|&(_, fv, _)| fv != v),
            IrInst::StateDispatch {
                machine_addr, args, ..
            } => *machine_addr == v || args.contains(&v),
            IrInst::PoolAlloc {
                pool_addr,
                init_addr,
                ..
            } => *pool_addr == v || *init_addr == v,
            IrInst::PoolFree {
                pool_addr, handle, ..
            } => *pool_addr == v && *handle != v,
            IrInst::PoolElemAddr {
                pool_addr, handle, ..
            } => *pool_addr == v && *handle != v,
            IrInst::QueuePush {
                queue_addr, val, ..
            } => *queue_addr == v && *val != v,
            IrInst::QueuePop {
                queue_addr,
                out_addr,
                ..
            } => *queue_addr == v || *out_addr == v,
            IrInst::QueueIsEmpty { queue_addr, .. } | IrInst::QueueLen { queue_addr, .. } => {
                *queue_addr == v
            }
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Returns `true` if `inst` is a candidate to write directly into a caller-saved address register.
fn can_def_in_areg(program: &IrProgram, even_ptrs: &HashSet<ValueId>, inst: &IrInst) -> bool {
    match inst {
        IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::FieldAddr { .. }
        | IrInst::IndexAddr { .. }
        | IrInst::SlicePtr { .. } => true,
        IrInst::LoadPtr {
            addr, ty, volatile, ..
        } => {
            type_size(program, ty) == 4
                && matches!(ty, IrType::Ref { .. })
                && (*volatile || even_ptrs.contains(addr))
        }
        _ => false,
    }
}

/// Returns `true` if `inst` can write its scalar (1/2/4-byte) result directly into `d2`.
fn can_def_in_d2(program: &IrProgram, even_ptrs: &HashSet<ValueId>, inst: &IrInst) -> bool {
    match inst {
        IrInst::ConstInt { ty, .. } => matches!(type_size(program, ty), 1 | 2 | 4),
        IrInst::ConstBool { .. }
        | IrInst::StateTag { .. }
        | IrInst::QueueIsEmpty { .. }
        | IrInst::QueueLen { .. }
        | IrInst::SliceLen { .. } => true,
        IrInst::LoadPtr {
            addr, ty, volatile, ..
        } => {
            let sz = type_size(program, ty);
            sz == 1 || (matches!(sz, 2 | 4) && (*volatile || even_ptrs.contains(addr)))
        }
        IrInst::BinOp { ty, .. } | IrInst::UnOp { ty, .. } => {
            matches!(type_size(program, ty), 1 | 2 | 4)
        }
        IrInst::Cast { to_ty, .. } => matches!(type_size(program, to_ty), 1 | 2 | 4),
        IrInst::FixedInt { base, .. } => matches!(base.byte_size(), 1 | 2 | 4),
        IrInst::Call {
            dst: Some(_), func, ..
        } => matches!(
            type_size(program, &program.functions[*func as usize].ret_ty),
            1 | 2 | 4
        ),
        _ => false,
    }
}

/// Plans intra-block caller-saved register assignments (`a2..a4` for pointers, `d2` for scalars)
/// for block-local SSA temporaries in `bb` in $O(|bb|)$ time.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_bb_regs(
    program: &IrProgram,
    bb: &BasicBlock,
    emit_end: usize,
    total_uses: &HashMap<ValueId, usize>,
    phi_vals: &HashSet<ValueId>,
    must_be_in_ram: &HashSet<ValueId>,
    elided_consts: &HashSet<ValueId>,
    cur_slot_regs: &HashMap<SlotId, &'static str>,
    even_ptrs: &HashSet<ValueId>,
    val_size: impl Fn(ValueId) -> u16,
) -> HashMap<ValueId, &'static str> {
    let info = collect_bb_local_uses(bb, None, total_uses, phi_vals, must_be_in_ram, 4, &val_size);

    // Precompute prefix sums of clobbering instructions so live-range interference is O(1).
    let n = bb.insts.len();
    let mut a_clob_prefix = vec![0u32; n + 1];
    let mut d2_clob_prefix = vec![0u32; n + 1];
    for (i, inst) in bb.insts.iter().enumerate() {
        a_clob_prefix[i + 1] = a_clob_prefix[i] + u32::from(inst_clobbers_a_scratch(inst));
        d2_clob_prefix[i + 1] = d2_clob_prefix[i] + u32::from(inst_clobbers_d2(program, inst));
    }

    let mut assigned: HashMap<ValueId, &'static str> = HashMap::new();
    // Active expiry index (`last_use_i`) for each caller-saved register.
    // A register with expiry `e <= i` is dead by instruction `i` (usable at `i`, since `i` reads
    // its inputs before writing its destination).
    let mut areg_free_at: [usize; 3] = [0; 3];
    let mut d2_free_at: usize = 0;

    for (i, inst) in bb.insts.iter().enumerate().take(emit_end) {
        let Some(dst) = inst.dst() else {
            continue;
        };
        if !info.local_rem.contains_key(&dst) || elided_consts.contains(&dst) {
            continue;
        }
        // Skip producers that will be fused directly into a callee-saved `StoreLocal` slot reg.
        if i + 1 < emit_end
            && let IrInst::StoreLocal {
                slot: dst_slot,
                val: st_val,
                ty: st_ty,
            } = &bb.insts[i + 1]
            && cur_slot_regs.contains_key(dst_slot)
            && matches!(type_size(program, st_ty), 1 | 2 | 4)
            && *st_val == dst
            && total_uses.get(&dst).copied().unwrap_or(0) == 1
            && matches!(
                inst,
                IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::BinOp {
                        op: IrBinOp::Add
                            | IrBinOp::Sub
                            | IrBinOp::BitAnd
                            | IrBinOp::BitOr
                            | IrBinOp::BitXor,
                        ..
                    }
            )
        {
            continue;
        }

        let Some(uses) = info.val_use_pos.get(&dst) else {
            continue;
        };
        let Some(&last_use) = uses.last() else {
            continue;
        };
        if last_use <= i {
            continue;
        }
        // Exclusive interior interval `(i, last_use)` clamped to `n`:
        let interior_end = last_use.min(n);

        // 1. Try caller-saved address register (`a2..a4`) for 4-byte pointer/address values.
        if val_size(dst) == 4
            && can_def_in_areg(program, even_ptrs, inst)
            && a_clob_prefix[interior_end] == a_clob_prefix[i + 1]
            && all_uses_allow_areg(program, bb, uses, dst)
            && let Some(slot_idx) = areg_free_at.iter().position(|&exp| exp <= i)
        {
            assigned.insert(dst, SCRATCH_AREGS[slot_idx]);
            areg_free_at[slot_idx] = last_use;
            continue;
        }

        // 2. Try caller-saved data register (`d2`) for 1/2/4-byte scalar values.
        if can_def_in_d2(program, even_ptrs, inst)
            && d2_free_at <= i
            && d2_clob_prefix[interior_end] == d2_clob_prefix[i + 1]
            && uses
                .iter()
                .all(|&u| u >= n || !inst_forbids_d2_input(program, &bb.insts[u]))
        {
            // Also disallow `d2` if a `CallIndirect` with reg bindings is used or if `StorePtr`
            // is odd-aligned (already filtered by `must_be_in_ram`).
            assigned.insert(dst, "d2");
            d2_free_at = last_use;
        }
    }

    assigned
}
