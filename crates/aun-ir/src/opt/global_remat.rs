//! Interprocedural unmodified global load rematerialization (#303).
//!
//! On register-starved targets with `rematerialize_local_loads` (e.g. Z80),
//! cross-block SSA values loaded from a static global (like `let force = G_HUD.force_all;`
//! or `let mult = G_CAMPAIGN.mult;`) get demoted into local Uchiguri spill slots
//! (`ld a, (__aun_ram + 392); ld (__aun_ram + 886), a`) and reloaded from the spill slot
//! instead of the original static address.
//!
//! When whole-program mod-ref analysis proves that global `g` is never modified along any
//! path from the initial `LoadPtr(AddrGlobal(g) + off)` to any `LoadLocal(slot)` (including
//! across intervening calls that do not write `g`, or when `g` is only written at function
//! exit after the last read), this pass rematerializes the direct static load at each use
//! and eliminates the spill slot and entry copy.

use crate::{BlockId, IrFunction, IrInst, IrProgram, IrType, SlotId, Terminator, ValueId};
use std::collections::{HashMap, HashSet, VecDeque};

/// Computes per-function sets of globals that may be written (directly or transitively),
/// plus a conservative `may_write_any` flag for unknown-pointer stores, `InlineAsm`,
/// `ExternCall`, and `CallIndirect`.
fn compute_global_mod_ref(program: &IrProgram) -> (Vec<HashSet<u32>>, Vec<bool>) {
    let n_fns = program.functions.len();
    let mut may_write: Vec<HashSet<u32>> = vec![HashSet::new(); n_fns];
    let mut may_write_any = vec![false; n_fns];
    let mut call_edges: Vec<Vec<usize>> = vec![Vec::new(); n_fns];

    for (fi, func) in program.functions.iter().enumerate() {
        let mut ptr_global: HashMap<ValueId, u32> = HashMap::new();
        let mut local_ptr: HashSet<ValueId> = HashSet::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrGlobal { dst, global } => {
                        ptr_global.insert(*dst, *global);
                    }
                    IrInst::AddrLocal { dst, .. } => {
                        local_ptr.insert(*dst);
                    }
                    IrInst::FieldAddr { dst, base, .. } | IrInst::IndexAddr { dst, base, .. } => {
                        if let Some(&g) = ptr_global.get(base) {
                            ptr_global.insert(*dst, g);
                        } else if local_ptr.contains(base) {
                            local_ptr.insert(*dst);
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut fn_any = false;
        let mut mark_addr_write = |addr: ValueId, fn_any: &mut bool| {
            if let Some(&g) = ptr_global.get(&addr) {
                may_write[fi].insert(g);
            } else if !local_ptr.contains(&addr) {
                *fn_any = true;
            }
        };

        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::StorePtr { addr, .. } => mark_addr_write(*addr, &mut fn_any),
                    IrInst::MemCopy { dst_addr, .. }
                    | IrInst::MemSet { dst_addr, .. }
                    | IrInst::MemFill { dst_addr, .. } => mark_addr_write(*dst_addr, &mut fn_any),
                    IrInst::StateTransition {
                        machine_id,
                        machine_addr,
                        ..
                    } => {
                        mark_addr_write(*machine_addr, &mut fn_any);
                        if let Some(mdef) = program.machines.get(*machine_id as usize) {
                            for st in &mdef.states {
                                if let Some(ef) = st.on_exit {
                                    call_edges[fi].push(ef as usize);
                                }
                                if let Some(ef) = st.on_enter {
                                    call_edges[fi].push(ef as usize);
                                }
                            }
                        }
                    }
                    IrInst::PoolAlloc { pool_addr, .. } | IrInst::PoolFree { pool_addr, .. } => {
                        mark_addr_write(*pool_addr, &mut fn_any);
                    }
                    IrInst::QueuePush { queue_addr, .. } | IrInst::QueuePop { queue_addr, .. } => {
                        mark_addr_write(*queue_addr, &mut fn_any);
                    }
                    IrInst::Call { func: callee, .. } => {
                        call_edges[fi].push(*callee as usize);
                    }
                    IrInst::StateDispatch {
                        machine_id, method, ..
                    } => {
                        if let Some(mdef) = program.machines.get(*machine_id as usize) {
                            for st in &mdef.states {
                                if let Some(&fid) = st.methods.get(method) {
                                    call_edges[fi].push(fid as usize);
                                }
                            }
                        }
                    }
                    IrInst::ExternCall { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::InlineAsm { .. } => {
                        fn_any = true;
                    }
                    _ => {}
                }
            }
        }
        if fn_any {
            may_write_any[fi] = true;
        }
    }

    // Fixed-point propagation along call graph.
    loop {
        let mut changed = false;
        for fi in 0..n_fns {
            for &callee in &call_edges[fi] {
                if callee >= n_fns || callee == fi {
                    continue;
                }
                if may_write_any[callee] && !may_write_any[fi] {
                    may_write_any[fi] = true;
                    changed = true;
                }
                if !may_write_any[fi] {
                    let to_add: Vec<u32> = may_write[callee]
                        .iter()
                        .copied()
                        .filter(|g| !may_write[fi].contains(g))
                        .collect();
                    if !to_add.is_empty() {
                        may_write[fi].extend(to_add);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    (may_write, may_write_any)
}

/// Rematerializes single-def local slots initialized from unmodified static globals directly
/// at each `LoadLocal` site across `program`. Returns `true` if any slot was rematerialized.
pub(super) fn rematerialize_unmodified_global_locals(program: &mut IrProgram) -> bool {
    let (fn_may_write, fn_may_write_any) = compute_global_mod_ref(program);
    let global_is_volatile: Vec<bool> = program.globals.iter().map(|g| g.volatile).collect();
    let machines = &program.machines;

    let mut any_changed = false;
    for func in &mut program.functions {
        if func.blocks.len() < 2 {
            continue;
        }
        if rematerialize_in_fn(
            func,
            &global_is_volatile,
            machines,
            &fn_may_write,
            &fn_may_write_any,
        ) {
            any_changed = true;
        }
    }
    any_changed
}

fn rematerialize_in_fn(
    func: &mut IrFunction,
    global_is_volatile: &[bool],
    machines: &[crate::MachineDef],
    fn_may_write: &[HashSet<u32>],
    fn_may_write_any: &[bool],
) -> bool {
    let n_slots = func.locals.len();
    let n_bbs = func.blocks.len();

    let mut addr_taken = vec![false; n_slots];
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut ptr_global_off: HashMap<ValueId, (u32, u16)> = HashMap::new();
    let mut local_ptr: HashSet<ValueId> = HashSet::new();
    // Map `LoadPtr` dst -> `(global_id, byte_offset, ty, def_bb_idx, def_inst_idx)`
    let mut global_loads: HashMap<ValueId, (u32, u16, IrType, usize, usize)> = HashMap::new();
    let mut slot_writes: HashMap<SlotId, Vec<(usize, usize, ValueId, IrType)>> = HashMap::new();
    let mut slot_reads: HashMap<SlotId, Vec<(usize, usize)>> = HashMap::new();

    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::AddrLocal { dst, slot } => {
                    if let Some(f) = addr_taken.get_mut(*slot as usize) {
                        *f = true;
                    }
                    local_ptr.insert(*dst);
                }
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::AddrGlobal { dst, global } => {
                    ptr_global_off.insert(*dst, (*global, 0));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(g, off)) = ptr_global_off.get(base)
                        && let Some(new_off) = off.checked_add(*byte_offset)
                    {
                        ptr_global_off.insert(*dst, (g, new_off));
                    } else if local_ptr.contains(base) {
                        local_ptr.insert(*dst);
                    }
                }
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    ..
                } => {
                    if let Some(&(g, off)) = ptr_global_off.get(base)
                        && let Some(&k) = const_ints.get(index)
                        && k >= 0
                        && let Some(delta) = (k as u32).checked_mul(u32::from(*elem_size))
                        && let Ok(delta16) = u16::try_from(delta)
                        && let Some(new_off) = off.checked_add(delta16)
                    {
                        ptr_global_off.insert(*dst, (g, new_off));
                    } else if local_ptr.contains(base) {
                        local_ptr.insert(*dst);
                    }
                }
                IrInst::LoadPtr {
                    dst,
                    addr,
                    ty,
                    volatile: false,
                } => {
                    if let Some(&(g, off)) = ptr_global_off.get(addr)
                        && ty.is_scalar()
                        && !global_is_volatile.get(g as usize).copied().unwrap_or(true)
                    {
                        global_loads.insert(*dst, (g, off, ty.clone(), bi, ii));
                    }
                }
                IrInst::StoreLocal { slot, val, ty } => {
                    slot_writes
                        .entry(*slot)
                        .or_default()
                        .push((bi, ii, *val, ty.clone()));
                }
                IrInst::LoadLocal { slot, .. } => {
                    slot_reads.entry(*slot).or_default().push((bi, ii));
                }
                _ => {}
            }
        }
    }

    // Build predecessor lists for backward reachability from reads to def.
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_bbs];
    for (bi, bb) in func.blocks.iter().enumerate() {
        match bb.term {
            Terminator::Goto(t) => {
                if let Some(&ti) = id_to_idx.get(&t) {
                    preds[ti].push(bi);
                }
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if let Some(&ti) = id_to_idx.get(&then_bb) {
                    preds[ti].push(bi);
                }
                if else_bb != then_bb
                    && let Some(&ei) = id_to_idx.get(&else_bb)
                {
                    preds[ei].push(bi);
                }
            }
            _ => {}
        }
    }

    // Helper: does instruction `inst` potentially modify global `g`?
    let inst_may_write_global = |inst: &IrInst, g: u32| -> bool {
        let addr_writes_g = |addr: ValueId| -> bool {
            if let Some(&(ag, _)) = ptr_global_off.get(&addr) {
                ag == g
            } else {
                !local_ptr.contains(&addr)
            }
        };
        match inst {
            IrInst::StorePtr { addr, .. } => addr_writes_g(*addr),
            IrInst::MemCopy { dst_addr, .. }
            | IrInst::MemSet { dst_addr, .. }
            | IrInst::MemFill { dst_addr, .. } => addr_writes_g(*dst_addr),
            IrInst::StateTransition {
                machine_id,
                machine_addr,
                ..
            } => {
                if addr_writes_g(*machine_addr) {
                    return true;
                }
                if let Some(mdef) = machines.get(*machine_id as usize) {
                    for st in &mdef.states {
                        for ef in st.on_exit.into_iter().chain(st.on_enter) {
                            let fi = ef as usize;
                            if fn_may_write_any.get(fi).copied().unwrap_or(true)
                                || fn_may_write.get(fi).is_some_and(|s| s.contains(&g))
                            {
                                return true;
                            }
                        }
                    }
                }
                false
            }
            IrInst::PoolAlloc { pool_addr, .. } | IrInst::PoolFree { pool_addr, .. } => {
                addr_writes_g(*pool_addr)
            }
            IrInst::QueuePush { queue_addr, .. } | IrInst::QueuePop { queue_addr, .. } => {
                addr_writes_g(*queue_addr)
            }
            IrInst::Call { func: callee, .. } => {
                let fi = *callee as usize;
                fn_may_write_any.get(fi).copied().unwrap_or(true)
                    || fn_may_write.get(fi).is_some_and(|s| s.contains(&g))
            }
            IrInst::StateDispatch {
                machine_id, method, ..
            } => {
                if let Some(mdef) = machines.get(*machine_id as usize) {
                    for st in &mdef.states {
                        if let Some(&fid) = st.methods.get(method) {
                            let fi = fid as usize;
                            if fn_may_write_any.get(fi).copied().unwrap_or(true)
                                || fn_may_write.get(fi).is_some_and(|s| s.contains(&g))
                            {
                                return true;
                            }
                        }
                    }
                }
                false
            }
            IrInst::ExternCall { .. } | IrInst::CallIndirect { .. } | IrInst::InlineAsm { .. } => {
                true
            }
            _ => false,
        }
    };

    // Identify rematerializable slots: single StoreLocal from a scalar non-volatile global load,
    // with zero `may_write(g)` along any path from `load_bb/load_ii` to any `LoadLocal(slot)`.
    let mut remat_slots: HashMap<SlotId, (u32, u16, IrType)> = HashMap::new();
    for (&slot, writes) in &slot_writes {
        let si = slot as usize;
        if si < func.param_count || si >= n_slots || addr_taken[si] || writes.len() != 1 {
            continue;
        }
        let Some(reads) = slot_reads.get(&slot) else {
            continue;
        };
        if reads.is_empty() {
            continue;
        }
        let (store_bb, _store_ii, store_val, ref store_ty) = writes[0];
        let Some(&(g, off, ref load_ty, load_bb, load_ii)) = global_loads.get(&store_val) else {
            continue;
        };
        if load_ty != store_ty || load_bb != store_bb {
            continue;
        }
        // Only bother if the slot is read in another block (cross-block spill) or across calls.
        let has_cross_bb_read = reads.iter().any(|&(rb, _)| rb != load_bb);
        if !has_cross_bb_read {
            continue;
        }

        // Backward reachability from all read blocks to `load_bb` to collect all blocks/ranges
        // strictly between `(load_bb, load_ii)` and any `(rb, ri)`.
        let mut live_in = vec![false; n_bbs];
        let mut live_out = vec![false; n_bbs];
        let mut q: VecDeque<usize> = VecDeque::new();
        for &(rb, _) in reads {
            if rb != load_bb && !live_in[rb] {
                live_in[rb] = true;
                q.push_back(rb);
            }
        }
        while let Some(b) = q.pop_front() {
            for &p in &preds[b] {
                live_out[p] = true;
                if p != load_bb && !live_in[p] {
                    live_in[p] = true;
                    q.push_back(p);
                }
            }
        }

        let mut modified = false;
        for (bi, bb) in func.blocks.iter().enumerate() {
            if bi == load_bb {
                // Check instructions strictly after `load_ii` up to the last read in `load_bb`
                // (or end of block if `live_out[load_bb]`).
                let end_i = if live_out[load_bb] {
                    bb.insts.len()
                } else {
                    reads
                        .iter()
                        .filter(|&&(rb, _)| rb == load_bb)
                        .map(|&(_, ri)| ri)
                        .max()
                        .unwrap_or(0)
                };
                if end_i > load_ii + 1
                    && bb.insts[load_ii + 1..end_i]
                        .iter()
                        .any(|inst| inst_may_write_global(inst, g))
                {
                    modified = true;
                    break;
                }
            } else if live_out[bi] {
                // Entire block `bi` lies on a path before some later read.
                if bb.insts.iter().any(|inst| inst_may_write_global(inst, g)) {
                    modified = true;
                    break;
                }
            } else if live_in[bi] {
                // Block `bi` contains a read (and does not flow to any later read); check before last read.
                let end_i = reads
                    .iter()
                    .filter(|&&(rb, _)| rb == bi)
                    .map(|&(_, ri)| ri)
                    .max()
                    .unwrap_or(0);
                if bb.insts[..end_i]
                    .iter()
                    .any(|inst| inst_may_write_global(inst, g))
                {
                    modified = true;
                    break;
                }
            }
        }

        if !modified {
            remat_slots.insert(slot, (g, off, load_ty.clone()));
        }
    }

    if remat_slots.is_empty() {
        return false;
    }

    let mut next_val = func.next_val;
    let mut alloc_val = || {
        let v = next_val;
        next_val += 1;
        v
    };

    for bb in &mut func.blocks {
        let old = std::mem::take(&mut bb.insts);
        let mut new_insts = Vec::with_capacity(old.len() + 4);
        for inst in old {
            match inst {
                IrInst::StoreLocal { slot, .. } if remat_slots.contains_key(&slot) => {
                    // Drop the entry spill store; original LoadPtr becomes dead for DCE.
                }
                IrInst::LoadLocal { dst, slot, ty } if remat_slots.contains_key(&slot) => {
                    let (g, off, _) = &remat_slots[&slot];
                    let a0 = alloc_val();
                    new_insts.push(IrInst::AddrGlobal {
                        dst: a0,
                        global: *g,
                    });
                    let addr = if *off != 0 {
                        let a1 = alloc_val();
                        new_insts.push(IrInst::FieldAddr {
                            dst: a1,
                            base: a0,
                            byte_offset: *off,
                        });
                        a1
                    } else {
                        a0
                    };
                    new_insts.push(IrInst::LoadPtr {
                        dst,
                        addr,
                        ty,
                        volatile: false,
                    });
                }
                other => new_insts.push(other),
            }
        }
        bb.insts = new_insts;
    }
    func.next_val = next_val;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opt::{OptConfig, optimize_program_with_config};
    use crate::{ArithMode, BasicBlock, IntType, IrBinOp, IrGlobal, IrType, LocalSlot};

    fn make_u8_global(name: &str) -> IrGlobal {
        IrGlobal {
            name: name.into(),
            ty: IrType::Int(IntType::U8),
            is_pub: false,
            mutable: true,
            in_rom: false,
            volatile: false,
            fixed_addr: None,
            is_extern: false,
            align: 1,
            soa: false,
            space: None,
            owner_state: None,
            owned_by_irq: None,
            export_name: None,
            zero_on_enter: false,
            export_asm_layout: None,
            init: Vec::new(),
        }
    }

    fn make_fn(id: u32, name: &str, ret_ty: IrType) -> IrFunction {
        IrFunction {
            id,
            name: name.into(),
            is_pub: true,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            param_count: 0,
            locals: Vec::new(),
            ret_ty,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: Vec::new(),
            next_val: 0,
        }
    }

    #[test]
    fn issue303_rematerializes_unmodified_global_and_skips_modified_global() {
        let mut prog = IrProgram::default();
        prog.globals.push(make_u8_global("G_FORCE"));
        prog.globals.push(make_u8_global("G_MUT"));

        let mut f_touch = make_fn(0, "touch_g1", IrType::Unit);
        f_touch.blocks.push(BasicBlock {
            id: 0,
            insts: vec![
                IrInst::AddrGlobal { dst: 0, global: 1 },
                IrInst::ConstInt {
                    dst: 1,
                    val: 7,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::StorePtr {
                    addr: 0,
                    val: 1,
                    ty: IrType::Int(IntType::U8),
                    volatile: false,
                },
            ],
            term: Terminator::Return(None),
        });
        f_touch.next_val = 2;

        let mut f_main = make_fn(1, "main", IrType::Int(IntType::U8));
        f_main.locals = vec![
            LocalSlot {
                id: 0,
                name: "s_force".into(),
                ty: IrType::Int(IntType::U8),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "s_mut".into(),
                ty: IrType::Int(IntType::U8),
                mutable: false,
            },
        ];
        f_main.blocks.push(BasicBlock {
            id: 0,
            insts: vec![
                IrInst::AddrGlobal { dst: 0, global: 0 },
                IrInst::LoadPtr {
                    dst: 1,
                    addr: 0,
                    ty: IrType::Int(IntType::U8),
                    volatile: false,
                },
                IrInst::StoreLocal {
                    slot: 0,
                    val: 1,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::AddrGlobal { dst: 2, global: 1 },
                IrInst::LoadPtr {
                    dst: 3,
                    addr: 2,
                    ty: IrType::Int(IntType::U8),
                    volatile: false,
                },
                IrInst::StoreLocal {
                    slot: 1,
                    val: 3,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::Call {
                    dst: None,
                    func: 0,
                    args: vec![],
                },
            ],
            term: Terminator::Goto(1),
        });
        f_main.blocks.push(BasicBlock {
            id: 1,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 4,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::LoadLocal {
                    dst: 5,
                    slot: 1,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::BinOp {
                    dst: 6,
                    op: IrBinOp::Add,
                    ty: IrType::Int(IntType::U8),
                    lhs: 4,
                    rhs: 5,
                    mode: ArithMode::Wrapping,
                    site_id: 0,
                },
                IrInst::AddrGlobal { dst: 7, global: 0 },
                IrInst::ConstInt {
                    dst: 8,
                    val: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::StorePtr {
                    addr: 7,
                    val: 8,
                    ty: IrType::Int(IntType::U8),
                    volatile: false,
                },
            ],
            term: Terminator::Return(Some(6)),
        });
        f_main.next_val = 9;

        prog.functions.push(f_touch);
        prog.functions.push(f_main);

        let changed = rematerialize_unmodified_global_locals(&mut prog);
        assert!(changed, "expected G_FORCE slot 0 to be rematerialized");
        let main_fn = &prog.functions[1];
        let has_slot0_load = main_fn.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i, IrInst::LoadLocal { slot: 0, .. }))
        });
        let has_slot1_load = main_fn.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i, IrInst::LoadLocal { slot: 1, .. }))
        });
        assert!(!has_slot0_load, "G_FORCE slot 0 should be rematerialized");
        assert!(
            has_slot1_load,
            "G_MUT slot 1 must NOT be rematerialized across call to touch_g1"
        );
    }

    #[test]
    fn issue303_coalesces_multi_read_spill_to_spill_copy() {
        let mut prog = IrProgram::default();
        let mut f = make_fn(0, "f", IrType::Int(IntType::U8));
        f.param_count = 1;
        f.locals = vec![
            LocalSlot {
                id: 0,
                name: "p".into(),
                ty: IrType::Int(IntType::U8),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "s_copy".into(),
                ty: IrType::Int(IntType::U8),
                mutable: false,
            },
        ];
        f.blocks.push(BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::StoreLocal {
                    slot: 1,
                    val: 0,
                    ty: IrType::Int(IntType::U8),
                },
            ],
            term: Terminator::Goto(1),
        });
        f.blocks.push(BasicBlock {
            id: 1,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 1,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::LoadLocal {
                    dst: 2,
                    slot: 1,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::BinOp {
                    dst: 3,
                    op: IrBinOp::Add,
                    ty: IrType::Int(IntType::U8),
                    lhs: 1,
                    rhs: 2,
                    mode: ArithMode::Wrapping,
                    site_id: 0,
                },
            ],
            term: Terminator::Return(Some(3)),
        });
        f.next_val = 4;
        prog.functions.push(f);

        optimize_program_with_config(&mut prog, &OptConfig::z80());
        let has_slot1_store = prog.functions[0].blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: 1, .. }))
        });
        assert!(
            !has_slot1_store,
            "multi-read spill-to-spill copy into slot 1 should be coalesced"
        );
    }
}
