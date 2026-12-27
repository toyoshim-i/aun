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

/// Byte-range write summary for a single static global (#324).
/// Distinguishes field-level writes (e.g. `G_HUD.prev_score`) from writes to another
/// field of the same struct global (e.g. `G_HUD.force_all`), while falling back to
/// `Whole` on dynamic-indexed or bulk writes.
#[derive(Debug, Clone, PartialEq, Eq)]
enum GlobalWriteRange {
    Whole,
    Ranges(Vec<(u16, u16)>),
}

impl GlobalWriteRange {
    fn insert_range(&mut self, off: u16, sz: u16) -> bool {
        if sz == 0 {
            return false;
        }
        match self {
            Self::Whole => false,
            Self::Ranges(rs) => {
                if rs.contains(&(off, sz)) {
                    false
                } else {
                    rs.push((off, sz));
                    if rs.len() > 16 {
                        *self = Self::Whole;
                    }
                    true
                }
            }
        }
    }

    fn insert_whole(&mut self) -> bool {
        if matches!(self, Self::Whole) {
            false
        } else {
            *self = Self::Whole;
            true
        }
    }

    fn merge_from(&mut self, other: &Self) -> bool {
        match other {
            Self::Whole => self.insert_whole(),
            Self::Ranges(rs) => {
                let mut changed = false;
                for &(off, sz) in rs {
                    if self.insert_range(off, sz) {
                        changed = true;
                    }
                }
                changed
            }
        }
    }

    fn overlaps(&self, off: u16, sz: u16) -> bool {
        let end = off.saturating_add(sz.max(1));
        match self {
            Self::Whole => true,
            Self::Ranges(rs) => rs
                .iter()
                .any(|&(wo, wsz)| wo < end && off < wo.saturating_add(wsz.max(1))),
        }
    }
}

fn mark_global_write(
    map: &mut HashMap<u32, GlobalWriteRange>,
    g: u32,
    off_opt: Option<u16>,
    sz: u16,
) {
    let entry = map
        .entry(g)
        .or_insert_with(|| GlobalWriteRange::Ranges(Vec::new()));
    if let Some(off) = off_opt
        && sz > 0
    {
        entry.insert_range(off, sz);
    } else {
        entry.insert_whole();
    }
}

fn type_contains_ptr(ty: &IrType, structs: &[crate::StructDef]) -> bool {
    match ty {
        IrType::Ref { .. } | IrType::VolatileRef { .. } | IrType::Slice { .. } => true,
        IrType::Array { elem, .. } => type_contains_ptr(elem, structs),
        IrType::Struct(sid) => structs
            .get(*sid as usize)
            .is_some_and(|s| s.fields.iter().any(|f| type_contains_ptr(&f.1, structs))),
        _ => false,
    }
}

/// Computes which globals have their address escape (passed as a call/extern argument,
/// stored into memory/locals, returned, cast to integer, or aliased by overlapping fixed
/// addresses / volatile / IRQ ownership).
/// A global with `escapes == false` cannot be aliased by an unknown-pointer `StorePtr` in pure
/// Aun functions (e.g., `put_str` / `tvram_flush` writing through a slice/TVRAM pointer) (#347, #406).
fn compute_global_addr_escapes(program: &IrProgram) -> Vec<bool> {
    // If any pure Aun code forges a pointer via Cast, or any non-private global holds a pointer
    // that external code could have initialized to a fixed/extern/exported global, conservatively
    // treat all non-private globals as escaping.
    let any_ptr_cast = program.functions.iter().any(|f| {
        f.blocks.iter().any(|bb| {
            bb.insts.iter().any(|inst| {
                matches!(
                    inst,
                    IrInst::Cast {
                        to_ty: IrType::Ref { .. }
                            | IrType::VolatileRef { .. }
                            | IrType::Slice { .. },
                        ..
                    }
                )
            })
        })
    });
    let any_non_priv_ptr_global = program.globals.iter().any(|g| {
        (g.is_extern
            || g.is_pub
            || g.fixed_addr.is_some()
            || g.export_name.is_some()
            || g.export_asm_layout.is_some())
            && type_contains_ptr(&g.ty, &program.structs)
    });

    // Check for overlapping fixed_addr globals: if two fixed_addr globals overlap, both escape.
    let fixed_ranges: Vec<(usize, u32, u32)> = program
        .globals
        .iter()
        .enumerate()
        .filter_map(|(i, g)| {
            let start = g.fixed_addr?;
            let sz = u32::from(program.type_size(&g.ty).max(1));
            Some((i, start, start.saturating_add(sz)))
        })
        .collect();
    let mut fixed_overlaps = vec![false; program.globals.len()];
    for idx_a in 0..fixed_ranges.len() {
        let (ga, sa, ea) = fixed_ranges[idx_a];
        for &(gb, sb, eb) in &fixed_ranges[idx_a + 1..] {
            if sa < eb && sb < ea {
                fixed_overlaps[ga] = true;
                fixed_overlaps[gb] = true;
            }
        }
    }

    let mut escapes: Vec<bool> = program
        .globals
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let non_priv = g.is_extern
                || g.fixed_addr.is_some()
                || g.export_name.is_some()
                || g.export_asm_layout.is_some();
            g.volatile
                || g.owned_by_irq.is_some()
                || fixed_overlaps[i]
                || (non_priv && (any_ptr_cast || any_non_priv_ptr_global))
        })
        .collect();

    for func in &program.functions {
        let mut ptr_g: HashMap<ValueId, u32> = HashMap::new();
        // Fixed-point propagation of global-derived pointers within `func` (handles Phi/Copy).
        loop {
            let mut changed = false;
            for bb in &func.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::AddrGlobal { dst, global } => {
                            if ptr_g.insert(*dst, *global) != Some(*global) {
                                changed = true;
                            }
                        }
                        IrInst::FieldAddr { dst, base, .. }
                        | IrInst::IndexAddr { dst, base, .. } => {
                            if let Some(&g) = ptr_g.get(base)
                                && ptr_g.insert(*dst, g) != Some(g)
                            {
                                changed = true;
                            }
                        }
                        IrInst::Phi { dst, incoming, .. } => {
                            let mut same: Option<u32> = None;
                            let mut ok = !incoming.is_empty();
                            for &(_, v) in incoming {
                                match ptr_g.get(&v) {
                                    Some(&g) => {
                                        if let Some(prev) = same {
                                            if prev != g {
                                                ok = false;
                                                break;
                                            }
                                        } else {
                                            same = Some(g);
                                        }
                                    }
                                    None => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok
                                && let Some(g) = same
                                && ptr_g.insert(*dst, g) != Some(g)
                            {
                                changed = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !changed {
                break;
            }
        }
        if ptr_g.is_empty() {
            continue;
        }
        // Any use of a global-derived pointer outside direct memory/address ops escapes it.
        let mut mark_if_global = |v: ValueId| {
            if let Some(&g) = ptr_g.get(&v)
                && let Some(slot) = escapes.get_mut(g as usize)
            {
                *slot = true;
            }
        };
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrGlobal { .. }
                    | IrInst::FieldAddr { .. }
                    | IrInst::IndexAddr { .. }
                    | IrInst::Phi { .. }
                    | IrInst::LoadPtr { .. }
                    | IrInst::MemCopy { .. }
                    | IrInst::MemSet { .. }
                    | IrInst::MemFill { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::PoolAlloc { .. }
                    | IrInst::PoolFree { .. }
                    | IrInst::QueuePush { .. }
                    | IrInst::QueuePop { .. } => {}
                    IrInst::StorePtr { val, .. } => {
                        // Storing the pointer *value* into memory escapes it; `addr` does not.
                        mark_if_global(*val);
                    }
                    IrInst::Call { .. } => {
                        // Passing a global pointer to a direct Aun `Call` is tracked
                        // call-site-specifically in `compute_global_mod_ref` and
                        // `rematerialize_in_fn` (#411), rather than escaping globally.
                    }
                    other => {
                        other.for_each_use(&mut mark_if_global);
                    }
                }
            }
            match &bb.term {
                Terminator::Return(Some(v)) => mark_if_global(*v),
                Terminator::Branch { cond, .. } => mark_if_global(*cond),
                _ => {}
            }
        }
    }
    escapes
}

/// Computes per-function maps of globals (and byte ranges within struct globals) that may
/// be written (directly or transitively), plus:
/// - `may_write_any_all`: true if a function may write any global (including private internal
///   Aun statics) via `InlineAsm`, `CallIndirect`, or callback-capable `ExternCall`.
/// - `may_write_any_ptr`: true if a function writes through an unknown pointer (`StorePtr`,
///   `MemCopy`, etc.) — can only alias globals whose address escapes (#347).
/// - `may_write_any_public`: true if a function calls a `#[no_callback]` `ExternCall` (which
///   may write extern/fixed-addr/public globals, but cannot know the address of unescaped
///   private internal Aun statics unless passed as an argument) (#340).
#[allow(clippy::type_complexity)]
fn compute_global_mod_ref(
    program: &IrProgram,
) -> (
    Vec<HashMap<u32, GlobalWriteRange>>,
    Vec<bool>,
    Vec<bool>,
    Vec<bool>,
) {
    let n_fns = program.functions.len();
    let mut may_write: Vec<HashMap<u32, GlobalWriteRange>> = vec![HashMap::new(); n_fns];
    let mut may_write_any_all = vec![false; n_fns];
    let mut may_write_any_ptr = vec![false; n_fns];
    let mut may_write_any_public = vec![false; n_fns];
    let mut call_edges: Vec<Vec<usize>> = vec![Vec::new(); n_fns];
    let mut call_global_args: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n_fns];

    for (fi, func) in program.functions.iter().enumerate() {
        let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
        let mut ptr_global: HashMap<ValueId, (u32, Option<u16>)> = HashMap::new();
        let mut local_ptr: HashSet<ValueId> = HashSet::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        const_ints.insert(*dst, *val);
                    }
                    IrInst::AddrGlobal { dst, global } => {
                        ptr_global.insert(*dst, (*global, Some(0)));
                    }
                    IrInst::AddrLocal { dst, .. } => {
                        local_ptr.insert(*dst);
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        if let Some(&(g, off_opt)) = ptr_global.get(base) {
                            ptr_global.insert(
                                *dst,
                                (g, off_opt.and_then(|o| o.checked_add(*byte_offset))),
                            );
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
                        if let Some(&(g, off_opt)) = ptr_global.get(base) {
                            let new_off = off_opt.and_then(|off| {
                                let k = *const_ints.get(index)?;
                                if k < 0 {
                                    return None;
                                }
                                let delta = (k as u32).checked_mul(u32::from(*elem_size))?;
                                let delta16 = u16::try_from(delta).ok()?;
                                off.checked_add(delta16)
                            });
                            ptr_global.insert(*dst, (g, new_off));
                        } else if local_ptr.contains(base) {
                            local_ptr.insert(*dst);
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut fn_any_all = false;
        let mut fn_any_ptr = false;
        let mut fn_any_pub = false;
        let mut mark_addr_write = |addr: ValueId, sz: u16, fn_ptr: &mut bool| {
            if let Some(&(g, off_opt)) = ptr_global.get(&addr) {
                mark_global_write(&mut may_write[fi], g, off_opt, sz);
            } else if !local_ptr.contains(&addr) {
                *fn_ptr = true;
            }
        };

        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::StorePtr { addr, ty, .. } => {
                        let sz = program.type_size(ty);
                        mark_addr_write(*addr, sz, &mut fn_any_ptr);
                    }
                    IrInst::MemCopy { dst_addr, .. }
                    | IrInst::MemSet { dst_addr, .. }
                    | IrInst::MemFill { dst_addr, .. } => {
                        mark_addr_write(*dst_addr, 0, &mut fn_any_ptr)
                    }
                    IrInst::StateTransition {
                        machine_id,
                        machine_addr,
                        ..
                    } => {
                        mark_addr_write(*machine_addr, 0, &mut fn_any_ptr);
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
                        mark_addr_write(*pool_addr, 0, &mut fn_any_ptr);
                    }
                    IrInst::QueuePush { queue_addr, .. } | IrInst::QueuePop { queue_addr, .. } => {
                        mark_addr_write(*queue_addr, 0, &mut fn_any_ptr);
                    }
                    IrInst::Call {
                        func: callee, args, ..
                    } => {
                        call_edges[fi].push(*callee as usize);
                        for &a in args {
                            if let Some(&(g, _)) = ptr_global.get(&a) {
                                call_global_args[fi].push((*callee as usize, g));
                            }
                        }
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
                    IrInst::ExternCall {
                        extern_fn, args, ..
                    } => {
                        let is_no_cb = program
                            .externs
                            .get(*extern_fn as usize)
                            .is_some_and(|e| e.no_callback);
                        if is_no_cb {
                            fn_any_pub = true;
                            for &a in args {
                                if ptr_global.contains_key(&a) {
                                    let mut dummy = false;
                                    mark_addr_write(a, 0, &mut dummy);
                                }
                            }
                        } else {
                            fn_any_all = true;
                        }
                    }
                    IrInst::CallIndirect { .. } | IrInst::InlineAsm(_) => {
                        fn_any_all = true;
                    }
                    _ => {}
                }
            }
        }
        if fn_any_all {
            may_write_any_all[fi] = true;
        }
        if fn_any_ptr || fn_any_all {
            may_write_any_ptr[fi] = true;
        }
        if fn_any_pub || fn_any_all {
            may_write_any_public[fi] = true;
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
                if may_write_any_all[callee] && !may_write_any_all[fi] {
                    may_write_any_all[fi] = true;
                    changed = true;
                }
                if may_write_any_ptr[callee] && !may_write_any_ptr[fi] {
                    may_write_any_ptr[fi] = true;
                    changed = true;
                }
                if may_write_any_public[callee] && !may_write_any_public[fi] {
                    may_write_any_public[fi] = true;
                    changed = true;
                }
                if !may_write_any_all[fi] {
                    let callee_writes: Vec<(u32, GlobalWriteRange)> = may_write[callee]
                        .iter()
                        .map(|(&g, r)| (g, r.clone()))
                        .collect();
                    for (g, r) in callee_writes {
                        let entry = may_write[fi]
                            .entry(g)
                            .or_insert_with(|| GlobalWriteRange::Ranges(Vec::new()));
                        if entry.merge_from(&r) {
                            changed = true;
                        }
                    }
                }
            }
            if !may_write_any_all[fi] {
                for &(callee, g) in &call_global_args[fi] {
                    if callee < n_fns && may_write_any_ptr[callee] {
                        let entry = may_write[fi]
                            .entry(g)
                            .or_insert_with(|| GlobalWriteRange::Ranges(Vec::new()));
                        if entry.insert_whole() {
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    (
        may_write,
        may_write_any_all,
        may_write_any_ptr,
        may_write_any_public,
    )
}

fn scalar_type_size(ty: &IrType, ptr_sz: u16) -> u16 {
    match ty {
        IrType::Bool | IrType::Enum { .. } | IrType::Handle(_) => 1,
        IrType::Int(it) => it.byte_size(),
        IrType::Fixed { base, .. } => base.byte_size(),
        IrType::Ref { .. } | IrType::VolatileRef { .. } | IrType::FnPtr(_) => ptr_sz,
        _ => 0,
    }
}

struct GlobalRematEnv<'a> {
    global_is_volatile: &'a [bool],
    global_is_mutable: &'a [bool],
    global_is_private: &'a [bool],
    global_addr_escapes: &'a [bool],
    extern_no_callback: &'a [bool],
    ptr_sz: u16,
    machines: &'a [crate::MachineDef],
    fn_may_write: &'a [HashMap<u32, GlobalWriteRange>],
    fn_may_write_any_all: &'a [bool],
    fn_may_write_any_ptr: &'a [bool],
    fn_may_write_any_public: &'a [bool],
}

/// Rematerializes single-def local slots initialized from unmodified static globals directly
/// at each `LoadLocal` site across `program`. Returns `true` if any slot was rematerialized.
pub(super) fn rematerialize_unmodified_global_locals(program: &mut IrProgram) -> bool {
    let (fn_may_write, fn_may_write_any_all, fn_may_write_any_ptr, fn_may_write_any_public) =
        compute_global_mod_ref(program);
    let global_addr_escapes = compute_global_addr_escapes(program);
    let global_is_volatile: Vec<bool> = program
        .globals
        .iter()
        .map(|g| g.volatile || g.owned_by_irq.is_some())
        .collect();
    let global_is_mutable: Vec<bool> = program.globals.iter().map(|g| g.mutable).collect();
    let global_is_private: Vec<bool> = program
        .globals
        .iter()
        .map(|g| {
            !g.is_extern
                && !g.is_pub
                && g.export_name.is_none()
                && g.export_asm_layout.is_none()
                && g.fixed_addr.is_none()
        })
        .collect();
    let extern_no_callback: Vec<bool> = program.externs.iter().map(|e| e.no_callback).collect();
    let ptr_sz = program.type_size(&IrType::FnPtr(0));
    let env = GlobalRematEnv {
        global_is_volatile: &global_is_volatile,
        global_is_mutable: &global_is_mutable,
        global_is_private: &global_is_private,
        global_addr_escapes: &global_addr_escapes,
        extern_no_callback: &extern_no_callback,
        ptr_sz,
        machines: &program.machines,
        fn_may_write: &fn_may_write,
        fn_may_write_any_all: &fn_may_write_any_all,
        fn_may_write_any_ptr: &fn_may_write_any_ptr,
        fn_may_write_any_public: &fn_may_write_any_public,
    };

    let mut any_changed = false;
    for func in &mut program.functions {
        if func.blocks.len() < 2 {
            continue;
        }
        for _ in 0..3 {
            if rematerialize_in_fn(func, &env) {
                any_changed = true;
            } else {
                break;
            }
        }
    }
    any_changed
}

fn rematerialize_in_fn(func: &mut IrFunction, env: &GlobalRematEnv<'_>) -> bool {
    let global_is_volatile = env.global_is_volatile;
    let ptr_sz = env.ptr_sz;
    let machines = env.machines;
    let fn_may_write = env.fn_may_write;
    let fn_may_write_any_all = env.fn_may_write_any_all;
    let fn_may_write_any_ptr = env.fn_may_write_any_ptr;
    let fn_may_write_any_public = env.fn_may_write_any_public;
    let n_slots = func.locals.len();
    let n_bbs = func.blocks.len();
    let fn_has_ptr_param = func.locals.iter().take(func.param_count).any(|l| {
        matches!(
            l.ty,
            IrType::Ref { .. } | IrType::VolatileRef { .. } | IrType::Slice { .. }
        )
    });

    let mut addr_taken = vec![false; n_slots];
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    // Maps pointer SSA values to `(global_id, Option<exact_byte_offset>)`.
    // `None` means a dynamic offset within that specific global (never aliasing other globals).
    let mut ptr_global_off: HashMap<ValueId, (u32, Option<u16>)> = HashMap::new();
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
                    ptr_global_off.insert(*dst, (*global, Some(0)));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(g, off_opt)) = ptr_global_off.get(base) {
                        ptr_global_off
                            .insert(*dst, (g, off_opt.and_then(|o| o.checked_add(*byte_offset))));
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
                    if let Some(&(g, off_opt)) = ptr_global_off.get(base) {
                        let new_off = off_opt.and_then(|off| {
                            let k = *const_ints.get(index)?;
                            if k < 0 {
                                return None;
                            }
                            let delta = (k as u32).checked_mul(u32::from(*elem_size))?;
                            let delta16 = u16::try_from(delta).ok()?;
                            off.checked_add(delta16)
                        });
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
                    if let Some(&(g, Some(off))) = ptr_global_off.get(addr)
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

    // Helper: does instruction `inst` potentially modify byte range `[off..off+load_sz)`
    // of global `g` (#324, #340)?
    let inst_may_write_global = |inst: &IrInst, g: u32, off: u16, load_sz: u16| -> bool {
        if !env
            .global_is_mutable
            .get(g as usize)
            .copied()
            .unwrap_or(true)
        {
            return false;
        }
        let g_is_priv = env
            .global_is_private
            .get(g as usize)
            .copied()
            .unwrap_or(false);
        let g_escapes = env
            .global_addr_escapes
            .get(g as usize)
            .copied()
            .unwrap_or(true)
            || (!g_is_priv && fn_has_ptr_param);
        let end = off.saturating_add(load_sz.max(1));
        let addr_writes_g = |addr: ValueId, w_sz: u16| -> bool {
            if let Some(&(ag, woff_opt)) = ptr_global_off.get(&addr) {
                if ag != g {
                    return false;
                }
                match (woff_opt, w_sz) {
                    (Some(wo), sz) if sz > 0 => wo < end && off < wo.saturating_add(sz),
                    _ => true,
                }
            } else if local_ptr.contains(&addr) {
                false
            } else {
                g_escapes
            }
        };
        let fn_writes_g = |fi: usize| -> bool {
            let writes_all = fn_may_write_any_all.get(fi).copied().unwrap_or(true);
            let writes_ptr = g_escapes && fn_may_write_any_ptr.get(fi).copied().unwrap_or(true);
            let writes_pub = !g_is_priv && fn_may_write_any_public.get(fi).copied().unwrap_or(true);
            writes_all
                || writes_ptr
                || writes_pub
                || fn_may_write
                    .get(fi)
                    .and_then(|m| m.get(&g))
                    .is_some_and(|r| r.overlaps(off, load_sz))
        };
        match inst {
            IrInst::StorePtr { addr, ty, .. } => addr_writes_g(*addr, scalar_type_size(ty, ptr_sz)),
            IrInst::MemCopy { dst_addr, .. }
            | IrInst::MemSet { dst_addr, .. }
            | IrInst::MemFill { dst_addr, .. } => addr_writes_g(*dst_addr, 0),
            IrInst::StateTransition {
                machine_id,
                machine_addr,
                ..
            } => {
                if addr_writes_g(*machine_addr, 0) {
                    return true;
                }
                if let Some(mdef) = machines.get(*machine_id as usize) {
                    for st in &mdef.states {
                        for ef in st.on_exit.into_iter().chain(st.on_enter) {
                            if fn_writes_g(ef as usize) {
                                return true;
                            }
                        }
                    }
                }
                false
            }
            IrInst::PoolAlloc { pool_addr, .. } | IrInst::PoolFree { pool_addr, .. } => {
                addr_writes_g(*pool_addr, 0)
            }
            IrInst::QueuePush { queue_addr, .. } | IrInst::QueuePop { queue_addr, .. } => {
                addr_writes_g(*queue_addr, 0)
            }
            IrInst::Call {
                func: callee, args, ..
            } => {
                fn_writes_g(*callee as usize)
                    || (fn_may_write_any_ptr
                        .get(*callee as usize)
                        .copied()
                        .unwrap_or(true)
                        && args
                            .iter()
                            .any(|&a| ptr_global_off.get(&a).is_some_and(|&(ag, _)| ag == g)))
            }
            IrInst::StateDispatch {
                machine_id, method, ..
            } => {
                if let Some(mdef) = machines.get(*machine_id as usize) {
                    for st in &mdef.states {
                        if let Some(&fid) = st.methods.get(method)
                            && fn_writes_g(fid as usize)
                        {
                            return true;
                        }
                    }
                }
                false
            }
            IrInst::ExternCall {
                extern_fn, args, ..
            } => {
                let is_no_cb = env
                    .extern_no_callback
                    .get(*extern_fn as usize)
                    .copied()
                    .unwrap_or(false);
                if is_no_cb && g_is_priv {
                    args.iter()
                        .any(|&a| ptr_global_off.get(&a).is_some_and(|&(ag, _)| ag == g))
                } else {
                    true
                }
            }
            IrInst::CallIndirect { .. } | IrInst::InlineAsm(_) => true,
            _ => false,
        }
    };

    let cfg = crate::cfg::Cfg::build(func);
    let mut loop_depth = vec![0usize; n_bbs];
    let mut bb_in_call_loop = vec![false; n_bbs];
    for lp in cfg.natural_loops() {
        let loop_has_call = lp.body.iter().any(|bid| {
            id_to_idx.get(bid).is_some_and(|&bi| {
                func.blocks[bi].insts.iter().any(|inst| {
                    matches!(
                        inst,
                        IrInst::Call { .. }
                            | IrInst::CallIndirect { .. }
                            | IrInst::ExternCall { .. }
                            | IrInst::InlineAsm(_)
                            | IrInst::StateDispatch { .. }
                            | IrInst::StateTransition { .. }
                    )
                })
            })
        });
        for &bid in &lp.body {
            if let Some(&bi) = id_to_idx.get(&bid) {
                loop_depth[bi] += 1;
                if loop_has_call {
                    bb_in_call_loop[bi] = true;
                }
            }
        }
    }

    let is_unmodified_to = |load_bb: usize,
                            load_ii: usize,
                            g: u32,
                            off: u16,
                            load_sz: u16,
                            targets: &[(usize, Option<usize>)]|
     -> bool {
        let load_bid = func.blocks[load_bb].id;
        let mut live_in = vec![false; n_bbs];
        let mut live_out = vec![false; n_bbs];
        let mut q: VecDeque<usize> = VecDeque::new();
        for &(tb, opt_ri) in targets {
            if !cfg.dominates(load_bid, func.blocks[tb].id) {
                return false;
            }
            match opt_ri {
                Some(_) => {
                    if tb != load_bb && !live_in[tb] {
                        live_in[tb] = true;
                        q.push_back(tb);
                    }
                }
                None => {
                    for &p in &preds[tb] {
                        live_out[p] = true;
                        if p != load_bb && !live_in[p] {
                            live_in[p] = true;
                            q.push_back(p);
                        }
                    }
                }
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

        for (bi, bb) in func.blocks.iter().enumerate() {
            if bi == load_bb {
                let end_i = if live_out[load_bb] {
                    bb.insts.len()
                } else {
                    targets
                        .iter()
                        .filter(|&&(tb, _)| tb == load_bb)
                        .filter_map(|&(_, ri)| ri)
                        .max()
                        .unwrap_or(0)
                };
                if end_i > load_ii + 1
                    && bb.insts[load_ii + 1..end_i]
                        .iter()
                        .any(|inst| inst_may_write_global(inst, g, off, load_sz))
                {
                    return false;
                }
            } else if live_out[bi] {
                if bb
                    .insts
                    .iter()
                    .any(|inst| inst_may_write_global(inst, g, off, load_sz))
                {
                    return false;
                }
            } else if live_in[bi] {
                let end_i = targets
                    .iter()
                    .filter(|&&(tb, _)| tb == bi)
                    .filter_map(|&(_, ri)| ri)
                    .max()
                    .unwrap_or(0);
                if bb.insts[..end_i]
                    .iter()
                    .any(|inst| inst_may_write_global(inst, g, off, load_sz))
                {
                    return false;
                }
            }
        }
        true
    };

    // Identify rematerializable slots:
    // 1. Full rematerialization when global `(g, off, sz)` is unmodified up to EVERY read.
    // 2. Prefix rematerialization + LCA sinking past early-return guards (#561): when a slow
    //    path call/write prevents full rematerialization, rematerialize reads whose paths from
    //    `load_bb` are unmodified (at `loop_depth <= loop_depth[load_bb]`) and sink the
    //    remaining `LoadPtr + StoreLocal` down to the dominator-tree LCA of remaining reads.
    let mut remat_slots: HashMap<SlotId, (u32, u16, IrType)> = HashMap::new();
    let mut partial_remat_reads: HashMap<(usize, usize), (u32, u16)> = HashMap::new();
    let mut sink_slot_stores: HashMap<SlotId, (usize, u32, u16, IrType)> = HashMap::new();
    let mut slot_keys: Vec<SlotId> = slot_writes.keys().copied().collect();
    slot_keys.sort_unstable();
    for slot in slot_keys {
        let writes = &slot_writes[&slot];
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
        let load_sz = scalar_type_size(load_ty, ptr_sz).max(1);
        let has_cross_bb_read = reads.iter().any(|&(rb, _)| rb != load_bb);
        if !has_cross_bb_read {
            continue;
        }

        let all_targets: Vec<(usize, Option<usize>)> =
            reads.iter().map(|&(rb, ri)| (rb, Some(ri))).collect();
        if reads
            .iter()
            .all(|&(rb, _)| loop_depth[rb] <= loop_depth[load_bb] || bb_in_call_loop[rb])
            && is_unmodified_to(load_bb, load_ii, g, off, load_sz, &all_targets)
        {
            remat_slots.insert(slot, (g, off, load_ty.clone()));
            continue;
        }

        // Prefix rematerialization + sinking past early-return guards (#561).
        let mut prefix_reads: Vec<(usize, usize)> = Vec::new();
        let mut remaining_reads: Vec<(usize, usize)> = Vec::new();
        for &(rb, ri) in reads {
            let valid_pos = rb != load_bb || ri > load_ii;
            if valid_pos
                && loop_depth[rb] <= loop_depth[load_bb]
                && is_unmodified_to(load_bb, load_ii, g, off, load_sz, &[(rb, Some(ri))])
            {
                prefix_reads.push((rb, ri));
            } else {
                remaining_reads.push((rb, ri));
            }
        }

        if remaining_reads.is_empty() {
            remat_slots.insert(slot, (g, off, load_ty.clone()));
            continue;
        }

        // Compute dominator-tree LCA of remaining reads to see if the entry `StoreLocal` can
        // sink out of `load_bb` (e.g. past an early-return guard chain into the slow path).
        let mut lca_bid = func.blocks[remaining_reads[0].0].id;
        for &(rb, _) in &remaining_reads[1..] {
            let r_bid = func.blocks[rb].id;
            while !cfg.dominates(lca_bid, r_bid) {
                let Some(parent) = cfg.idom(lca_bid) else {
                    break;
                };
                lca_bid = parent;
            }
        }
        // Walk up the dominator tree from `lca_bid` toward `load_bb` to find the deepest
        // dominating block strictly below `load_bb` where the global is still unmodified and
        // not inside a deeper loop (#561, #579). This sinks prologue snapshots past early-return
        // guards even when the remaining post-call reads sit in blocks dominated by `bb3` below
        // the modifying call (e.g. `hud_update_time`).
        // Check if `store_val` (the `LoadPtr` in `load_bb`) is still used by another instruction
        // or terminator in `load_bb` besides `StoreLocal(slot, store_val)`. If so, sinking the
        // `StoreLocal` into a block `sink_bi` that post-dominates `load_bb` (no early-return
        // bypass) would duplicate the `LoadPtr` on 100% of paths (#603).
        let val_used_elsewhere_in_load_bb = {
            let bb = &func.blocks[load_bb];
            let mut other_use = false;
            for (ii, inst) in bb.insts.iter().enumerate() {
                if ii == _store_ii {
                    continue;
                }
                if inst.uses_val(store_val) {
                    other_use = true;
                    break;
                }
            }
            if !other_use {
                match bb.term {
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                        if v == store_val =>
                    {
                        other_use = true;
                    }
                    _ => {}
                }
            }
            other_use
        };
        let sink_postdominates_load_bb = |sink_bi: usize| -> bool {
            let mut seen = vec![false; n_bbs];
            let mut q = VecDeque::new();
            seen[load_bb] = true;
            q.push_back(load_bb);
            while let Some(bi) = q.pop_front() {
                if bi == sink_bi {
                    continue;
                }
                let succs = cfg.succs(func.blocks[bi].id);
                if succs.is_empty() {
                    // Found a path to a function exit that bypasses `sink_bi`.
                    return false;
                }
                for &sbid in succs {
                    if let Some(&sbi) = id_to_idx.get(&sbid)
                        && !seen[sbi]
                    {
                        seen[sbi] = true;
                        q.push_back(sbi);
                    }
                }
            }
            true
        };

        let load_bid = func.blocks[load_bb].id;
        let mut cand_bid = lca_bid;
        let mut can_sink_store = None;
        while cand_bid != load_bid {
            if let Some(&sink_bi) = id_to_idx.get(&cand_bid)
                && sink_bi != load_bb
                && cfg.dominates(load_bid, cand_bid)
                && loop_depth[sink_bi] <= loop_depth[load_bb]
                && is_unmodified_to(load_bb, load_ii, g, off, load_sz, &[(sink_bi, None)])
                && !(val_used_elsewhere_in_load_bb && sink_postdominates_load_bb(sink_bi))
            {
                can_sink_store = Some(sink_bi);
                break;
            }
            let Some(parent) = cfg.idom(cand_bid) else {
                break;
            };
            if parent == cand_bid {
                break;
            }
            cand_bid = parent;
        }

        // Apply prefix rematerialization whenever it either allows sinking the prologue spill
        // out of `load_bb` or avoids reloading from a spill slot in an early-return guard.
        if !prefix_reads.is_empty() || can_sink_store.is_some() {
            for &(rb, ri) in &prefix_reads {
                partial_remat_reads.insert((rb, ri), (g, off));
            }
            if let Some(sink_bi) = can_sink_store {
                sink_slot_stores.insert(slot, (sink_bi, g, off, load_ty.clone()));
            }
        }
    }

    if remat_slots.is_empty() && partial_remat_reads.is_empty() && sink_slot_stores.is_empty() {
        return false;
    }

    let mut next_val = func.next_val;
    let mut alloc_val = || {
        let v = next_val;
        next_val += 1;
        v
    };

    let mut sunk_by_bb: HashMap<usize, Vec<(SlotId, u32, u16, IrType)>> = HashMap::new();
    let mut sink_keys: Vec<SlotId> = sink_slot_stores.keys().copied().collect();
    sink_keys.sort_unstable();
    for slot in sink_keys {
        let (sink_bi, g, off, ty) = sink_slot_stores[&slot].clone();
        sunk_by_bb
            .entry(sink_bi)
            .or_default()
            .push((slot, g, off, ty));
    }

    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let old = std::mem::take(&mut bb.insts);
        let mut new_insts = Vec::with_capacity(old.len() + 8);
        let mut sunk_inserted = false;
        let sunk_here = sunk_by_bb.remove(&bi);
        let emit_sunk = |out: &mut Vec<IrInst>,
                         items: &[(SlotId, u32, u16, IrType)],
                         alloc: &mut dyn FnMut() -> ValueId| {
            for (slot, g, off, ty) in items {
                let a0 = alloc();
                out.push(IrInst::AddrGlobal {
                    dst: a0,
                    global: *g,
                });
                let addr = if *off != 0 {
                    let a1 = alloc();
                    out.push(IrInst::FieldAddr {
                        dst: a1,
                        base: a0,
                        byte_offset: *off,
                    });
                    a1
                } else {
                    a0
                };
                let lv = alloc();
                out.push(IrInst::LoadPtr {
                    dst: lv,
                    addr,
                    ty: ty.clone(),
                    volatile: false,
                });
                out.push(IrInst::StoreLocal {
                    slot: *slot,
                    val: lv,
                    ty: ty.clone(),
                });
            }
        };
        for (ii, inst) in old.into_iter().enumerate() {
            if !sunk_inserted
                && !matches!(inst, IrInst::Phi { .. })
                && let Some(ref items) = sunk_here
            {
                emit_sunk(&mut new_insts, items, &mut alloc_val);
                sunk_inserted = true;
            }
            match inst {
                IrInst::StoreLocal { slot, .. }
                    if remat_slots.contains_key(&slot) || sink_slot_stores.contains_key(&slot) =>
                {
                    // Drop the entry spill store; original LoadPtr becomes dead for DCE.
                }
                IrInst::LoadLocal { dst, slot, ty }
                    if remat_slots.contains_key(&slot)
                        || partial_remat_reads.contains_key(&(bi, ii)) =>
                {
                    let (g, off) = if let Some(&(g, off, _)) = remat_slots.get(&slot) {
                        (g, off)
                    } else {
                        partial_remat_reads[&(bi, ii)]
                    };
                    let a0 = alloc_val();
                    new_insts.push(IrInst::AddrGlobal { dst: a0, global: g });
                    let addr = if off != 0 {
                        let a1 = alloc_val();
                        new_insts.push(IrInst::FieldAddr {
                            dst: a1,
                            base: a0,
                            byte_offset: off,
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
        if !sunk_inserted && let Some(ref items) = sunk_here {
            emit_sunk(&mut new_insts, items, &mut alloc_val);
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
            unroll_hints: Default::default(),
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
                    site_id: None,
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

    #[test]
    fn issue324_rematerializes_struct_field_written_at_exit_with_sibling_field_writes() {
        // Simulates `G_HUD` (struct with `force_all` at offset 0 and `prev_score` at offset 1)
        // plus a separate array global `G_TVRAM` written with dynamic index:
        // - bb0 loads `G_HUD.force_all` into local slot 0 (`force`) and branches
        // - bb1 writes `G_HUD.prev_score` (offset 1, disjoint!) and `G_TVRAM[i]` (different global!)
        //   then reads `force` again
        // - bb2 clears `G_HUD.force_all = 0` AFTER the last read of `force` and returns
        // Slot 0 must be rematerialized directly from `G_HUD + 0`!
        let mut prog = IrProgram::default();
        let mut g_hud = make_u8_global("G_HUD");
        g_hud.ty = IrType::Array {
            elem: Box::new(IrType::Int(IntType::U8)),
            len: 4,
        };
        prog.globals.push(g_hud);
        let mut g_tvram = make_u8_global("G_TVRAM");
        g_tvram.ty = IrType::Array {
            elem: Box::new(IrType::Int(IntType::U8)),
            len: 16,
        };
        prog.globals.push(g_tvram);

        let mut f = make_fn(0, "tvram_update", IrType::Int(IntType::U8));
        f.param_count = 1;
        f.locals.push(LocalSlot {
            id: 0,
            name: "idx".into(),
            ty: IrType::Int(IntType::U8),
            mutable: false,
        });
        f.locals.push(LocalSlot {
            id: 1,
            name: "force".into(),
            ty: IrType::Int(IntType::U8),
            mutable: false,
        });
        // bb0: load G_HUD.force_all (off 0) -> slot 1, branch to bb1
        f.blocks.push(BasicBlock {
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
                    slot: 1,
                    val: 1,
                    ty: IrType::Int(IntType::U8),
                },
            ],
            term: Terminator::Goto(1),
        });
        // bb1: write G_HUD+1 (sibling field) and G_TVRAM[idx] (dynamic other global), then read slot 1
        f.blocks.push(BasicBlock {
            id: 1,
            insts: vec![
                IrInst::AddrGlobal { dst: 2, global: 0 },
                IrInst::FieldAddr {
                    dst: 3,
                    base: 2,
                    byte_offset: 1,
                },
                IrInst::ConstInt {
                    dst: 4,
                    val: 7,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::StorePtr {
                    addr: 3,
                    val: 4,
                    ty: IrType::Int(IntType::U8),
                    volatile: false,
                },
                IrInst::AddrGlobal { dst: 5, global: 1 },
                IrInst::LoadLocal {
                    dst: 6,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::IndexAddr {
                    dst: 7,
                    base: 5,
                    index: 6,
                    elem_size: 1,
                    len: 16,
                    site_id: 0,
                },
                IrInst::StorePtr {
                    addr: 7,
                    val: 4,
                    ty: IrType::Int(IntType::U8),
                    volatile: false,
                },
                IrInst::LoadLocal {
                    dst: 8,
                    slot: 1,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::StoreLocal {
                    slot: 0,
                    val: 8,
                    ty: IrType::Int(IntType::U8),
                },
            ],
            term: Terminator::Goto(2),
        });
        // bb2: clear G_HUD.force_all (off 0) = 0 AFTER last read of slot 1, then return
        f.blocks.push(BasicBlock {
            id: 2,
            insts: vec![
                IrInst::AddrGlobal { dst: 9, global: 0 },
                IrInst::ConstInt {
                    dst: 10,
                    val: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::StorePtr {
                    addr: 9,
                    val: 10,
                    ty: IrType::Int(IntType::U8),
                    volatile: false,
                },
                IrInst::LoadLocal {
                    dst: 11,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                },
            ],
            term: Terminator::Return(Some(11)),
        });
        f.next_val = 12;
        prog.functions.push(f);

        let changed = rematerialize_unmodified_global_locals(&mut prog);
        assert!(
            changed,
            "issue #324: G_HUD.force_all should be rematerialized despite sibling-field write, other-global dynamic write, and trailing clear at exit"
        );
        let has_slot1_store = prog.functions[0].blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: 1, .. }))
        });
        assert!(
            !has_slot1_store,
            "issue #324: entry spill store into slot 1 should be eliminated"
        );
    }

    #[test]
    fn issue340_rematerializes_private_global_across_no_callback_extern_call() {
        let mut prog = IrProgram::default();
        prog.globals.push(make_u8_global("G_HUD_PRIV"));
        prog.externs.push(crate::IrExternFn {
            name: "_gfx_draw_gauge".into(),
            params: Vec::new(),
            ret: None,
            clobbers: None,
            requires_di: false,
            requires_banks: Vec::new(),
            fixed_addr: None,
            no_callback: true,
            owner_state: None,
            wcet_tstates: None,
            stack_bytes: None,
            max_iters: None,
            loop_bounds: HashMap::new(),
        });

        let mut f = make_fn(0, "tvram_update", IrType::Int(IntType::U8));
        f.locals.push(LocalSlot {
            id: 0,
            name: "force".into(),
            ty: IrType::Int(IntType::U8),
            mutable: false,
        });
        f.blocks.push(BasicBlock {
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
            ],
            term: Terminator::Goto(1),
        });
        f.blocks.push(BasicBlock {
            id: 1,
            insts: vec![
                IrInst::ExternCall {
                    dst: None,
                    extern_fn: 0,
                    args: Vec::new(),
                },
                IrInst::LoadLocal {
                    dst: 2,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                },
            ],
            term: Terminator::Return(Some(2)),
        });
        f.next_val = 3;
        prog.functions.push(f);

        assert!(
            rematerialize_unmodified_global_locals(&mut prog),
            "issue #340: private internal global should rematerialize across #[no_callback] extern call"
        );
    }

    #[test]
    fn issue347_rematerializes_non_escaping_global_across_callee_ptr_store() {
        let mut prog = IrProgram::default();
        prog.globals.push(make_u8_global("G_HUD"));

        // Callee 0: writes through a pointer parameter (like `put_str` / `tvram_flush`).
        let mut callee = make_fn(0, "put_str", IrType::Unit);
        callee.param_count = 1;
        callee.locals.push(LocalSlot {
            id: 0,
            name: "dst".into(),
            ty: IrType::Ref {
                inner: Box::new(IrType::Int(IntType::U8)),
                mutable: true,
            },
            mutable: false,
        });
        callee.blocks.push(BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: IrType::Ref {
                        inner: Box::new(IrType::Int(IntType::U8)),
                        mutable: true,
                    },
                },
                IrInst::ConstInt {
                    dst: 1,
                    val: 0x41,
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
        callee.next_val = 2;
        prog.functions.push(callee);

        // Caller 1: loads non-escaping G_HUD, calls put_str with a local buffer, then reloads slot.
        let mut caller = make_fn(1, "tvram_update", IrType::Int(IntType::U8));
        caller.locals.push(LocalSlot {
            id: 0,
            name: "force".into(),
            ty: IrType::Int(IntType::U8),
            mutable: false,
        });
        caller.locals.push(LocalSlot {
            id: 1,
            name: "buf".into(),
            ty: IrType::Int(IntType::U8),
            mutable: true,
        });
        caller.blocks.push(BasicBlock {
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
            ],
            term: Terminator::Goto(1),
        });
        caller.blocks.push(BasicBlock {
            id: 1,
            insts: vec![
                IrInst::AddrLocal { dst: 2, slot: 1 },
                IrInst::Call {
                    dst: None,
                    func: 0,
                    args: vec![2],
                    site_id: None,
                },
                IrInst::LoadLocal {
                    dst: 3,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                },
            ],
            term: Terminator::Return(Some(3)),
        });
        caller.next_val = 4;
        prog.functions.push(caller);

        assert!(
            rematerialize_unmodified_global_locals(&mut prog),
            "issue #347: non-escaping global should rematerialize across callee unknown-pointer store"
        );
    }

    #[test]
    fn issue406_rematerializes_fixed_addr_global_across_pure_callee_ptr_store() {
        let mut prog = IrProgram::default();
        let mut g_time = make_u8_global("G_TIME");
        g_time.fixed_addr = Some(0xEC8C);
        prog.globals.push(g_time);

        // Pure Aun callee writing through a pointer param (e.g. hud_put_2d writing to TVRAM).
        let mut callee = make_fn(0, "hud_put_2d", IrType::Unit);
        callee.param_count = 1;
        callee.locals.push(LocalSlot {
            id: 0,
            name: "dst".into(),
            ty: IrType::Ref {
                inner: Box::new(IrType::Int(IntType::U8)),
                mutable: true,
            },
            mutable: false,
        });
        callee.blocks.push(BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: IrType::Ref {
                        inner: Box::new(IrType::Int(IntType::U8)),
                        mutable: true,
                    },
                },
                IrInst::ConstInt {
                    dst: 1,
                    val: 0x30,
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
        callee.next_val = 2;
        prog.functions.push(callee);

        let mut caller = make_fn(1, "hud_update_time", IrType::Int(IntType::U8));
        caller.locals.push(LocalSlot {
            id: 0,
            name: "t".into(),
            ty: IrType::Int(IntType::U8),
            mutable: false,
        });
        caller.locals.push(LocalSlot {
            id: 1,
            name: "buf".into(),
            ty: IrType::Int(IntType::U8),
            mutable: true,
        });
        caller.blocks.push(BasicBlock {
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
            ],
            term: Terminator::Goto(1),
        });
        caller.blocks.push(BasicBlock {
            id: 1,
            insts: vec![
                IrInst::AddrLocal { dst: 2, slot: 1 },
                IrInst::Call {
                    dst: None,
                    func: 0,
                    args: vec![2],
                    site_id: None,
                },
                IrInst::LoadLocal {
                    dst: 3,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                },
            ],
            term: Terminator::Return(Some(3)),
        });
        caller.next_val = 4;
        prog.functions.push(caller);

        assert!(
            rematerialize_unmodified_global_locals(&mut prog),
            "issue #406: non-escaping fixed-addr global should rematerialize across pure callee ptr store"
        );
    }

    #[test]
    fn issue579_sinks_snapshot_store_to_dominator_above_post_call_read_lca() {
        // Reproduces #579 (`hud_update_time`):
        // - bb0 loads global 0 -> slot 1 (`tl`), branches on `force` (slot 0) to bb3 or bb1.
        // - bb1 reads slot 1 (`tl`), branches to bb3 or bb2 (early return).
        // - bb3 calls `clobber_g0` (which writes global 0) and branches to bb4 / bb5.
        // - bb4 (dominated by bb3, below the modifying call) reads slot 1 (`tl`).
        // The LCA of remaining reads is bb4 (modified on path from bb0 via bb3), so the pass
        // must walk up the dominator tree to bb3 and sink `LoadPtr + StoreLocal(slot 1)` there!
        let mut prog = IrProgram::default();
        prog.globals.push(make_u8_global("G_TIME"));

        let mut clobber = make_fn(0, "clobber_g0", IrType::Unit);
        clobber.blocks.push(BasicBlock {
            id: 0,
            insts: vec![
                IrInst::AddrGlobal { dst: 0, global: 0 },
                IrInst::ConstInt {
                    dst: 1,
                    val: 99,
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
        clobber.next_val = 2;
        prog.functions.push(clobber);

        let mut f = make_fn(1, "hud_update_time", IrType::Int(IntType::U8));
        f.param_count = 1;
        f.locals.push(LocalSlot {
            id: 0,
            name: "force".into(),
            ty: IrType::Int(IntType::U8),
            mutable: false,
        });
        f.locals.push(LocalSlot {
            id: 1,
            name: "tl".into(),
            ty: IrType::Int(IntType::U8),
            mutable: false,
        });
        // bb0: load G_TIME -> slot 1; if force != 0 -> bb3 else bb1
        f.blocks.push(BasicBlock {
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
                    slot: 1,
                    val: 1,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::LoadLocal {
                    dst: 2,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::ConstInt {
                    dst: 3,
                    val: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::BinOp {
                    dst: 4,
                    op: IrBinOp::Ne,
                    ty: IrType::Bool,
                    lhs: 2,
                    rhs: 3,
                    mode: ArithMode::Wrapping,
                    site_id: 0,
                },
            ],
            term: Terminator::Branch {
                cond: 4,
                then_bb: 3,
                else_bb: 1,
            },
        });
        // bb1: guard reads slot 1; if != 0 -> bb3 else bb2 (early return)
        f.blocks.push(BasicBlock {
            id: 1,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 5,
                    slot: 1,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::BinOp {
                    dst: 6,
                    op: IrBinOp::Ne,
                    ty: IrType::Bool,
                    lhs: 5,
                    rhs: 3,
                    mode: ArithMode::Wrapping,
                    site_id: 0,
                },
            ],
            term: Terminator::Branch {
                cond: 6,
                then_bb: 3,
                else_bb: 2,
            },
        });
        // bb2: early return
        f.blocks.push(BasicBlock {
            id: 2,
            insts: vec![],
            term: Terminator::Return(Some(3)),
        });
        // bb3: calls clobber_g0, then branches to bb4
        f.blocks.push(BasicBlock {
            id: 3,
            insts: vec![IrInst::Call {
                dst: None,
                func: 0,
                args: vec![],
                site_id: None,
            }],
            term: Terminator::Goto(4),
        });
        // bb4: post-call read of slot 1 (LCA = bb4, below clobber_g0 in bb3!)
        f.blocks.push(BasicBlock {
            id: 4,
            insts: vec![IrInst::LoadLocal {
                dst: 7,
                slot: 1,
                ty: IrType::Int(IntType::U8),
            }],
            term: Terminator::Return(Some(7)),
        });
        f.next_val = 8;
        prog.functions.push(f);

        assert!(rematerialize_unmodified_global_locals(&mut prog));
        let func = &prog.functions[1];
        let bb0_has_store = func.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot: 1, .. }));
        let bb3_has_store_before_call = {
            let store_pos = func.blocks[3]
                .insts
                .iter()
                .position(|i| matches!(i, IrInst::StoreLocal { slot: 1, .. }));
            let call_pos = func.blocks[3]
                .insts
                .iter()
                .position(|i| matches!(i, IrInst::Call { .. }));
            matches!((store_pos, call_pos), (Some(s), Some(c)) if s < c)
        };
        assert!(
            !bb0_has_store,
            "issue #579: bb0 must not eagerly spill slot 1 before early-return guard"
        );
        assert!(
            bb3_has_store_before_call,
            "issue #579: snapshot store of slot 1 must sink into bb3 before modifying call"
        );
    }

    #[test]
    fn issue603_does_not_sink_snapshot_to_postdominator_when_load_still_used_in_entry() {
        // Reproduces #603 Example 1 (`render_vfx`):
        // - bb0 loads global 0 -> val 1, stores val 1 to slot 0, and ALSO uses val 1 in bb0
        //   (`val 1 & 1` branching to bb1 or bb2).
        // - bb1 jumps to bb2; bb2 post-dominates bb0 (no early-return bypass!), calls clobber_g0,
        //   then reads slot 0 in bb3.
        // Sinking StoreLocal(slot 0) into bb2 would duplicate LoadPtr(global 0) on 100% of paths.
        let mut prog = IrProgram::default();
        prog.globals.push(make_u8_global("G_TICK"));

        let mut clobber = make_fn(0, "clobber_g0", IrType::Unit);
        clobber.blocks.push(BasicBlock {
            id: 0,
            insts: vec![
                IrInst::AddrGlobal { dst: 0, global: 0 },
                IrInst::ConstInt {
                    dst: 1,
                    val: 0,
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
        clobber.next_val = 2;
        prog.functions.push(clobber);

        let mut f = make_fn(1, "render_vfx", IrType::Int(IntType::U8));
        f.locals.push(LocalSlot {
            id: 0,
            name: "tick".into(),
            ty: IrType::Int(IntType::U8),
            mutable: false,
        });
        f.blocks.push(BasicBlock {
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
                IrInst::ConstInt {
                    dst: 2,
                    val: 1,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::BinOp {
                    dst: 3,
                    op: IrBinOp::BitAnd,
                    lhs: 1,
                    rhs: 2,
                    ty: IrType::Int(IntType::U8),
                    mode: ArithMode::Wrapping,
                    site_id: 0,
                },
                IrInst::ConstInt {
                    dst: 4,
                    val: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::BinOp {
                    dst: 5,
                    op: IrBinOp::Ne,
                    lhs: 3,
                    rhs: 4,
                    ty: IrType::Bool,
                    mode: ArithMode::Wrapping,
                    site_id: 0,
                },
            ],
            term: Terminator::Branch {
                cond: 5,
                then_bb: 1,
                else_bb: 2,
            },
        });
        f.blocks.push(BasicBlock {
            id: 1,
            insts: vec![],
            term: Terminator::Goto(2),
        });
        f.blocks.push(BasicBlock {
            id: 2,
            insts: vec![IrInst::Call {
                dst: None,
                func: 0,
                args: vec![],
                site_id: None,
            }],
            term: Terminator::Goto(3),
        });
        f.blocks.push(BasicBlock {
            id: 3,
            insts: vec![IrInst::LoadLocal {
                dst: 6,
                slot: 0,
                ty: IrType::Int(IntType::U8),
            }],
            term: Terminator::Return(Some(6)),
        });
        f.next_val = 7;
        prog.functions.push(f);

        assert!(!rematerialize_unmodified_global_locals(&mut prog));
        let func = &prog.functions[1];
        assert!(
            func.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: 0, .. })),
            "issue #603: StoreLocal must remain in bb0 instead of duplicating LoadPtr in post-dominator bb2"
        );
        assert!(
            !func.blocks[2]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::LoadPtr { .. })),
            "issue #603: bb2 must not get a duplicate LoadPtr"
        );
    }

    #[test]
    fn issue951_skips_full_remat_into_call_free_loop() {
        let mut prog = IrProgram::default();
        prog.globals.push(make_u8_global("G_N"));
        let u8t = IrType::Int(IntType::U8);
        let mut f = make_fn(0, "leaf_loop", u8t.clone());
        f.locals.push(LocalSlot {
            id: 0,
            name: "n".into(),
            ty: u8t.clone(),
            mutable: false,
        });
        f.locals.push(LocalSlot {
            id: 1,
            name: "i".into(),
            ty: u8t.clone(),
            mutable: true,
        });
        f.blocks.push(BasicBlock {
            id: 0,
            insts: vec![
                IrInst::AddrGlobal { dst: 0, global: 0 },
                IrInst::LoadPtr {
                    dst: 1,
                    addr: 0,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::StoreLocal {
                    slot: 0,
                    val: 1,
                    ty: u8t.clone(),
                },
                IrInst::ConstInt {
                    dst: 2,
                    ty: u8t.clone(),
                    val: 0,
                },
                IrInst::StoreLocal {
                    slot: 1,
                    val: 2,
                    ty: u8t.clone(),
                },
            ],
            term: Terminator::Goto(1),
        });
        f.blocks.push(BasicBlock {
            id: 1,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 3,
                    slot: 1,
                    ty: u8t.clone(),
                },
                IrInst::LoadLocal {
                    dst: 4,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::BinOp {
                    dst: 5,
                    op: IrBinOp::Lt,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 3,
                    rhs: 4,
                    site_id: 0,
                },
            ],
            term: Terminator::Branch {
                cond: 5,
                then_bb: 2,
                else_bb: 3,
            },
        });
        f.blocks.push(BasicBlock {
            id: 2,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 6,
                    slot: 1,
                    ty: u8t.clone(),
                },
                IrInst::ConstInt {
                    dst: 7,
                    ty: u8t.clone(),
                    val: 1,
                },
                IrInst::BinOp {
                    dst: 8,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 6,
                    rhs: 7,
                    site_id: 0,
                },
                IrInst::StoreLocal {
                    slot: 1,
                    val: 8,
                    ty: u8t.clone(),
                },
            ],
            term: Terminator::Goto(1),
        });
        f.blocks.push(BasicBlock {
            id: 3,
            insts: vec![IrInst::LoadLocal {
                dst: 9,
                slot: 1,
                ty: u8t,
            }],
            term: Terminator::Return(Some(9)),
        });
        f.next_val = 10;
        prog.functions.push(f);

        assert!(!rematerialize_unmodified_global_locals(&mut prog));
        assert!(
            !prog.functions[0].blocks[1]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::LoadPtr { .. })),
            "issue #951: call-free loop header must not receive a rematerialized global LoadPtr"
        );
    }
}
