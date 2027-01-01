//! Whole-program summary of the globals that each function may write.

use crate::{IrInst, IrProgram, IrType, Terminator, ValueId};
use std::collections::{HashMap, HashSet};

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

pub(super) fn scalar_type_size(ty: &IrType, ptr_sz: u16) -> u16 {
    match ty {
        IrType::Bool | IrType::Enum { .. } | IrType::Handle(_) => 1,
        IrType::Int(it) => it.byte_size(),
        IrType::Fixed { base, .. } => base.byte_size(),
        IrType::Ref { .. } | IrType::VolatileRef { .. } | IrType::FnPtr(_) => ptr_sz,
        _ => 0,
    }
}

/// What every function may write, and which globals a pointer may reach.
pub(super) struct GlobalEffects {
    pub(super) global_is_volatile: Vec<bool>,
    global_is_mutable: Vec<bool>,
    global_is_private: Vec<bool>,
    global_addr_escapes: Vec<bool>,
    extern_no_callback: Vec<bool>,
    pub(super) ptr_sz: u16,
    machines: Vec<crate::MachineDef>,
    fn_may_write: Vec<HashMap<u32, GlobalWriteRange>>,
    fn_may_write_any_all: Vec<bool>,
    fn_may_write_any_ptr: Vec<bool>,
    fn_may_write_any_public: Vec<bool>,
}

impl GlobalEffects {
    pub(super) fn compute(program: &IrProgram) -> Self {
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
        Self {
            global_is_volatile,
            global_is_mutable,
            global_is_private,
            global_addr_escapes,
            extern_no_callback,
            ptr_sz,
            machines: program.machines.clone(),
            fn_may_write,
            fn_may_write_any_all,
            fn_may_write_any_ptr,
            fn_may_write_any_public,
        }
    }
}

/// What the pointers of one function are known to refer to.
pub(super) struct WriteQuery<'a> {
    pub(super) effects: &'a GlobalEffects,
    /// Pointers into a global, with the byte offset if it is constant.
    pub(super) ptr_global_off: &'a HashMap<ValueId, (u32, Option<u16>)>,
    pub(super) local_ptr: &'a HashSet<ValueId>,
    pub(super) fn_has_ptr_param: bool,
}

impl WriteQuery<'_> {
    /// Whether `inst` may modify the bytes `[off..off + load_sz)` of global `g` (#324, #340).
    pub(super) fn may_write(&self, inst: &IrInst, g: u32, off: u16, load_sz: u16) -> bool {
        let Self {
            effects: env,
            ptr_global_off,
            local_ptr,
            fn_has_ptr_param,
        } = *self;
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
            let writes_all = env.fn_may_write_any_all.get(fi).copied().unwrap_or(true);
            let writes_ptr = g_escapes && env.fn_may_write_any_ptr.get(fi).copied().unwrap_or(true);
            let writes_pub =
                !g_is_priv && env.fn_may_write_any_public.get(fi).copied().unwrap_or(true);
            writes_all
                || writes_ptr
                || writes_pub
                || env
                    .fn_may_write
                    .get(fi)
                    .and_then(|m| m.get(&g))
                    .is_some_and(|r| r.overlaps(off, load_sz))
        };
        match inst {
            IrInst::StorePtr { addr, ty, .. } => {
                addr_writes_g(*addr, scalar_type_size(ty, env.ptr_sz))
            }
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
                if let Some(mdef) = env.machines.get(*machine_id as usize) {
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
                    || (env
                        .fn_may_write_any_ptr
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
                if let Some(mdef) = env.machines.get(*machine_id as usize) {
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
    }
}
