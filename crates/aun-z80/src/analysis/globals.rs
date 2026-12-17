use super::*;
use crate::regalloc::{self, RegLoc, RegMask};
use aun_ir::*;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ConstAddrSrc {
    Global(u32),
    Local(SlotId),
}

pub(super) fn globals_disjoint(program: &IrProgram, g1: u32, g2: u32) -> bool {
    if g1 == g2 {
        return false;
    }
    let d1 = &program.globals[g1 as usize];
    let d2 = &program.globals[g2 as usize];
    if let (Some(a1), Some(a2)) = (d1.fixed_addr, d2.fixed_addr) {
        let s1 = program.type_size(&d1.ty);
        let s2 = program.type_size(&d2.ty);
        let e1 = a1 + u32::from(s1);
        let e2 = a2 + u32::from(s2);
        return e1 <= a2 || e2 <= a1;
    }
    // Two non-overlapping globals (at least one Uchiguri-allocated) are disjoint.
    true
}

pub(super) fn collect_global_bases(f: &IrFunction) -> HashMap<ValueId, u32> {
    let mut bases: HashMap<ValueId, u32> = HashMap::new();
    for b in &f.blocks {
        for inst in &b.insts {
            if let IrInst::AddrGlobal { dst, global } = inst {
                bases.insert(*dst, *global);
            }
        }
    }
    loop {
        let mut ch = false;
        for b in &f.blocks {
            for inst in &b.insts {
                match inst {
                    IrInst::FieldAddr { dst, base, .. } | IrInst::IndexAddr { dst, base, .. } => {
                        if !bases.contains_key(dst)
                            && let Some(&g) = bases.get(base)
                        {
                            bases.insert(*dst, g);
                            ch = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !ch {
            break;
        }
    }
    bases
}

pub(super) fn collect_local_addrs(f: &IrFunction) -> HashSet<ValueId> {
    let mut locals: HashSet<ValueId> = HashSet::new();
    for b in &f.blocks {
        for inst in &b.insts {
            if let IrInst::AddrLocal { dst, .. } = inst {
                locals.insert(*dst);
            }
        }
    }
    loop {
        let mut ch = false;
        for b in &f.blocks {
            for inst in &b.insts {
                match inst {
                    IrInst::FieldAddr { dst, base, .. } | IrInst::IndexAddr { dst, base, .. } => {
                        if !locals.contains(dst) && locals.contains(base) {
                            locals.insert(*dst);
                            ch = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !ch {
            break;
        }
    }
    locals
}

/// Pointer provenance for alias analysis (#469):
/// - `Local`: points into a function-local stack/Uchiguri slot (disjoint from all globals)
/// - `Global { gid, off }`: points into global `gid`; `off == Some(byte_off)` when derived
///   solely via constant `FieldAddr` / const-index `IndexAddr` from `AddrGlobal(gid)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum PtrBase {
    Local,
    Global { gid: u32, off: Option<u16> },
}

fn collect_ptr_bases(
    program: &IrProgram,
    f: &IrFunction,
    param_origins: &[Option<PtrBase>],
) -> HashMap<ValueId, PtrBase> {
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut modified_params: HashSet<SlotId> = HashSet::new();
    for b in &f.blocks {
        for inst in &b.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::StoreLocal { slot, .. } | IrInst::AddrLocal { slot, .. }
                    if (*slot as usize) < f.param_count =>
                {
                    modified_params.insert(*slot);
                }
                _ => {}
            }
        }
    }

    let mut bases: HashMap<ValueId, PtrBase> = HashMap::new();
    for b in &f.blocks {
        for inst in &b.insts {
            match inst {
                IrInst::AddrGlobal { dst, global } => {
                    bases.insert(
                        *dst,
                        PtrBase::Global {
                            gid: *global,
                            off: Some(0),
                        },
                    );
                }
                IrInst::AddrLocal { dst, .. } => {
                    bases.insert(*dst, PtrBase::Local);
                }
                IrInst::LoadLocal { dst, slot, .. }
                    if (*slot as usize) < f.param_count && !modified_params.contains(slot) =>
                {
                    if let Some(origin) = param_origins.get(*slot as usize).copied().flatten() {
                        bases.insert(*dst, origin);
                    }
                }
                _ => {}
            }
        }
    }

    let mut local_ptr_bases: HashMap<SlotId, Option<PtrBase>> = HashMap::new();
    loop {
        let mut ch = false;
        for b in &f.blocks {
            for inst in &b.insts {
                match inst {
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        if !bases.contains_key(dst)
                            && let Some(&pb) = bases.get(base)
                        {
                            let next = match pb {
                                PtrBase::Local => PtrBase::Local,
                                PtrBase::Global { gid, off } => PtrBase::Global {
                                    gid,
                                    off: off.and_then(|o| o.checked_add(*byte_offset)),
                                },
                            };
                            bases.insert(*dst, next);
                            ch = true;
                        }
                    }
                    IrInst::IndexAddr {
                        dst,
                        base,
                        index,
                        elem_size,
                        ..
                    } => {
                        if !bases.contains_key(dst)
                            && let Some(&pb) = bases.get(base)
                        {
                            let next = match pb {
                                PtrBase::Local => PtrBase::Local,
                                PtrBase::Global { gid, off } => {
                                    let next_off = off.and_then(|o| {
                                        let &c = const_ints.get(index)?;
                                        let delta = u16::try_from(c)
                                            .ok()
                                            .and_then(|idx| idx.checked_mul(*elem_size))?;
                                        o.checked_add(delta)
                                    });
                                    PtrBase::Global { gid, off: next_off }
                                }
                            };
                            bases.insert(*dst, next);
                            ch = true;
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add | IrBinOp::Sub,
                        lhs,
                        rhs,
                        ..
                    } => {
                        if !bases.contains_key(dst)
                            && let Some(&pb) = bases.get(lhs).or_else(|| bases.get(rhs))
                        {
                            let next = match pb {
                                PtrBase::Local => PtrBase::Local,
                                PtrBase::Global { gid, .. } => PtrBase::Global { gid, off: None },
                            };
                            bases.insert(*dst, next);
                            ch = true;
                        }
                    }
                    IrInst::Cast {
                        dst,
                        from_ty,
                        to_ty,
                        val,
                    } => {
                        if !bases.contains_key(dst)
                            && program.type_size(from_ty) == 2
                            && program.type_size(to_ty) == 2
                            && let Some(&pb) = bases.get(val)
                        {
                            bases.insert(*dst, pb);
                            ch = true;
                        }
                    }
                    IrInst::Select {
                        dst,
                        true_val,
                        false_val,
                        ..
                    } => {
                        if !bases.contains_key(dst)
                            && let (Some(&pb1), Some(&pb2)) =
                                (bases.get(true_val), bases.get(false_val))
                        {
                            let merged = match (pb1, pb2) {
                                (PtrBase::Local, PtrBase::Local) => Some(PtrBase::Local),
                                (
                                    PtrBase::Global { gid: g1, off: o1 },
                                    PtrBase::Global { gid: g2, off: o2 },
                                ) if g1 == g2 => Some(PtrBase::Global {
                                    gid: g1,
                                    off: if o1 == o2 { o1 } else { None },
                                }),
                                _ => None,
                            };
                            if let Some(pb) = merged {
                                bases.insert(*dst, pb);
                                ch = true;
                            }
                        }
                    }
                    IrInst::StoreLocal { slot, val, .. } => {
                        if (*slot as usize) >= f.param_count
                            && let Some(&pb) = bases.get(val)
                        {
                            let entry = local_ptr_bases.entry(*slot).or_insert(Some(pb));
                            if let Some(prev) = *entry
                                && prev != pb
                            {
                                *entry = match (prev, pb) {
                                    (
                                        PtrBase::Global { gid: g1, .. },
                                        PtrBase::Global { gid: g2, .. },
                                    ) if g1 == g2 => Some(PtrBase::Global { gid: g1, off: None }),
                                    _ => None,
                                };
                            }
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if (*slot as usize) >= f.param_count
                            && !bases.contains_key(dst)
                            && let Some(Some(pb)) = local_ptr_bases.get(slot).copied()
                        {
                            bases.insert(*dst, pb);
                            ch = true;
                        }
                    }
                    IrInst::Phi { dst, incoming, .. } => {
                        if !bases.contains_key(dst) && !incoming.is_empty() {
                            let mut merged: Option<PtrBase> = None;
                            let mut ok = true;
                            for &(_, v) in incoming {
                                let Some(&pb) = bases.get(&v) else {
                                    ok = false;
                                    break;
                                };
                                merged = match (merged, pb) {
                                    (None, b) => Some(b),
                                    (Some(PtrBase::Local), PtrBase::Local) => Some(PtrBase::Local),
                                    (
                                        Some(PtrBase::Global { gid: g1, off: o1 }),
                                        PtrBase::Global { gid: g2, off: o2 },
                                    ) if g1 == g2 => Some(PtrBase::Global {
                                        gid: g1,
                                        off: if o1 == o2 { o1 } else { None },
                                    }),
                                    _ => {
                                        ok = false;
                                        break;
                                    }
                                };
                            }
                            if ok && let Some(pb) = merged {
                                bases.insert(*dst, pb);
                                ch = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !ch {
            break;
        }
    }
    bases
}

fn write_addr_may_alias(
    program: &IrProgram,
    ptr_bases: &HashMap<ValueId, PtrBase>,
    addr: ValueId,
    write_sz: Option<u16>,
    target_gid: u32,
    target_range: Option<(u16, u16)>,
) -> bool {
    let Some(&pb) = ptr_bases.get(&addr) else {
        return true;
    };
    match pb {
        PtrBase::Local => false,
        PtrBase::Global { gid: wg, off: woff } => {
            if globals_disjoint(program, wg, target_gid) {
                return false;
            }
            if wg == target_gid
                && let Some((t_off, t_sz)) = target_range
                && let Some(w_off) = woff
                && let Some(w_sz) = write_sz
            {
                let t_end = u32::from(t_off) + u32::from(t_sz);
                let w_end = u32::from(w_off) + u32::from(w_sz);
                if w_end <= u32::from(t_off) || t_end <= u32::from(w_off) {
                    return false;
                }
            }
            true
        }
    }
}

fn inst_write_target(program: &IrProgram, inst: &IrInst) -> Option<(ValueId, Option<u16>)> {
    match inst {
        IrInst::StorePtr { addr, ty, .. } => Some((*addr, Some(program.type_size(ty)))),
        IrInst::MemSet { dst_addr, len, .. } | IrInst::MemCopy { dst_addr, len, .. } => {
            Some((*dst_addr, Some(*len)))
        }
        IrInst::MemFill {
            dst_addr,
            elem_size,
            count,
        } => Some((*dst_addr, elem_size.checked_mul(*count))),
        IrInst::BcdFromInt { out, .. }
        | IrInst::BcdRight { out, .. }
        | IrInst::BcdChain { out, .. }
        | IrInst::BcdChainConst { out, .. } => Some((*out, None)),
        IrInst::PoolAlloc { pool_addr, .. } | IrInst::PoolFree { pool_addr, .. } => {
            Some((*pool_addr, None))
        }
        IrInst::QueuePush { queue_addr, .. } | IrInst::QueuePop { queue_addr, .. } => {
            Some((*queue_addr, None))
        }
        _ => None,
    }
}

pub(super) fn callee_may_write_global(
    program: &IrProgram,
    start_cid: u32,
    target_gid: u32,
) -> bool {
    callee_may_write_global_range(program, start_cid, &[], target_gid, None)
}

fn global_escapes_to_extern(program: &IrProgram, target_gid: u32) -> bool {
    let gdef = &program.globals[target_gid as usize];
    if gdef.is_extern
        || gdef.is_pub
        || gdef.export_name.is_some()
        || gdef.export_asm_layout.is_some()
        || gdef.fixed_addr.is_some()
    {
        return true;
    }
    for f in &program.functions {
        let g_bases = collect_global_bases(f);
        let refers_target = |v: ValueId| g_bases.get(&v) == Some(&target_gid);
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::ExternCall { args, .. } => {
                        if args.iter().any(|&a| refers_target(a)) {
                            return true;
                        }
                    }
                    IrInst::CallIndirect { args, .. } => {
                        if args.iter().any(|(a, _)| refers_target(*a)) {
                            return true;
                        }
                    }
                    IrInst::InlineAsm { inputs, .. } => {
                        if inputs.iter().any(|(_, v, _)| refers_target(*v)) {
                            return true;
                        }
                    }
                    IrInst::StorePtr { val, .. } => {
                        if refers_target(*val) {
                            return true;
                        }
                    }
                    IrInst::Cast { val, .. } => {
                        if refers_target(*val) {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

fn extern_call_may_write_global(
    program: &IrProgram,
    extern_fn: u32,
    args: &[ValueId],
    ptr_bases: &HashMap<ValueId, PtrBase>,
    target_gid: u32,
) -> bool {
    let gdef = &program.globals[target_gid as usize];
    if !gdef.mutable {
        return false;
    }
    if gdef.volatile || gdef.owned_by_irq.is_some() {
        return true;
    }
    let is_no_cb = program
        .externs
        .get(extern_fn as usize)
        .is_some_and(|e| e.no_callback);
    if !is_no_cb {
        return true;
    }
    if global_escapes_to_extern(program, target_gid) {
        return true;
    }
    args.iter().any(|a| {
        matches!(
            ptr_bases.get(a),
            Some(PtrBase::Global { gid, .. }) if *gid == target_gid
        )
    })
}

fn callee_may_write_global_range(
    program: &IrProgram,
    start_cid: u32,
    start_param_origins: &[Option<PtrBase>],
    target_gid: u32,
    target_range: Option<(u16, u16)>,
) -> bool {
    let gdef = &program.globals[target_gid as usize];
    if gdef.volatile || gdef.owned_by_irq.is_some() {
        return true;
    }
    let mut visited: HashSet<(u32, Vec<Option<PtrBase>>)> = HashSet::new();
    let mut stack: Vec<(u32, Vec<Option<PtrBase>>)> =
        vec![(start_cid, start_param_origins.to_vec())];
    while let Some((cid, param_origins)) = stack.pop() {
        if visited.len() >= 512 {
            return true;
        }
        if !visited.insert((cid, param_origins.clone())) {
            continue;
        }
        let Some(cf) = program.functions.get(cid as usize) else {
            return true;
        };
        let c_ptr_bases = collect_ptr_bases(program, cf, &param_origins);
        for cbb in &cf.blocks {
            for cinst in &cbb.insts {
                if let Some((addr, write_sz)) = inst_write_target(program, cinst) {
                    if write_addr_may_alias(
                        program,
                        &c_ptr_bases,
                        addr,
                        write_sz,
                        target_gid,
                        target_range,
                    ) {
                        return true;
                    }
                    continue;
                }
                match cinst {
                    IrInst::Call {
                        func: next_cid,
                        args,
                        ..
                    } => {
                        let next_origins: Vec<Option<PtrBase>> =
                            args.iter().map(|a| c_ptr_bases.get(a).copied()).collect();
                        stack.push((*next_cid, next_origins));
                    }
                    IrInst::ExternCall {
                        extern_fn, args, ..
                    } => {
                        if extern_call_may_write_global(
                            program,
                            *extern_fn,
                            args,
                            &c_ptr_bases,
                            target_gid,
                        ) {
                            return true;
                        }
                    }
                    IrInst::CallIndirect { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::InlineAsm { .. } => return true,
                    _ => {}
                }
            }
        }
    }
    false
}

fn inst_may_write_global_range(
    program: &IrProgram,
    inst: &IrInst,
    fn_ptr_bases: &HashMap<ValueId, PtrBase>,
    gid: u32,
    target_range: Option<(u16, u16)>,
) -> bool {
    if let Some((addr, write_sz)) = inst_write_target(program, inst) {
        return write_addr_may_alias(program, fn_ptr_bases, addr, write_sz, gid, target_range);
    }
    match inst {
        IrInst::Call {
            func: cid, args, ..
        } => {
            let arg_origins: Vec<Option<PtrBase>> =
                args.iter().map(|a| fn_ptr_bases.get(a).copied()).collect();
            callee_may_write_global_range(program, *cid, &arg_origins, gid, target_range)
        }
        IrInst::ExternCall {
            extern_fn, args, ..
        } => extern_call_may_write_global(program, *extern_fn, args, fn_ptr_bases, gid),
        IrInst::CallIndirect { .. }
        | IrInst::StateDispatch { .. }
        | IrInst::StateTransition { .. }
        | IrInst::InlineAsm { .. }
        | IrInst::BankEnter { .. }
        | IrInst::BankExit { .. } => true,
        _ => false,
    }
}

/// Returns `true` if any instruction along a CFG path from `(def_bi, def_ii)` to any use
/// in `uses` (without passing through `(def_bi, def_ii)` again) may write `(gid, target_range)`.
#[allow(clippy::too_many_arguments)]
fn may_write_on_path_from_def_to_uses(
    program: &IrProgram,
    func: &IrFunction,
    fn_ptr_bases: &HashMap<ValueId, PtrBase>,
    preds: &[Vec<usize>],
    def_bi: usize,
    def_ii: usize,
    uses: &[(usize, usize)],
    gid: u32,
    target_range: Option<(u16, u16)>,
) -> bool {
    let mut visited_pred = vec![false; func.blocks.len()];
    let mut queue: VecDeque<usize> = VecDeque::new();

    for &(ubi, uii) in uses {
        if ubi == def_bi && uii > def_ii {
            if func.blocks[def_bi].insts[def_ii + 1..uii]
                .iter()
                .any(|inst| {
                    inst_may_write_global_range(program, inst, fn_ptr_bases, gid, target_range)
                })
            {
                return true;
            }
        } else {
            let end = uii.min(func.blocks[ubi].insts.len());
            if func.blocks[ubi].insts[..end].iter().any(|inst| {
                inst_may_write_global_range(program, inst, fn_ptr_bases, gid, target_range)
            }) {
                return true;
            }
            for &pbi in &preds[ubi] {
                if !visited_pred[pbi] {
                    visited_pred[pbi] = true;
                    queue.push_back(pbi);
                }
            }
        }
    }

    while let Some(pbi) = queue.pop_front() {
        if pbi == def_bi {
            if func.blocks[def_bi].insts[def_ii + 1..].iter().any(|inst| {
                inst_may_write_global_range(program, inst, fn_ptr_bases, gid, target_range)
            }) {
                return true;
            }
            continue;
        }
        if func.blocks[pbi]
            .insts
            .iter()
            .any(|inst| inst_may_write_global_range(program, inst, fn_ptr_bases, gid, target_range))
        {
            return true;
        }
        for &ppbi in &preds[pbi] {
            if !visited_pred[ppbi] {
                visited_pred[ppbi] = true;
                queue.push_back(ppbi);
            }
        }
    }

    false
}

pub(super) type RematGlobalResult = (
    HashMap<SlotId, (u32, u16)>,
    HashMap<ValueId, (u32, u16)>,
    HashSet<ValueId>,
);

/// Identifies spilled single-def local slots (#148) AND spilled SSA `LoadPtr` values (#458)
/// whose source is a non-volatile constant-offset resident global that cannot be written
/// along any path from definition to use.
pub(super) fn collect_remat_global_slots(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
) -> RematGlobalResult {
    let mut remat_slots = HashMap::new();
    let mut remat_vals = HashMap::new();
    let mut dead_loads = HashSet::new();
    let n_slots = func.locals.len();
    if func.blocks.is_empty() {
        return (remat_slots, remat_vals, dead_loads);
    }

    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); func.blocks.len()];
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut push_succ = |tid: BlockId| {
            if let Some(&ti) = id_to_idx.get(&tid)
                && !preds[ti].contains(&bi)
            {
                preds[ti].push(bi);
            }
        };
        match &bb.term {
            Terminator::Goto(t) => push_succ(*t),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                push_succ(*then_bb);
                push_succ(*else_bb);
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }

    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut const_global_addrs: HashMap<ValueId, (u32, u16)> = HashMap::new();
    let mut store_sites: Vec<Vec<(usize, usize, ValueId)>> = vec![Vec::new(); n_slots];
    let mut load_sites: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_slots];
    let mut addr_taken = vec![false; n_slots];

    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::AddrGlobal { dst, global } => {
                    let g = &program.globals[*global as usize];
                    if !g.in_rom && !g.is_extern && !g.volatile && g.owned_by_irq.is_none() {
                        const_global_addrs.insert(*dst, (*global, 0));
                    }
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(gid, off)) = const_global_addrs.get(base) {
                        const_global_addrs.insert(*dst, (gid, off.wrapping_add(*byte_offset)));
                    }
                }
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    ..
                } => {
                    if let Some(&(gid, off)) = const_global_addrs.get(base)
                        && let Some(&c_idx) = const_ints.get(index)
                    {
                        const_global_addrs.insert(
                            *dst,
                            (
                                gid,
                                off.wrapping_add((c_idx as u16).wrapping_mul(*elem_size)),
                            ),
                        );
                    }
                }
                IrInst::Cast {
                    dst,
                    from_ty,
                    to_ty,
                    val,
                } => {
                    if program.type_size(from_ty) == 2
                        && program.type_size(to_ty) == 2
                        && let Some(&ga) = const_global_addrs.get(val)
                    {
                        const_global_addrs.insert(*dst, ga);
                    }
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    let s = *slot as usize;
                    if s < n_slots {
                        store_sites[s].push((bi, ii, *val));
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < n_slots {
                        load_sites[s].push((bi, ii));
                    }
                }
                IrInst::AddrLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < n_slots {
                        addr_taken[s] = true;
                    }
                }
                _ => {}
            }
        }
    }

    let fn_ptr_bases = collect_ptr_bases(program, func, &[]);

    for s in func.param_count..n_slots {
        let slot = s as SlotId;
        if addr_taken[s]
            || fa.escaped_locals.get(s).copied().unwrap_or(true)
            || fa.is_ix_slot(slot)
            || fa.iy_param_slot == Some(slot)
            || fa.is_iy_alias_slot(slot)
            || fa.iy_local_slot.is_some_and(|(is, _)| is == slot)
            || fa.is_iy_stepped_slot(slot)
            || fa.is_ix_alias_slot(slot)
            || fa.reg_alloc.slot_reg(slot).is_some()
            || fa
                .byte_copy_loops
                .iter()
                .any(|bcl| bcl.src_slot == slot || bcl.dst_slot == slot || bcl.cnt_slot == slot)
        {
            continue;
        }
        let slot_sz = program.type_size(&func.locals[s].ty);
        if !matches!(slot_sz, 1 | 2 | 4) {
            continue;
        }
        if store_sites[s].len() != 1 || load_sites[s].is_empty() {
            continue;
        }
        let (def_bi, def_ii, val) = store_sites[s][0];
        if fa.direct_reg_dsts.contains_key(&val)
            || fa.iy_bb_ptrs.values().any(|&v| v == val)
            || fa.iy_fn_ptr == Some(val)
        {
            continue;
        }
        let Some((load_ii, gid, byte_off)) = func.blocks[def_bi].insts[..def_ii]
            .iter()
            .enumerate()
            .rev()
            .find_map(|(ii, inst)| match inst {
                IrInst::LoadPtr {
                    dst,
                    addr,
                    ty,
                    volatile: false,
                } if *dst == val && program.type_size(ty) == slot_sz => {
                    const_global_addrs.get(addr).map(|&(g, o)| (ii, g, o))
                }
                _ => None,
            })
        else {
            continue;
        };

        // Any ISR that may write `gid` forbids rematerializing across live range.
        if program
            .functions
            .iter()
            .any(|f| program.is_isr_root(f) && callee_may_write_global(program, f.id, gid))
        {
            continue;
        }

        // Check whether any write to `(gid, byte_off..byte_off+slot_sz)` can occur along any
        // path from `load_ii` to any `LoadLocal(slot)`.
        if may_write_on_path_from_def_to_uses(
            program,
            func,
            &fn_ptr_bases,
            &preds,
            def_bi,
            load_ii,
            &load_sites[s],
            gid,
            Some((byte_off, slot_sz)),
        ) {
            continue;
        }

        remat_slots.insert(slot, (gid, byte_off));
        if count_val_uses(func, val) == 1 {
            dead_loads.insert(val);
        }
    }

    // #458: Also rematerialize spilled SSA `LoadPtr` values directly from non-volatile
    // constant-offset resident globals instead of copying them into `__aun_ram` spill slots.
    let mut val_uses: HashMap<ValueId, Vec<(usize, usize)>> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::Phi { incoming, .. } = inst {
                for &(pred_id, v) in incoming {
                    if let Some(&pbi) = id_to_idx.get(&pred_id) {
                        val_uses
                            .entry(v)
                            .or_default()
                            .push((pbi, func.blocks[pbi].insts.len()));
                    }
                }
            } else {
                inst.for_each_use(|v| {
                    val_uses.entry(v).or_default().push((bi, ii));
                });
            }
        }
        let term_ii = bb.insts.len();
        match &bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                val_uses.entry(*v).or_default().push((bi, term_ii));
            }
            Terminator::Return(None) | Terminator::Goto(_) | Terminator::Unreachable => {}
        }
    }

    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            let IrInst::LoadPtr {
                dst,
                addr,
                ty,
                volatile: false,
            } = inst
            else {
                continue;
            };
            if dead_loads.contains(dst)
                || fa.direct_reg_dsts.contains_key(dst)
                || fa.fused_cmp_dsts.contains(dst)
                || fa.iy_fn_ptr == Some(*dst)
                || fa.iy_bb_ptrs.values().any(|&v| v == *dst)
                || matches!(ty, IrType::Slice { .. } | IrType::ConstSlice(_))
            {
                continue;
            }
            let sz = program.type_size(ty);
            if !matches!(sz, 1 | 2 | 4) {
                continue;
            }
            let Some(&(gid, byte_off)) = const_global_addrs.get(addr) else {
                continue;
            };
            let Some(uses) = val_uses.get(dst) else {
                continue;
            };
            if uses.is_empty() {
                continue;
            }
            if program
                .functions
                .iter()
                .any(|f| program.is_isr_root(f) && callee_may_write_global(program, f.id, gid))
            {
                continue;
            }
            if may_write_on_path_from_def_to_uses(
                program,
                func,
                &fn_ptr_bases,
                &preds,
                bi,
                ii,
                uses,
                gid,
                Some((byte_off, sz)),
            ) {
                continue;
            }
            remat_vals.insert(*dst, (gid, byte_off));
            dead_loads.insert(*dst);
        }
    }

    (remat_slots, remat_vals, dead_loads)
}

/// Identifies 1-byte register parameters (`A`, `E`, `C`, `B`, `D`) whose sole use in the
/// entire function is in `bb0` before any instruction clobbers their entry register (#150).
/// Skipping the prologue spill lets `put_str` emit `ld b, c; ld c, a` and `fill_box` store
/// incoming registers straight into a struct literal without an Uchiguri round-trip.
pub(super) fn collect_entry_direct_params(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    smc_self_dropped: &HashSet<(u32, String)>,
) -> HashMap<SlotId, EntryParamReg> {
    let mut out = HashMap::new();
    if func.is_test
        || func.interrupt_source.is_some()
        || func.blocks.is_empty()
        || func.param_count == 0
        || fa.ix_static_elem.is_some()
        || program.fixed_abi_stack_params.contains_key(&func.id)
    {
        return out;
    }

    let size = |s: usize| program.type_size(&func.locals[s].ty);
    let mut raw_cands: Vec<(SlotId, EntryParamReg)> = Vec::new();
    if func.param_count > 0 && size(0) == 1 && fa.ix_param_slot != Some(0) {
        raw_cands.push((0, EntryParamReg::A));
    }
    if fa.uses_reg_param1 && func.param_count > 1 && size(1) == 1 && fa.ix_param_slot != Some(1) {
        raw_cands.push((1, EntryParamReg::Reg(RegLoc::E)));
    }
    if fa.uses_reg_param2 && func.param_count > 2 && size(2) == 1 {
        raw_cands.push((2, EntryParamReg::Reg(RegLoc::C)));
    }
    for &(p, reg) in &fa.extra_reg_params {
        if p < func.locals.len() && size(p) == 1 {
            raw_cands.push((p as SlotId, EntryParamReg::Reg(reg)));
        }
    }
    if raw_cands.is_empty() {
        return out;
    }

    // Track constant addresses and constant ints in bb0.
    let bb0 = &func.blocks[0];
    let mut const_ints: HashSet<ValueId> = HashSet::new();
    let mut const_addrs: HashSet<ValueId> = HashSet::new();
    for inst in &bb0.insts {
        match inst {
            IrInst::ConstInt { dst, .. } => {
                const_ints.insert(*dst);
            }
            IrInst::AddrLocal { dst, .. } => {
                const_addrs.insert(*dst);
            }
            IrInst::AddrGlobal { dst, global } => {
                let g = &program.globals[*global as usize];
                if !g.in_rom && !g.is_extern {
                    const_addrs.insert(*dst);
                }
            }
            IrInst::FieldAddr { dst, base, .. } if const_addrs.contains(base) => {
                const_addrs.insert(*dst);
            }
            IrInst::IndexAddr {
                dst, base, index, ..
            } if const_addrs.contains(base) && const_ints.contains(index) => {
                const_addrs.insert(*dst);
            }
            _ => {}
        }
    }

    // Count slot accesses across the whole function.
    let n_slots = func.locals.len();
    let mut load_sites: Vec<Vec<(usize, usize, ValueId)>> = vec![Vec::new(); n_slots];
    let mut store_count = vec![0usize; n_slots];
    let mut addr_count = vec![0usize; n_slots];
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::LoadLocal { dst, slot, .. } if (*slot as usize) < n_slots => {
                    load_sites[*slot as usize].push((bi, ii, *dst));
                }
                IrInst::StoreLocal { slot, .. } if (*slot as usize) < n_slots => {
                    store_count[*slot as usize] += 1;
                }
                IrInst::AddrLocal { slot, .. } if (*slot as usize) < n_slots => {
                    addr_count[*slot as usize] += 1;
                }
                _ => {}
            }
        }
    }

    // Filter to eligible single-use-in-bb0 candidates: slot -> (reg, load_ii, load_dst, use_ii).
    let mut eligible: HashMap<SlotId, (EntryParamReg, usize, ValueId, usize)> = HashMap::new();
    for (slot, ep_reg) in raw_cands {
        let s = slot as usize;
        if fa.reg_alloc.slot_reg(slot).is_some()
            || fa.is_ix_slot(slot)
            || fa.iy_param_slot == Some(slot)
            || fa.is_iy_alias_slot(slot)
            || fa.iy_local_slot.is_some_and(|(is, _)| is == slot)
            || fa.is_iy_stepped_slot(slot)
            || fa.is_ix_alias_slot(slot)
            || fa.escaped_locals.get(s).copied().unwrap_or(true)
            || fa
                .byte_copy_loops
                .iter()
                .any(|bcl| bcl.src_slot == slot || bcl.dst_slot == slot || bcl.cnt_slot == slot)
            || store_count[s] != 0
            || addr_count[s] != 0
            || load_sites[s].len() != 1
        {
            continue;
        }
        let (lbi, load_ii, load_dst) = load_sites[s][0];
        if lbi != 0
            || fa.direct_reg_dsts.contains_key(&load_dst)
            || fa.iy_bb_ptrs.values().any(|&v| v == load_dst)
            || fa.iy_fn_ptr == Some(load_dst)
        {
            continue;
        }
        if count_val_uses(func, load_dst) != 1 {
            continue;
        }
        // Check prologue register conflicts for Reg(r): no other param may be moved into `r`.
        if let EntryParamReg::Reg(r) = ep_reg {
            let prologue_clobbers_r = (0..func.param_count).any(|q| {
                q as SlotId != slot
                    && fa
                        .reg_alloc
                        .slot_reg(q as SlotId)
                        .is_some_and(|qr| qr.mask().intersects(r.mask()))
            });
            if prologue_clobbers_r {
                continue;
            }
        }
        // Find the unique consumer in bb0 after load_ii.
        let Some(use_ii) = bb0
            .insts
            .iter()
            .enumerate()
            .skip(load_ii + 1)
            .find_map(|(ii, inst)| inst.uses_val(load_dst).then_some(ii))
        else {
            continue;
        };
        let consumer_ok = match &bb0.insts[use_ii] {
            IrInst::StoreLocal { val, ty, .. } => *val == load_dst && program.type_size(ty) == 1,
            IrInst::StorePtr {
                addr,
                val,
                ty,
                volatile: false,
            } => *val == load_dst && program.type_size(ty) == 1 && const_addrs.contains(addr),
            IrInst::Cast {
                val,
                from_ty: IrType::Int(IntType::U8),
                to_ty: IrType::Int(IntType::U16),
                ..
            } => matches!(ep_reg, EntryParamReg::A) && *val == load_dst,
            IrInst::StateDispatch {
                machine_id,
                method,
                args,
                ..
            } => {
                matches!(ep_reg, EntryParamReg::A)
                    && args.len() == 1
                    && args[0] == load_dst
                    && smc_self_dropped.contains(&(*machine_id, method.clone()))
            }
            _ => false,
        };
        if !consumer_ok {
            continue;
        }
        eligible.insert(slot, (ep_reg, load_ii, load_dst, use_ii));
    }

    if eligible.is_empty() {
        return out;
    }

    // Track LoadLocal values that are known to live in a register (no A clobber on reg->reg move).
    let mut reg_load_vals: HashSet<ValueId> = HashSet::new();
    for (ii, inst) in bb0.insts.iter().enumerate() {
        if let IrInst::LoadLocal { dst, slot, .. } = inst
            && (fa.reg_alloc.slot_reg(*slot).is_some() || eligible.contains_key(slot))
        {
            reg_load_vals.insert(*dst);
        }
        let _ = ii;
    }
    let p0_load_dst = eligible.get(&0).map(|&(_, _, d, _)| d);

    // Pass 1: resolve all non-A candidates (E, C, B, D) by walking bb0 prefix.
    let all_regs = RegMask(0xFF);
    let mut clobbered_regs = RegMask::NONE;
    let mut accepted_non_a: HashSet<SlotId> = HashSet::new();
    let max_use_ii = eligible.values().map(|&(_, _, _, u)| u).max().unwrap_or(0);
    for (ii, inst) in bb0.insts.iter().enumerate().take(max_use_ii + 1) {
        // Accept any non-A candidate whose consumer is at `ii` and whose reg is still intact.
        for (&slot, &(ep_reg, _, _, use_ii)) in &eligible {
            if use_ii == ii
                && let EntryParamReg::Reg(r) = ep_reg
                && !clobbered_regs.intersects(r.mask())
            {
                accepted_non_a.insert(slot);
                out.insert(slot, ep_reg);
            }
        }
        // Update clobbered_regs for `inst`.
        match inst {
            IrInst::AddrLocal { .. }
            | IrInst::AddrGlobal { .. }
            | IrInst::FieldAddr { .. }
            | IrInst::ConstInt { .. }
            | IrInst::ConstBool { .. } => {}
            IrInst::LoadLocal { dst, slot, .. } => {
                if fa.reg_alloc.slot_reg(*slot).is_none()
                    && !eligible.contains_key(slot)
                    && !can_alias_local_load(func, 0, ii, *dst, *slot)
                {
                    clobbered_regs = all_regs;
                }
            }
            IrInst::StorePtr {
                addr,
                ty,
                volatile: false,
                ..
            } if program.type_size(ty) == 1 && const_addrs.contains(addr) => {
                // `ld (const), a` / `ld a, r; ld (const), a`: does not clobber B/C/D/E.
            }
            IrInst::StoreLocal { slot, ty, .. } if program.type_size(ty) == 1 => {
                if let Some(r_dst) = fa.reg_alloc.slot_reg(*slot) {
                    clobbered_regs = clobbered_regs.union(r_dst.mask());
                }
            }
            _ => {
                clobbered_regs = all_regs;
            }
        }
    }

    // Pass 2: resolve p0 (`A`) if prologue preserves `A` and no instruction in bb0[0..use_ii] clobbers `A`.
    if let Some(&(_, _, _, p0_use_ii)) = eligible.get(&0) {
        let prologue_keeps_a = (!fa.uses_reg_param1
            || fa.ix_param_slot == Some(1)
            || fa.reg_alloc.slot_reg(1).is_some()
            || accepted_non_a.contains(&1)
            || size(1) != 1)
            && fa.extra_reg_params.iter().all(|&(p, reg)| {
                fa.reg_alloc.slot_reg(p as SlotId) == Some(reg)
                    || accepted_non_a.contains(&(p as SlotId))
            });
        if prologue_keeps_a {
            let mut a_ok = true;
            for (ii, inst) in bb0.insts.iter().enumerate().take(p0_use_ii) {
                match inst {
                    IrInst::AddrLocal { .. }
                    | IrInst::AddrGlobal { .. }
                    | IrInst::FieldAddr { .. }
                    | IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. } => {}
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if fa.reg_alloc.slot_reg(*slot).is_none()
                            && !accepted_non_a.contains(slot)
                            && *slot != 0
                            && !can_alias_local_load(func, 0, ii, *dst, *slot)
                        {
                            a_ok = false;
                            break;
                        }
                    }
                    IrInst::StoreLocal { slot, val, ty } if program.type_size(ty) == 1 => {
                        if fa.reg_alloc.slot_reg(*slot).is_some()
                            && (const_ints.contains(val)
                                || reg_load_vals.contains(val)
                                || Some(*val) == p0_load_dst)
                        {
                            // `ld r, k` or `ld r, r2`: preserves `A`!
                        } else {
                            a_ok = false;
                            break;
                        }
                    }
                    _ => {
                        a_ok = false;
                        break;
                    }
                }
            }
            if a_ok {
                out.insert(0, EntryParamReg::A);
            }
        }
    }

    out
}

pub(crate) fn is_const_always_folded(
    program: &IrProgram,
    func: &IrFunction,
    val: ValueId,
    fused_cmp_dsts: &BTreeSet<ValueId>,
    skip_insts: &HashSet<(usize, usize)>,
) -> bool {
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if skip_insts.contains(&(bi, ii)) || !inst.uses_val(val) {
                continue;
            }
            let folded = match inst {
                IrInst::StoreLocal { val: v, .. } => *v == val,
                IrInst::LoadPtr { addr, .. } => *addr == val,
                IrInst::StorePtr { addr, val: v, .. } => *v == val || *addr == val,
                IrInst::BinOp {
                    dst: _,
                    op,
                    mode,
                    ty,
                    lhs,
                    rhs,
                    ..
                } => {
                    let sz = program.type_size(ty);
                    match op {
                        IrBinOp::Shl | IrBinOp::Shr => {
                            sz == 4 || sz == 2 || (sz == 1 && (*rhs == val || *lhs == val))
                        }
                        IrBinOp::Add
                        | IrBinOp::Sub
                        | IrBinOp::BitAnd
                        | IrBinOp::BitOr
                        | IrBinOp::BitXor => {
                            sz == 4
                                || sz == 2
                                || (sz == 1
                                    && *mode != ArithMode::Saturating
                                    && ((*rhs == val && *lhs != val)
                                        || (*op == IrBinOp::Sub && *lhs == val && *rhs != val)))
                        }
                        IrBinOp::Mul | IrBinOp::MulFixedTrunc => sz == 4 || sz == 2 || sz == 1,
                        IrBinOp::Div | IrBinOp::Rem => sz == 4,
                        IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge => {
                            let _ = fused_cmp_dsts;
                            sz == 4 || sz == 2 || sz == 1
                        }
                    }
                }
                IrInst::UnOp { val: v, .. } | IrInst::Cast { val: v, .. } => *v == val,
                IrInst::IndexAddr { base, index, .. } => *index == val && *base != val,
                IrInst::PortIn { port, .. } => *port == val,
                IrInst::PortOut { port, val: v } => *port == val || *v == val,
                IrInst::MemSet { val: v, .. } => *v == val,
                IrInst::MakeSlice { ptr, len, .. } => *len == val && *ptr != val,
                IrInst::Call { args, .. } | IrInst::ExternCall { args, .. } => args.contains(&val),
                _ => false,
            };
            if !folded {
                return false;
            }
        }
        if matches!(
            bb.term,
            Terminator::Branch { cond: v, .. } if v == val
        ) {
            return false;
        }
    }
    true
}

/// Returns `true` if every use of a `const_addrs` / `rom_addrs` value `val` across `func`
/// folds the address directly without ever reading `val`'s scratch RAM slot.
pub(crate) fn is_const_addr_always_folded(
    program: &IrProgram,
    func: &IrFunction,
    val: ValueId,
    skip_insts: &HashSet<(usize, usize)>,
) -> bool {
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if skip_insts.contains(&(bi, ii)) || !inst.uses_val(val) {
                continue;
            }
            let folded = match inst {
                IrInst::FieldAddr { base, .. } => *base == val,
                IrInst::IndexAddr { base, index, .. } => *base == val && *index != val,
                IrInst::LoadPtr { addr, .. } => *addr == val,
                IrInst::StorePtr {
                    addr, val: v, ty, ..
                } => *addr == val || (*v == val && program.type_size(ty) == 2),
                IrInst::Cast {
                    val: v,
                    from_ty,
                    to_ty,
                    ..
                } if *v == val
                    && program.type_size(from_ty) == 2
                    && program.type_size(to_ty) == 2 =>
                {
                    true
                }
                IrInst::MemSet {
                    dst_addr, val: v, ..
                } => *dst_addr == val && *v != val,
                IrInst::MemCopy {
                    dst_addr, src_addr, ..
                } => *dst_addr == val || *src_addr == val,
                IrInst::MemFill { dst_addr, .. } => *dst_addr == val,
                IrInst::MakeSlice { ptr, len, .. } => *ptr == val && *len != val,
                IrInst::PoolElemAddr {
                    pool_addr, handle, ..
                } => *pool_addr == val && *handle != val,
                IrInst::QueuePush {
                    queue_addr,
                    val: qval,
                    elem_ty,
                    ..
                } => *queue_addr == val || (*qval == val && !elem_ty.is_scalar()),
                IrInst::QueuePop {
                    queue_addr,
                    out_addr,
                    ..
                } => *queue_addr == val || *out_addr == val,
                IrInst::QueueIsEmpty { queue_addr, .. } | IrInst::QueueLen { queue_addr, .. } => {
                    *queue_addr == val
                }
                IrInst::StoreLocal { val: v, ty, .. } => *v == val && program.type_size(ty) == 2,
                IrInst::Call { args, .. } | IrInst::ExternCall { args, .. } => args.contains(&val),
                IrInst::StateDispatch {
                    machine_addr, args, ..
                } => *machine_addr == val || args.contains(&val),
                IrInst::CallIndirect { addr, args, .. } => {
                    *addr == val || args.iter().any(|(a, _)| *a == val)
                }
                IrInst::BinOp {
                    op:
                        IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor,
                    ty,
                    ..
                } if program.type_size(ty) == 2 => true,
                _ => false,
            };
            if !folded {
                return false;
            }
        }
        if matches!(
            bb.term,
            Terminator::Branch { cond: v, .. } if v == val
        ) {
            return false;
        }
    }
    true
}

pub(super) fn compute_fn_loop_hot(program: &IrProgram) -> Vec<bool> {
    let n = program.functions.len();
    let mut loop_hot = vec![false; n];
    let mut callees: Vec<HashSet<usize>> = vec![HashSet::new(); n];

    let is_main_event_loop = |f: &IrFunction,
                              cfg: &aun_ir::cfg::Cfg,
                              loops: &[aun_ir::cfg::NaturalLoop],
                              lp: &aun_ir::cfg::NaturalLoop|
     -> bool {
        let has_exit = lp
            .body
            .iter()
            .any(|&bb| cfg.succs(bb).iter().any(|s| !lp.body.contains(s)));
        if !has_exit {
            return true;
        }
        let is_outermost = !loops
            .iter()
            .any(|other| other.body.len() > lp.body.len() && lp.body.is_subset(&other.body));
        if !is_outermost {
            return false;
        }
        f.blocks.iter().any(|bb| {
            lp.body.contains(&bb.id)
                && bb.insts.iter().any(|inst| {
                    matches!(
                        inst,
                        IrInst::ExternCall { .. }
                            | IrInst::StateDispatch { .. }
                            | IrInst::StateTransition { .. }
                    )
                })
        })
    };

    for (fi, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        if f.is_hot {
            loop_hot[fi] = true;
        }
        let cfg = aun_ir::cfg::Cfg::build(f);
        let loops = cfg.natural_loops();
        let mut loop_bbs: HashSet<BlockId> = HashSet::new();
        for lp in loops {
            if f.name == "main" && is_main_event_loop(f, &cfg, loops, lp) {
                continue;
            }
            loop_bbs.extend(lp.body.iter().copied());
        }
        for bb in &f.blocks {
            let in_lp = loop_bbs.contains(&bb.id);
            for inst in &bb.insts {
                let mut record_edge = |cid: usize| {
                    if cid < n {
                        callees[fi].insert(cid);
                        if in_lp {
                            loop_hot[cid] = true;
                        }
                    }
                };
                match inst {
                    IrInst::Call { func: cid, .. } => record_edge(*cid as usize),
                    IrInst::StateTransition {
                        machine_id,
                        from_state,
                        to_state,
                        ..
                    } => {
                        if let Some(mdef) = program.machines.get(*machine_id as usize) {
                            if let Some(enter_fn) =
                                mdef.states.get(*to_state as usize).and_then(|s| s.on_enter)
                            {
                                record_edge(enter_fn as usize);
                            }
                            if let Some(from) = from_state
                                && let Some(exit_fn) =
                                    mdef.states.get(*from as usize).and_then(|s| s.on_exit)
                            {
                                record_edge(exit_fn as usize);
                            }
                        }
                    }
                    IrInst::StateDispatch {
                        machine_id, method, ..
                    } => {
                        if let Some(mdef) = program.machines.get(*machine_id as usize) {
                            for st in &mdef.states {
                                if let Some(&fid) = st.methods.get(method) {
                                    record_edge(fid as usize);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut queue: VecDeque<usize> = loop_hot
        .iter()
        .enumerate()
        .filter_map(|(i, &hot)| hot.then_some(i))
        .collect();
    while let Some(u) = queue.pop_front() {
        for &v in &callees[u] {
            if !loop_hot[v] {
                loop_hot[v] = true;
                queue.push_back(v);
            }
        }
    }
    loop_hot
}

pub(super) fn is_leaf_fn(func: &IrFunction) -> bool {
    for bb in &func.blocks {
        for inst in &bb.insts {
            if matches!(
                inst,
                IrInst::Call { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::InlineAsm { .. }
            ) {
                return false;
            }
        }
    }
    true
}

pub(super) fn fn_has_inline_asm(func: &IrFunction) -> bool {
    func.blocks.iter().any(|bb| {
        bb.insts
            .iter()
            .any(|i| matches!(i, IrInst::InlineAsm { .. }))
    })
}

/// Returns `true` if `func` uses the WPO-ABI 2nd-parameter register convention
/// (`DE` for 2-byte, `E` for 1-byte) instead of passing param 1 through Uchiguri RAM.
/// State-machine methods/hooks keep RAM passing because table-driven dispatch uses `DE`.
pub(super) fn uses_reg_param1(
    program: &IrProgram,
    func: &IrFunction,
    smc_self_dropped_fns: &HashSet<usize>,
) -> bool {
    if func.blocks.is_empty()
        || func.param_count < 2
        || func.locals.len() < func.param_count
        || func.interrupt_source.is_some()
        || program
            .fixed_abi_stack_params
            .get(&func.id)
            .is_some_and(|sp| sp.contains(&0) || sp.contains(&1))
    {
        return false;
    }
    let p0_sz = program.type_size(&func.locals[0].ty);
    let p1_sz = program.type_size(&func.locals[1].ty);
    if !matches!(p0_sz, 1 | 2) || !matches!(p1_sz, 1 | 2) {
        return false;
    }
    if smc_self_dropped_fns.contains(&(func.id as usize)) {
        return true;
    }
    // SDCC `--sdcccall 1` passes `(u16, u8)` as `(HL, stack 1B)` with callee cleanup, not `(HL, E)`.
    if func.is_pub && p0_sz == 2 && p1_sz == 1 {
        return false;
    }
    for mdef in &program.machines {
        for st in &mdef.states {
            if st.on_enter == Some(func.id)
                || st.on_exit == Some(func.id)
                || st.methods.values().any(|&fid| fid == func.id)
            {
                return false;
            }
        }
    }
    true
}

/// Returns `true` if private `func` (resident or with all direct callers in the same overlay
/// state) can pass its 3rd scalar argument (index 2) in Z80 register `C` (1-byte) or `BC`
/// (2-byte) instead of Uchiguri RAM (#594).
pub(super) fn uses_reg_param2(
    program: &IrProgram,
    func: &IrFunction,
    reg_p1: bool,
    same_overlay_abi_ok: bool,
    addr_taken_fns: &HashSet<usize>,
    machine_method_fns: &HashSet<usize>,
) -> bool {
    if !reg_p1
        || !same_overlay_abi_ok
        || func.param_count < 3
        || func.locals.len() < 3
        || func.is_pub
        || func.export_name.is_some()
        || func.name == "main"
        || func.is_test
        || func.interrupt_source.is_some()
        || addr_taken_fns.contains(&(func.id as usize))
        || machine_method_fns.contains(&(func.id as usize))
        || program.fixed_abi_fns.contains(&func.id)
    {
        return false;
    }
    let p2_sz = program.type_size(&func.locals[2].ty);
    matches!(p2_sz, 1 | 2)
}

/// Registers for 1-byte params 3.. of a function already passing params 1 and 2 in registers:
/// `B` is free beside a 1-byte param 2 (`C`), `D` beside a 1-byte param 1 (`E`).
///
/// A constant argument becomes `ld r, n` (saving 3B over `ld a, n; ld (slot), a`), but a
/// computed one has to wait on the stack while the other arguments are placed (1B worse), and
/// the callee pays 4B to store the register. A param is taken only when that is a net win.
pub(super) fn extra_reg_params(
    program: &IrProgram,
    func: &IrFunction,
) -> Vec<(usize, regalloc::RegLoc)> {
    let size = |i: usize| program.type_size(&func.locals[i].ty);
    let mut free = Vec::new();
    if size(2) == 1 {
        free.push(regalloc::RegLoc::B);
    }
    if size(1) == 1 {
        free.push(regalloc::RegLoc::D);
    }
    if free.is_empty() {
        return Vec::new();
    }
    // #627: With direct caller-side loading (`ld b/d, imm` = 2 B, `ld b/d, (ix+d)` = 3 B,
    // `ld b/d, r` = 1 B, or `ld a, (ram); ld b/d, a` = 4 B vs 5-6 B `__aun_ram` arg spills),
    // both constant (+3 B/site) and runtime (+2 B/site) 1-byte arguments win over RAM spills.
    let gain = |p: usize| -> i32 {
        program
            .functions
            .iter()
            .flat_map(|caller| {
                caller
                    .blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .filter_map(move |i| match i {
                        IrInst::Call {
                            func: cid, args, ..
                        } if *cid == func.id => {
                            let arg = *args.get(p)?;
                            Some(if const_value_of(caller, arg).is_some() {
                                3
                            } else {
                                2
                            })
                        }
                        _ => None,
                    })
            })
            .sum()
    };
    (3..func.param_count.min(func.locals.len()))
        .filter(|&p| size(p) == 1 && gain(p) >= 2)
        .zip(free)
        .collect()
}

/// In whole-program binary builds (not `--format sdasz80`), internalizes `pub fn` helpers that
/// have no `#[export_name]`, are not referenced by external `.s` / `asm!` / function pointers /
/// overlay hooks, are called internally, and take either `>= 3` args (e.g. 4× `u8`) or a slice
/// param (e.g. `(u8, &const [u8])`) so `split_slice_params` + register ABI + inline-arg outlining
/// apply without `__aun_ram` spills (#404).
pub(crate) fn internalize_whole_program_pub_fns(prog: &mut IrProgram, excluded: &[u32]) -> bool {
    let has_main = prog
        .functions
        .iter()
        .any(|f| f.name == "main" && !f.blocks.is_empty());
    if !has_main {
        return false;
    }
    let mut called: HashSet<u32> = HashSet::new();
    let mut addr_taken: HashSet<u32> = HashSet::new();
    let mut asm_syms: HashSet<String> = HashSet::new();
    for f in &prog.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::Call { func, .. } => {
                        called.insert(*func);
                    }
                    IrInst::AddrFn {
                        target: IrFnTarget::Fn(fid),
                        ..
                    } => {
                        addr_taken.insert(*fid);
                    }
                    IrInst::InlineAsm { template, .. } => {
                        for tok in template.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        {
                            if !tok.is_empty() {
                                asm_syms.insert(tok.to_string());
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let mut hooks: HashSet<String> = HashSet::new();
    if let Some(t) = &prog.target {
        if let Some(ref s) = t.on_swap_fn {
            hooks.insert(s.clone());
        }
        for slot in &t.overlay_slots {
            if let Some(ref l) = slot.load_fn {
                hooks.insert(l.clone());
            }
        }
    }
    let mut changed = false;
    for f in &mut prog.functions {
        if !f.is_pub
            || f.export_name.is_some()
            || f.name == "main"
            || f.is_test
            || f.interrupt_source.is_some()
            || f.blocks.is_empty()
            || excluded.contains(&f.id)
            || !called.contains(&f.id)
            || addr_taken.contains(&f.id)
            || hooks.contains(&f.name)
            || asm_syms.contains(&f.name)
            || asm_syms.contains(&z80_sym(&f.name))
        {
            continue;
        }
        let has_slice_param = f
            .locals
            .iter()
            .take(f.param_count)
            .any(|l| matches!(l.ty, IrType::Slice { .. } | IrType::ConstSlice(_)));
        if f.param_count >= 3 || has_slice_param {
            f.is_pub = false;
            changed = true;
        }
    }
    changed
}

/// Whole-program transitive memory-write and index-register-clobber summary for a callee (#619).
#[derive(Clone, Debug, Default)]
pub(crate) struct FnWriteSummary {
    /// True if this callee (or any transitive callee) may write arbitrary memory.
    pub may_write_any: bool,
    /// Fixed/Uchiguri byte ranges `[start, end)` (inclusive start, exclusive end) this callee may write.
    pub fixed_ranges: Vec<(u32, u32)>,
    /// Global symbol names this callee may write.
    pub written_syms: HashSet<String>,
    /// True if calling this symbol may clobber `IX`.
    pub clobbers_ix: bool,
    /// True if calling this symbol may clobber `IY`.
    pub clobbers_iy: bool,
}

impl FnWriteSummary {
    pub(crate) fn may_write_addr(&self, addr: u16) -> bool {
        if self.may_write_any {
            return true;
        }
        let a = u32::from(addr);
        self.fixed_ranges.iter().any(|&(s, e)| a >= s && a < e)
    }

    pub(crate) fn may_write_sym_name(&self, sym: &str) -> bool {
        self.may_write_any || self.written_syms.contains(sym)
    }
}

/// Whole-program metadata passed to Z80 LIR peephole rematerialization (#619).
#[derive(Clone, Debug, Default)]
pub(crate) struct RematProgramInfo {
    /// Immutable ROM `const` symbol names (never writable by any store or call).
    pub rom_const_syms: HashSet<String>,
    /// Functions whose `ix_static_elem` targets an immutable ROM `const` global.
    pub rom_ix_fns: HashSet<String>,
    /// Volatile or IRQ-owned fixed byte ranges `[start, end)` (never rematerialize).
    pub volatile_or_irq_ranges: Vec<(u32, u32)>,
    /// Volatile or IRQ-owned symbol names (never rematerialize).
    pub volatile_or_irq_syms: HashSet<String>,
    /// Per-callee transitive write and index-clobber summaries keyed by Z80 label name.
    pub fn_writes: HashMap<String, FnWriteSummary>,
}

impl RematProgramInfo {
    pub(crate) fn is_volatile_or_irq_addr(&self, addr: u16) -> bool {
        let a = u32::from(addr);
        self.volatile_or_irq_ranges
            .iter()
            .any(|&(s, e)| a >= s && a < e)
    }

    pub(crate) fn is_volatile_or_irq_sym(&self, sym: &str) -> bool {
        self.volatile_or_irq_syms.contains(sym)
    }
}

impl ProgramAnalysis {
    /// Builds whole-program transitive write/ROM/volatile metadata for `#619` rematerialization.
    pub(crate) fn remat_info(
        &self,
        program: &IrProgram,
        layout: &crate::uchiguri::RamLayout,
    ) -> RematProgramInfo {
        let mut info = RematProgramInfo::default();
        for (gid, g) in program.globals.iter().enumerate() {
            let gid_u32 = gid as u32;
            let zsym = z80_sym(&g.name);
            let base = g
                .fixed_addr
                .or_else(|| layout.global_addrs.get(&gid_u32).map(|&a| u32::from(a)));
            let sz = u32::from(program.type_size(&g.ty)).max(1);
            if g.volatile || g.owned_by_irq.is_some() {
                info.volatile_or_irq_syms.insert(g.name.clone());
                info.volatile_or_irq_syms.insert(zsym.clone());
                if let Some(b) = base {
                    info.volatile_or_irq_ranges.push((b, b.saturating_add(sz)));
                }
            }
            if g.in_rom && !g.mutable && !g.volatile && !g.is_extern {
                info.rom_const_syms.insert(g.name.clone());
                info.rom_const_syms.insert(zsym);
            }
        }

        let n = program.functions.len();
        let mut direct_writes: Vec<FnWriteSummary> = Vec::with_capacity(n);
        let mut direct_callees: Vec<Vec<usize>> = vec![Vec::new(); n];

        for (i, f) in program.functions.iter().enumerate() {
            if let Some(ise) = &self.fns[i].ix_static_elem
                && let Some(g) = program.globals.get(ise.global as usize)
                && g.in_rom
                && !g.mutable
                && !g.volatile
                && !g.is_extern
            {
                info.rom_ix_fns.insert(z80_sym(&f.name));
            }
            let ptr_bases = collect_ptr_bases(program, f, &[]);
            let mut sum = FnWriteSummary {
                clobbers_ix: self.fn_clobbers[i].intersects(RegMask::IX)
                    || self.fns[i].ix_in_reg
                    || (self.fns[i].uses_ix() && !self.fns[i].save_ix),
                ..FnWriteSummary::default()
            };
            if f.blocks.is_empty() {
                sum.may_write_any = true;
                sum.clobbers_iy = true;
            }
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let Some((addr, write_sz)) = inst_write_target(program, inst) {
                        match ptr_bases.get(&addr) {
                            Some(PtrBase::Local) => {}
                            Some(PtrBase::Global { gid, off }) => {
                                let g = &program.globals[*gid as usize];
                                sum.written_syms.insert(g.name.clone());
                                sum.written_syms.insert(z80_sym(&g.name));
                                let base = g.fixed_addr.or_else(|| {
                                    layout.global_addrs.get(gid).map(|&a| u32::from(a))
                                });
                                if let Some(b) = base {
                                    let (s, e) = match (off, write_sz) {
                                        (Some(o), Some(sz)) => {
                                            let s = b.saturating_add(u32::from(*o));
                                            (s, s.saturating_add(u32::from(sz)))
                                        }
                                        _ => (
                                            b,
                                            b.saturating_add(u32::from(program.type_size(&g.ty))),
                                        ),
                                    };
                                    if !sum.fixed_ranges.contains(&(s, e)) {
                                        sum.fixed_ranges.push((s, e));
                                    }
                                } else if g.is_extern {
                                    sum.may_write_any = true;
                                }
                            }
                            None => {
                                sum.may_write_any = true;
                            }
                        }
                        continue;
                    }
                    match inst {
                        IrInst::Call { func: cid, .. } => {
                            let cidx = *cid as usize;
                            if cidx < n && !direct_callees[i].contains(&cidx) {
                                direct_callees[i].push(cidx);
                            }
                        }
                        IrInst::ExternCall { .. }
                        | IrInst::CallIndirect { .. }
                        | IrInst::InlineAsm { .. } => {
                            sum.may_write_any = true;
                            sum.clobbers_iy = true;
                        }
                        IrInst::StateDispatch { .. }
                        | IrInst::StateTransition { .. }
                        | IrInst::BankEnter { .. }
                        | IrInst::BankExit { .. } => {
                            sum.may_write_any = true;
                        }
                        _ => {}
                    }
                }
            }
            direct_writes.push(sum);
        }

        // Fixed-point transitive closure over internal calls.
        loop {
            let mut ch = false;
            for i in 0..n {
                for &cidx in &direct_callees[i] {
                    if cidx == i {
                        continue;
                    }
                    let c_any = direct_writes[cidx].may_write_any;
                    let c_iy = direct_writes[cidx].clobbers_iy;
                    if c_any && !direct_writes[i].may_write_any {
                        direct_writes[i].may_write_any = true;
                        ch = true;
                    }
                    if c_iy && !direct_writes[i].clobbers_iy {
                        direct_writes[i].clobbers_iy = true;
                        ch = true;
                    }
                    if !direct_writes[i].may_write_any {
                        let c_ranges = direct_writes[cidx].fixed_ranges.clone();
                        for r in c_ranges {
                            if !direct_writes[i].fixed_ranges.contains(&r) {
                                direct_writes[i].fixed_ranges.push(r);
                                ch = true;
                            }
                        }
                        let c_syms: Vec<String> =
                            direct_writes[cidx].written_syms.iter().cloned().collect();
                        for s in c_syms {
                            if direct_writes[i].written_syms.insert(s) {
                                ch = true;
                            }
                        }
                    }
                }
            }
            if !ch {
                break;
            }
        }

        for (i, f) in program.functions.iter().enumerate() {
            let sym = z80_sym(&f.name);
            let sum = direct_writes[i].clone();
            let mut fast_sum = sum.clone();
            fast_sum.clobbers_ix = true;
            info.fn_writes.insert(format!("{sym}__ix"), fast_sum);
            info.fn_writes.insert(sym, sum);
        }
        for ef in &program.externs {
            let sum = FnWriteSummary {
                may_write_any: true,
                fixed_ranges: Vec::new(),
                written_syms: HashSet::new(),
                clobbers_ix: regalloc::extern_clobber_mask(ef).intersects(RegMask::IX),
                clobbers_iy: true,
            };
            info.fn_writes.insert(ef.name.clone(), sum.clone());
            info.fn_writes.insert(z80_sym(&ef.name), sum);
        }
        info
    }
}
