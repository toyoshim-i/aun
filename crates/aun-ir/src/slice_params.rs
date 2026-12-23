//! Scalar replacement of slice parameters (`&[T]` / `&const [T]`).
//!
//! A slice argument is a 4-byte `(ptr, len: u16)` pair, too wide for a register-passing
//! backend ABI. For private functions whose callers are all visible, this pass replaces each
//! slice parameter with two scalar parameters, `ptr` and `len`, and rebuilds the pair with
//! `MakeSlice` inside the callee (which the cleanup passes fold away again). `len` is `u8`
//! when every call site passes a length statically known to be at most 255.

use std::collections::{HashMap, HashSet};

use crate::opt::{OptConfig, run_cleanup_loop};
use crate::{
    IntType, IrFnTarget, IrFunction, IrInst, IrProgram, IrType, LocalSlot, SlotId, Terminator,
    ValueId,
};

fn slice_ptr_type(ty: &IrType) -> Option<IrType> {
    let (mutable, elem) = match ty {
        IrType::Slice { mutable, elem } => (*mutable, elem),
        IrType::ConstSlice(elem) => (false, elem),
        _ => return None,
    };
    Some(IrType::Ref {
        mutable,
        inner: Box::new(IrType::Array {
            elem: elem.clone(),
            len: 0,
        }),
    })
}

/// Functions whose signature must stay as written: externally visible, or entered through
/// something other than a direct `Call` from this program.
fn fixed_signature_fns(program: &IrProgram) -> HashSet<usize> {
    let mut fixed = HashSet::new();
    let mocked: HashSet<&str> = program
        .functions
        .iter()
        .filter_map(|f| f.mock_target.as_deref())
        .collect();
    let mut hooks: HashSet<&str> = HashSet::new();
    if let Some(target) = &program.target {
        hooks.extend(target.on_swap_fn.as_deref());
        hooks.extend(
            target
                .overlay_slots
                .iter()
                .filter_map(|s| s.load_fn.as_deref()),
        );
    }
    for (i, f) in program.functions.iter().enumerate() {
        if f.is_pub
            || f.export_name.is_some()
            || f.name == "main"
            || f.is_test
            || f.mock_target.is_some()
            || mocked.contains(f.name.as_str())
            || hooks.contains(f.name.as_str())
            || f.interrupt_source.is_some()
            || program.is_isr_root(f)
            || program.fixed_abi_fns.contains(&f.id)
        {
            fixed.insert(i);
        }
        for inst in f.blocks.iter().flat_map(|b| &b.insts) {
            if let IrInst::AddrFn {
                target: IrFnTarget::Fn(id),
                ..
            } = inst
            {
                fixed.insert(*id as usize);
            }
        }
    }
    for m in &program.machines {
        for st in &m.states {
            fixed.extend(st.on_enter.map(|id| id as usize));
            fixed.extend(st.on_exit.map(|id| id as usize));
            fixed.extend(st.methods.values().map(|&id| id as usize));
        }
    }
    fixed
}

/// Slice-typed slots of `func` whose address, if taken at all, is only read through
/// (non-volatile `LoadPtr`), so every write to them is a visible `StoreLocal`.
fn tracked_slice_slots(func: &IrFunction) -> Vec<usize> {
    let mut ok: Vec<bool> = func
        .locals
        .iter()
        .map(|l| slice_ptr_type(&l.ty).is_some())
        .collect();
    let mut addrs: HashMap<ValueId, usize> = HashMap::new();
    for inst in func.blocks.iter().flat_map(|b| &b.insts) {
        if let IrInst::AddrLocal { dst, slot } = inst
            && (*slot as usize) < ok.len()
        {
            addrs.insert(*dst, *slot as usize);
        }
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            if matches!(
                inst,
                IrInst::LoadPtr {
                    volatile: false,
                    ..
                }
            ) {
                continue;
            }
            inst.for_each_use(|v| {
                if let Some(&s) = addrs.get(&v) {
                    ok[s] = false;
                }
            });
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && let Some(&s) = addrs.get(&v)
        {
            ok[s] = false;
        }
    }
    (0..ok.len()).filter(|&s| ok[s]).collect()
}

/// Whether the length of slice value `val` in function `fi` is known to fit in `u8`, given
/// the slots currently believed to hold only such slices.
fn is_short_slice(
    defs: &HashMap<ValueId, &IrInst>,
    short: &HashMap<(usize, usize), bool>,
    fi: usize,
    val: ValueId,
) -> bool {
    let slot_short = |slot: SlotId| short.get(&(fi, slot as usize)) == Some(&true);
    match defs.get(&val) {
        Some(IrInst::MakeSlice { len, .. }) => matches!(
            defs.get(len),
            Some(IrInst::ConstInt { val, .. }) if (0..=255).contains(val)
        ),
        Some(IrInst::LoadLocal { slot, .. }) => slot_short(*slot),
        Some(IrInst::LoadPtr { addr, .. }) => {
            matches!(defs.get(addr), Some(IrInst::AddrLocal { slot, .. }) if slot_short(*slot))
        }
        _ => false,
    }
}

fn value_defs(func: &IrFunction) -> HashMap<ValueId, &IrInst> {
    func.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|i| i.dst().map(|d| (d, i)))
        .collect()
}

/// Replaces eligible slice parameters with `(ptr, len)` scalar parameters.
pub fn split_slice_params(program: &mut IrProgram, cfg: &OptConfig) {
    let fixed = fixed_signature_fns(program);

    // `(function, original slot)` -> every slice the slot holds has a `u8` length. Optimistic,
    // then demoted until the call arguments and local stores agree.
    let mut short: HashMap<(usize, usize), bool> = HashMap::new();
    let mut params: Vec<(usize, usize)> = Vec::new();
    for (fi, f) in program.functions.iter().enumerate() {
        for s in tracked_slice_slots(f) {
            if s >= f.param_count {
                short.insert((fi, s), true);
            } else if !fixed.contains(&fi)
                && !f
                    .blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot as usize == s))
            {
                short.insert((fi, s), true);
                params.push((fi, s));
            }
        }
    }
    if params.is_empty() {
        return;
    }
    loop {
        let mut demote = Vec::new();
        for (fi, f) in program.functions.iter().enumerate() {
            let defs = value_defs(f);
            let mut check = |key: (usize, usize), val: ValueId| {
                if short.get(&key) == Some(&true) && !is_short_slice(&defs, &short, fi, val) {
                    demote.push(key);
                }
            };
            for inst in f.blocks.iter().flat_map(|b| &b.insts) {
                match inst {
                    IrInst::Call { func, args, .. } => {
                        for (ai, &arg) in args.iter().enumerate() {
                            check((*func as usize, ai), arg);
                        }
                    }
                    IrInst::StoreLocal { slot, val, .. } => check((fi, *slot as usize), *val),
                    _ => {}
                }
            }
        }
        if demote.is_empty() {
            break;
        }
        for key in demote {
            short.insert(key, false);
        }
    }

    let len_type =
        |is_narrow: bool| IrType::Int(if is_narrow { IntType::U8 } else { IntType::U16 });
    let mut touched: HashSet<usize> = HashSet::new();

    // Call sites first, while argument positions still match the original signatures.
    let ptr_types: HashMap<(usize, usize), IrType> = params
        .iter()
        .filter_map(|&(fi, s)| {
            slice_ptr_type(&program.functions[fi].locals[s].ty).map(|t| ((fi, s), t))
        })
        .collect();
    for (fi, f) in program.functions.iter_mut().enumerate() {
        let mut next_val = f.next_val;
        let mut fresh = || {
            let v = next_val;
            next_val += 1;
            v
        };
        for bb in &mut f.blocks {
            let mut out = Vec::with_capacity(bb.insts.len());
            for mut inst in std::mem::take(&mut bb.insts) {
                if let IrInst::Call { func, args, .. } = &mut inst {
                    let callee = *func as usize;
                    let mut new_args = Vec::with_capacity(args.len());
                    for (ai, &arg) in args.iter().enumerate() {
                        let Some(ptr_ty) = ptr_types.get(&(callee, ai)) else {
                            new_args.push(arg);
                            continue;
                        };
                        touched.insert(fi);
                        let ptr = fresh();
                        out.push(IrInst::SlicePtr {
                            dst: ptr,
                            slice: arg,
                            ty: ptr_ty.clone(),
                        });
                        let mut len = fresh();
                        out.push(IrInst::SliceLen {
                            dst: len,
                            slice: arg,
                        });
                        if short[&(callee, ai)] {
                            let short = fresh();
                            out.push(IrInst::Cast {
                                dst: short,
                                val: len,
                                from_ty: len_type(false),
                                to_ty: len_type(true),
                            });
                            len = short;
                        }
                        new_args.extend([ptr, len]);
                    }
                    *args = new_args;
                }
                out.push(inst);
            }
            bb.insts = out;
        }
        f.next_val = next_val;
    }

    // Then callee signatures and bodies.
    for (fi, f) in program.functions.iter_mut().enumerate() {
        if ptr_types.keys().any(|&(c, _)| c == fi) {
            let new_slot = split_callee(f, fi, &ptr_types, &short);
            let fn_id = f.id;
            let remapped: Vec<((u32, SlotId), (i64, i64))> = program
                .local_ranges
                .iter()
                .filter_map(|(&(fid, s), &r)| {
                    (fid == fn_id)
                        .then(|| new_slot.get(s as usize).map(|&ns| ((fid, ns), r)))
                        .flatten()
                })
                .collect();
            program.local_ranges.retain(|&(fid, _), _| fid != fn_id);
            program.local_ranges.extend(remapped);
            touched.insert(fi);
        }
    }

    for fi in touched {
        let has_bcl = program.functions[fi]
            .locals
            .iter()
            .any(|l| l.name.starts_with("__bcl_"));
        if has_bcl {
            crate::opt::dce(&mut program.functions[fi]);
        } else {
            run_cleanup_loop(&mut program.functions[fi], cfg);
        }
    }
}

fn split_callee(
    f: &mut IrFunction,
    fi: usize,
    ptr_types: &HashMap<(usize, usize), IrType>,
    short: &HashMap<(usize, usize), bool>,
) -> Vec<SlotId> {
    // Old slot -> new slot. A split slot's `len` follows its `ptr` at `new + 1`.
    let mut new_slot = Vec::with_capacity(f.locals.len());
    let mut split: HashMap<SlotId, (IrType, IrType)> = HashMap::new();
    let mut locals: Vec<LocalSlot> = Vec::with_capacity(f.locals.len() + ptr_types.len());
    let old_param_count = f.param_count;
    for (s, local) in std::mem::take(&mut f.locals).into_iter().enumerate() {
        let id = locals.len() as SlotId;
        new_slot.push(id);
        let Some(ptr_ty) = ptr_types.get(&(fi, s)).filter(|_| s < old_param_count) else {
            locals.push(LocalSlot { id, ..local });
            continue;
        };
        let len_ty = IrType::Int(if short[&(fi, s)] {
            IntType::U8
        } else {
            IntType::U16
        });
        split.insert(s as SlotId, (ptr_ty.clone(), len_ty.clone()));
        locals.push(LocalSlot {
            id,
            name: format!("{}.ptr", local.name),
            ty: ptr_ty.clone(),
            mutable: false,
        });
        locals.push(LocalSlot {
            id: id + 1,
            name: format!("{}.len", local.name),
            ty: len_ty,
            mutable: false,
        });
        f.param_count += 1;
    }
    f.locals = locals;

    let mut addrs: HashMap<ValueId, SlotId> = HashMap::new();
    for inst in f.blocks.iter().flat_map(|b| &b.insts) {
        if let IrInst::AddrLocal { dst, slot } = inst
            && split.contains_key(slot)
        {
            addrs.insert(*dst, *slot);
        }
    }

    let mut next_val = f.next_val;
    let mut fresh = || {
        let v = next_val;
        next_val += 1;
        v
    };
    for bb in &mut f.blocks {
        let mut out = Vec::with_capacity(bb.insts.len());
        for mut inst in std::mem::take(&mut bb.insts) {
            let whole_read = match &inst {
                IrInst::LoadLocal { dst, slot, .. } if split.contains_key(slot) => {
                    Some((*dst, *slot))
                }
                IrInst::LoadPtr { dst, addr, .. } => addrs.get(addr).map(|&s| (*dst, s)),
                IrInst::AddrLocal { dst, .. } if addrs.contains_key(dst) => continue,
                _ => None,
            };
            if let Some((dst, old)) = whole_read {
                let (ptr_ty, len_ty) = split[&old].clone();
                let slot = new_slot[old as usize];
                let slice_ty = match &ptr_ty {
                    IrType::Ref { mutable, inner } => match inner.as_ref() {
                        IrType::Array { elem, .. } => IrType::Slice {
                            mutable: *mutable,
                            elem: elem.clone(),
                        },
                        _ => unreachable!("split slice pointer refers to an unsized array"),
                    },
                    _ => unreachable!("split slice pointer is a reference"),
                };
                let ptr = fresh();
                out.push(IrInst::LoadLocal {
                    dst: ptr,
                    slot,
                    ty: ptr_ty,
                });
                let mut len = fresh();
                out.push(IrInst::LoadLocal {
                    dst: len,
                    slot: slot + 1,
                    ty: len_ty.clone(),
                });
                if len_ty == IrType::Int(IntType::U8) {
                    let wide = fresh();
                    out.push(IrInst::Cast {
                        dst: wide,
                        val: len,
                        from_ty: len_ty,
                        to_ty: IrType::Int(IntType::U16),
                    });
                    len = wide;
                }
                out.push(IrInst::MakeSlice {
                    dst,
                    ptr,
                    len,
                    ty: slice_ty,
                });
                continue;
            }
            if let IrInst::LoadLocal { slot, .. }
            | IrInst::StoreLocal { slot, .. }
            | IrInst::AddrLocal { slot, .. } = &mut inst
                && let Some(&n) = new_slot.get(*slot as usize)
            {
                *slot = n;
            }
            out.push(inst);
        }
        bb.insts = out;
    }
    f.next_val = next_val;
    new_slot
}

/// #893: Scalarizes read-only 1-byte and 2-byte aggregate (`Struct`/`Bits`/`Array`) reference
/// parameters of private functions into `u8`/`u16` scalar parameters passed in registers,
/// eliminating caller RAM temporaries, 16-bit address materialization, and callee `(hl)` loads.
pub fn scalarize_small_ref_params(program: &mut IrProgram, opt_config: &OptConfig) {
    let mut fixed = fixed_signature_fns(program);
    for (i, f) in program.functions.iter().enumerate() {
        if f.blocks.is_empty() || opt_config.excluded_private_fns.contains(&f.id) {
            fixed.insert(i);
        }
    }

    // 1. Find candidate `(fn_idx, param_idx, scalar_ty, ptr_vals)` per function.
    // `ptr_vals` maps SSA `ValueId`s (from `LoadLocal(param_idx)` + `FieldAddr`) to byte offsets.
    struct ParamPlan {
        param_idx: usize,
        scalar_ty: IrType,
        ptr_vals: HashMap<ValueId, u16>,
    }

    let mut fn_plans: HashMap<u32, Vec<ParamPlan>> = HashMap::new();

    for (fi, f) in program.functions.iter().enumerate() {
        if fixed.contains(&fi) || f.param_count == 0 {
            continue;
        }
        let mut plans = Vec::new();
        for param_idx in 0..f.param_count {
            let Some(local) = f.locals.get(param_idx) else {
                continue;
            };
            let IrType::Ref {
                mutable: false,
                inner,
            } = &local.ty
            else {
                continue;
            };
            if !inner.is_aggregate() {
                continue;
            }
            let sz = program.type_size(inner);
            let scalar_ty = match sz {
                1 => IrType::Int(IntType::U8),
                2 => IrType::Int(IntType::U16),
                _ => continue,
            };

            let slot_id = param_idx as SlotId;
            let mut ptr_vals: HashMap<ValueId, u16> = HashMap::new();
            let mut ok = true;

            for bb in &f.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::StoreLocal { slot, .. } | IrInst::AddrLocal { slot, .. }
                            if *slot == slot_id =>
                        {
                            ok = false;
                            break;
                        }
                        IrInst::LoadLocal { dst, slot, .. } if *slot == slot_id => {
                            ptr_vals.insert(*dst, 0);
                        }
                        _ => {}
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                continue;
            }

            // Propagate through `FieldAddr` chains.
            loop {
                let mut added = false;
                for bb in &f.blocks {
                    for inst in &bb.insts {
                        if let IrInst::FieldAddr {
                            dst,
                            base,
                            byte_offset,
                            ..
                        } = inst
                            && let Some(&base_off) = ptr_vals.get(base)
                            && !ptr_vals.contains_key(dst)
                        {
                            ptr_vals.insert(*dst, base_off.wrapping_add(*byte_offset));
                            added = true;
                        }
                    }
                }
                if !added {
                    break;
                }
            }

            // Verify every use of `ptr_vals` is only `FieldAddr` or non-volatile in-bounds `LoadPtr`.
            for bb in &f.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::FieldAddr { base, .. } if ptr_vals.contains_key(base) => {}
                        IrInst::LoadPtr {
                            addr,
                            ty,
                            volatile: false,
                            ..
                        } if ptr_vals.contains_key(addr) => {
                            let off = ptr_vals[addr];
                            let load_sz = program.type_size(ty);
                            let supported_ty = matches!(
                                ty,
                                IrType::Bool
                                    | IrType::Int(
                                        IntType::U8 | IntType::I8 | IntType::U16 | IntType::I16
                                    )
                                    | IrType::Enum { .. }
                            );
                            if !supported_ty || load_sz == 0 || off.saturating_add(load_sz) > sz {
                                ok = false;
                                break;
                            }
                        }
                        _ => {
                            inst.for_each_use(|v| {
                                if ptr_vals.contains_key(&v) {
                                    ok = false;
                                }
                            });
                            if !ok {
                                break;
                            }
                        }
                    }
                }
                if !ok {
                    break;
                }
                if matches!(
                    bb.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if ptr_vals.contains_key(&v)
                ) {
                    ok = false;
                    break;
                }
            }
            if ok {
                plans.push(ParamPlan {
                    param_idx,
                    scalar_ty,
                    ptr_vals,
                });
            }
        }
        if !plans.is_empty() {
            fn_plans.insert(f.id, plans);
        }
    }

    if fn_plans.is_empty() {
        return;
    }

    // 2. Verify all call sites pass a non-escaping `AddrLocal(tmp)` so loading at the call site
    // cannot observe aliasing mutations inside the callee.
    let mut rejected: HashSet<(u32, usize)> = HashSet::new();
    for caller in &program.functions {
        let mut addr_of_local: HashMap<ValueId, SlotId> = HashMap::new();
        for bb in &caller.blocks {
            for inst in &bb.insts {
                if let IrInst::AddrLocal { dst, slot } = inst {
                    addr_of_local.insert(*dst, *slot);
                }
            }
        }
        // Track local slots whose address escapes into memory, globals, externs, or indirect calls.
        let mut escaped_slots: HashSet<SlotId> = HashSet::new();
        let mut derived: HashMap<ValueId, SlotId> = addr_of_local.clone();
        loop {
            let mut added = false;
            for bb in &caller.blocks {
                for inst in &bb.insts {
                    if let IrInst::FieldAddr { dst, base, .. }
                    | IrInst::IndexAddr { dst, base, .. }
                    | IrInst::Cast { dst, val: base, .. } = inst
                        && let Some(&s) = derived.get(base)
                        && !derived.contains_key(dst)
                    {
                        derived.insert(*dst, s);
                        added = true;
                    }
                }
            }
            if !added {
                break;
            }
        }
        for bb in &caller.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::FieldAddr { .. }
                    | IrInst::IndexAddr { .. }
                    | IrInst::Cast { .. }
                    | IrInst::LoadPtr { .. }
                    | IrInst::MemSet { .. }
                    | IrInst::MemCopy { .. }
                    | IrInst::MemFill { .. } => {}
                    IrInst::StorePtr { val, .. } => {
                        if let Some(&s) = derived.get(val) {
                            escaped_slots.insert(s);
                        }
                    }
                    IrInst::Call { func, args, .. } => {
                        for (ai, &a) in args.iter().enumerate() {
                            if let Some(&s) = derived.get(&a) {
                                let is_cand = fn_plans
                                    .get(func)
                                    .is_some_and(|ps| ps.iter().any(|p| p.param_idx == ai));
                                if !is_cand {
                                    escaped_slots.insert(s);
                                }
                            }
                        }
                    }
                    _ => {
                        inst.for_each_use(|v| {
                            if let Some(&s) = derived.get(&v) {
                                escaped_slots.insert(s);
                            }
                        });
                    }
                }
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && let Some(&s) = derived.get(&v)
            {
                escaped_slots.insert(s);
            }
        }

        for bb in &caller.blocks {
            for inst in &bb.insts {
                if let IrInst::Call { func, args, .. } = inst
                    && let Some(plans) = fn_plans.get(func)
                {
                    for plan in plans {
                        let ok = args
                            .get(plan.param_idx)
                            .and_then(|a| addr_of_local.get(a))
                            .is_some_and(|&slot| {
                                !escaped_slots.contains(&slot)
                                    && args.iter().enumerate().all(|(j, other)| {
                                        j == plan.param_idx || derived.get(other) != Some(&slot)
                                    })
                            });
                        if !ok {
                            rejected.insert((*func, plan.param_idx));
                        }
                    }
                }
            }
        }
    }

    for (&fid, plans) in &mut fn_plans {
        plans.retain(|p| !rejected.contains(&(fid, p.param_idx)));
    }
    fn_plans.retain(|_, ps| !ps.is_empty());
    if fn_plans.is_empty() {
        return;
    }

    let mut dirty_fns: HashSet<usize> = HashSet::new();

    // 3. Rewrite callees.
    for (fi, f) in program.functions.iter_mut().enumerate() {
        let Some(plans) = fn_plans.get(&f.id) else {
            continue;
        };
        dirty_fns.insert(fi);
        let mut val_to_plan: HashMap<ValueId, (SlotId, IrType, u16)> = HashMap::new();
        for p in plans {
            f.locals[p.param_idx].ty = p.scalar_ty.clone();
            for (&vid, &off) in &p.ptr_vals {
                val_to_plan.insert(vid, (p.param_idx as SlotId, p.scalar_ty.clone(), off));
            }
        }
        let mut next_val = f.next_val;
        let mut fresh = || {
            let v = next_val;
            next_val += 1;
            v
        };
        for bb in &mut f.blocks {
            let mut out = Vec::with_capacity(bb.insts.len());
            for inst in std::mem::take(&mut bb.insts) {
                match &inst {
                    IrInst::LoadLocal { dst, .. } | IrInst::FieldAddr { dst, .. }
                        if val_to_plan.contains_key(dst) =>
                    {
                        continue;
                    }
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        ty,
                        volatile: false,
                    } if val_to_plan.contains_key(addr) => {
                        let (slot, scalar_ty, off) = val_to_plan[addr].clone();
                        let dst = *dst;
                        let ty = ty.clone();
                        if off == 0 && ty == scalar_ty {
                            out.push(IrInst::LoadLocal {
                                dst,
                                slot,
                                ty: scalar_ty,
                            });
                            continue;
                        }
                        let mut cur = fresh();
                        out.push(IrInst::LoadLocal {
                            dst: cur,
                            slot,
                            ty: scalar_ty.clone(),
                        });
                        if off == 1 {
                            let c8 = fresh();
                            let shifted = fresh();
                            out.push(IrInst::ConstInt {
                                dst: c8,
                                ty: scalar_ty.clone(),
                                val: 8,
                            });
                            out.push(IrInst::BinOp {
                                dst: shifted,
                                op: crate::IrBinOp::Shr,
                                mode: crate::ArithMode::Wrapping,
                                ty: scalar_ty.clone(),
                                lhs: cur,
                                rhs: c8,
                                site_id: 0,
                            });
                            cur = shifted;
                        }
                        if ty == IrType::Bool {
                            let u8_ty = IrType::Int(IntType::U8);
                            let byte_val = if scalar_ty == u8_ty {
                                cur
                            } else {
                                let narrowed = fresh();
                                out.push(IrInst::Cast {
                                    dst: narrowed,
                                    val: cur,
                                    from_ty: scalar_ty,
                                    to_ty: u8_ty.clone(),
                                });
                                narrowed
                            };
                            let zero = fresh();
                            out.push(IrInst::ConstInt {
                                dst: zero,
                                ty: u8_ty.clone(),
                                val: 0,
                            });
                            out.push(IrInst::BinOp {
                                dst,
                                op: crate::IrBinOp::Ne,
                                mode: crate::ArithMode::Wrapping,
                                ty: u8_ty,
                                lhs: byte_val,
                                rhs: zero,
                                site_id: 0,
                            });
                        } else if ty == scalar_ty {
                            // `off == 1` with `ty == scalar_ty` is unreachable since `off + sz <= sz`.
                            out.push(IrInst::Cast {
                                dst,
                                val: cur,
                                from_ty: scalar_ty,
                                to_ty: ty,
                            });
                        } else {
                            out.push(IrInst::Cast {
                                dst,
                                val: cur,
                                from_ty: scalar_ty,
                                to_ty: ty,
                            });
                        }
                        continue;
                    }
                    _ => {}
                }
                out.push(inst);
            }
            bb.insts = out;
        }
        f.next_val = next_val;
    }

    // 4. Rewrite call sites in all callers.
    for (ci, caller) in program.functions.iter_mut().enumerate() {
        let mut changed = false;
        let mut next_val = caller.next_val;
        for bb in &mut caller.blocks {
            let mut out = Vec::with_capacity(bb.insts.len());
            for mut inst in std::mem::take(&mut bb.insts) {
                if let IrInst::Call { func, args, .. } = &mut inst
                    && let Some(plans) = fn_plans.get(func)
                {
                    for p in plans {
                        let old_addr = args[p.param_idx];
                        let loaded = next_val;
                        next_val += 1;
                        out.push(IrInst::LoadPtr {
                            dst: loaded,
                            addr: old_addr,
                            ty: p.scalar_ty.clone(),
                            volatile: false,
                        });
                        args[p.param_idx] = loaded;
                        changed = true;
                    }
                }
                out.push(inst);
            }
            bb.insts = out;
        }
        caller.next_val = next_val;
        if changed {
            dirty_fns.insert(ci);
        }
    }

    // 5. Run cleanup loop on modified callers & callees to forward literal stores and DCE temps.
    for fi in dirty_fns {
        run_cleanup_loop(&mut program.functions[fi], opt_config);
    }
}
