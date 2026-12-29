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
            || f.is_isr_root()
            || f.is_fixed_abi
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
            split_callee(f, fi, &ptr_types, &short);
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
        locals.push(LocalSlot::new(
            id,
            format!("{}.ptr", local.name),
            ptr_ty.clone(),
            false,
        ));
        locals.push(LocalSlot::new(
            id + 1,
            format!("{}.len", local.name),
            len_ty,
            false,
        ));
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

/// #975: Scalarizes 1-byte and 2-byte aggregate return values (`__sret: &mut T`) of private
/// functions into direct `u8`/`u16` scalar return values passed in registers, eliminating
/// caller `__sret_tmp` RAM frames and callee indirect pointer stores.
pub fn scalarize_small_sret(program: &mut IrProgram, opt_config: &OptConfig) {
    let mut fixed = fixed_signature_fns(program);
    for (i, f) in program.functions.iter().enumerate() {
        if f.blocks.is_empty() || opt_config.excluded_private_fns.contains(&f.id) {
            fixed.insert(i);
        }
    }

    struct SretPlan {
        sret_idx: usize,
        size: u16,
        scalar_ty: IrType,
        ptr_vals: HashMap<ValueId, u16>,
    }

    // 1. Identify eligible private functions returning 1-2 B aggregates via trailing `__sret`.
    let mut plans: HashMap<u32, SretPlan> = HashMap::new();
    for (fi, f) in program.functions.iter().enumerate() {
        if fixed.contains(&fi) || f.ret_ty != IrType::Unit || f.param_count == 0 {
            continue;
        }
        let sret_idx = f.param_count - 1;
        let local = &f.locals[sret_idx];
        if local.name != "__sret" {
            continue;
        }
        let IrType::Ref {
            mutable: true,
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

        let sret_slot = sret_idx as SlotId;
        let mut ptr_vals: HashMap<ValueId, u16> = HashMap::new();
        let mut ok = true;
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::StoreLocal { slot, .. } | IrInst::AddrLocal { slot, .. }
                        if *slot == sret_slot =>
                    {
                        ok = false;
                        break;
                    }
                    IrInst::LoadLocal { dst, slot, .. } if *slot == sret_slot => {
                        ptr_vals.insert(*dst, 0);
                    }
                    _ => {}
                }
            }
            if !ok {
                break;
            }
        }
        if !ok || ptr_vals.is_empty() {
            continue;
        }

        loop {
            let mut added = false;
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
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

        let is_supported_scalar = |ty: &IrType| {
            matches!(
                ty,
                IrType::Bool
                    | IrType::Int(IntType::U8 | IntType::I8 | IntType::U16 | IntType::I16)
                    | IrType::Enum { .. }
            )
        };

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
                        if !is_supported_scalar(ty)
                            || load_sz == 0
                            || off.saturating_add(load_sz) > sz
                        {
                            ok = false;
                            break;
                        }
                    }
                    IrInst::StorePtr {
                        addr,
                        val,
                        ty,
                        volatile: false,
                    } if ptr_vals.contains_key(addr) && !ptr_vals.contains_key(val) => {
                        let off = ptr_vals[addr];
                        let store_sz = program.type_size(ty);
                        if !is_supported_scalar(ty)
                            || store_sz == 0
                            || off.saturating_add(store_sz) > sz
                        {
                            ok = false;
                            break;
                        }
                    }
                    IrInst::MemCopy {
                        dst_addr,
                        src_addr,
                        len,
                    } if ptr_vals.contains_key(dst_addr) && !ptr_vals.contains_key(src_addr) => {
                        if ptr_vals[dst_addr] != 0 || *len != sz {
                            ok = false;
                            break;
                        }
                    }
                    IrInst::MemSet { dst_addr, val, len }
                        if ptr_vals.contains_key(dst_addr) && !ptr_vals.contains_key(val) =>
                    {
                        let off = ptr_vals[dst_addr];
                        if *len == 0 || off.saturating_add(*len) > sz {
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
            plans.insert(
                f.id,
                SretPlan {
                    sret_idx,
                    size: sz,
                    scalar_ty,
                    ptr_vals,
                },
            );
        }
    }
    if plans.is_empty() {
        return;
    }

    // 2. Verify every call site matches the expected `dst == None` + trailing `__sret` shape.
    let mut rejected: HashSet<u32> = HashSet::new();
    for caller in &program.functions {
        for bb in &caller.blocks {
            for inst in &bb.insts {
                if let IrInst::Call {
                    dst, func, args, ..
                } = inst
                    && let Some(plan) = plans.get(func)
                    && (dst.is_some() || args.len() != plan.sret_idx + 1)
                {
                    rejected.insert(*func);
                }
            }
        }
    }
    plans.retain(|fid, _| !rejected.contains(fid));
    if plans.is_empty() {
        return;
    }

    let mut dirty_fns: HashSet<usize> = HashSet::new();

    // Helper: coerce a 1-2B scalar `val` of type `ty` into an unsigned value of `scalar_ty`
    // (zero-extending 1B signed values rather than sign-extending when packing into `u16`).
    let coerce_to_scalar = |out: &mut Vec<IrInst>,
                            fresh: &mut dyn FnMut() -> ValueId,
                            val: ValueId,
                            ty: &IrType,
                            scalar_ty: &IrType|
     -> ValueId {
        let u8_ty = IrType::Int(IntType::U8);
        if ty == scalar_ty {
            return val;
        }
        if *ty == IrType::Bool {
            let b = fresh();
            out.push(IrInst::Cast {
                dst: b,
                val,
                from_ty: IrType::Bool,
                to_ty: u8_ty.clone(),
            });
            if *scalar_ty == u8_ty {
                return b;
            }
            let w = fresh();
            out.push(IrInst::Cast {
                dst: w,
                val: b,
                from_ty: u8_ty,
                to_ty: scalar_ty.clone(),
            });
            return w;
        }
        let val_sz = match ty {
            IrType::Int(it) | IrType::Enum { repr: it, .. } => it.byte_size(),
            _ => 1,
        };
        if val_sz == 1 && *scalar_ty != u8_ty {
            let b = if *ty == u8_ty {
                val
            } else {
                let t = fresh();
                out.push(IrInst::Cast {
                    dst: t,
                    val,
                    from_ty: ty.clone(),
                    to_ty: u8_ty.clone(),
                });
                t
            };
            let w = fresh();
            out.push(IrInst::Cast {
                dst: w,
                val: b,
                from_ty: u8_ty,
                to_ty: scalar_ty.clone(),
            });
            return w;
        }
        let c = fresh();
        out.push(IrInst::Cast {
            dst: c,
            val,
            from_ty: ty.clone(),
            to_ty: scalar_ty.clone(),
        });
        c
    };

    // Helper: write a 1-byte value (`uval` already in `u16` range `0..=255`) into byte `off` of `ret_slot`.
    let emit_store_byte_into_u16 = |out: &mut Vec<IrInst>,
                                    fresh: &mut dyn FnMut() -> ValueId,
                                    slot: SlotId,
                                    off: u16,
                                    uval: ValueId| {
        let u16_ty = IrType::Int(IntType::U16);
        let cur = fresh();
        out.push(IrInst::LoadLocal {
            dst: cur,
            slot,
            ty: u16_ty.clone(),
        });
        let mask_c = fresh();
        out.push(IrInst::ConstInt {
            dst: mask_c,
            ty: u16_ty.clone(),
            val: if off == 0 { 0xFF00 } else { 0x00FF },
        });
        let cleared = fresh();
        out.push(IrInst::BinOp {
            dst: cleared,
            op: crate::IrBinOp::BitAnd,
            mode: crate::ArithMode::Wrapping,
            ty: u16_ty.clone(),
            lhs: cur,
            rhs: mask_c,
            site_id: 0,
        });
        let shifted = if off == 1 {
            let c8 = fresh();
            out.push(IrInst::ConstInt {
                dst: c8,
                ty: u16_ty.clone(),
                val: 8,
            });
            let s = fresh();
            out.push(IrInst::BinOp {
                dst: s,
                op: crate::IrBinOp::Shl,
                mode: crate::ArithMode::Wrapping,
                ty: u16_ty.clone(),
                lhs: uval,
                rhs: c8,
                site_id: 0,
            });
            s
        } else {
            uval
        };
        let merged = fresh();
        out.push(IrInst::BinOp {
            dst: merged,
            op: crate::IrBinOp::BitOr,
            mode: crate::ArithMode::Wrapping,
            ty: u16_ty.clone(),
            lhs: cleared,
            rhs: shifted,
            site_id: 0,
        });
        out.push(IrInst::StoreLocal {
            slot,
            val: merged,
            ty: u16_ty,
        });
    };

    // 3. Rewrite callees: convert trailing `__sret` into a local `ret_slot` and return it.
    let structs = program.structs.clone();
    let machines = program.machines.clone();
    let data_layout = program.data_layout();
    let type_sz = |ty: &IrType| ty.byte_size_with_layout(&structs, &machines, data_layout);

    for (fi, f) in program.functions.iter_mut().enumerate() {
        let Some(plan) = plans.get(&f.id) else {
            continue;
        };
        dirty_fns.insert(fi);
        let ret_slot = plan.sret_idx as SlotId;
        f.param_count -= 1;
        f.ret_ty = plan.scalar_ty.clone();
        f.locals[plan.sret_idx].name = "__sret_val".into();
        f.locals[plan.sret_idx].ty = plan.scalar_ty.clone();
        f.locals[plan.sret_idx].mutable = true;
        f.locals[plan.sret_idx].range = None;

        let mut next_val = f.next_val;
        let mut fresh = || {
            let v = next_val;
            next_val += 1;
            v
        };

        for (bi, bb) in f.blocks.iter_mut().enumerate() {
            let mut out = Vec::with_capacity(bb.insts.len() + 4);
            if bi == 0 {
                let z = fresh();
                out.push(IrInst::ConstInt {
                    dst: z,
                    ty: plan.scalar_ty.clone(),
                    val: 0,
                });
                out.push(IrInst::StoreLocal {
                    slot: ret_slot,
                    val: z,
                    ty: plan.scalar_ty.clone(),
                });
            }
            for inst in std::mem::take(&mut bb.insts) {
                match &inst {
                    IrInst::LoadLocal { dst, .. } | IrInst::FieldAddr { dst, .. }
                        if plan.ptr_vals.contains_key(dst) =>
                    {
                        continue;
                    }
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        ty,
                        volatile: false,
                    } if plan.ptr_vals.contains_key(addr) => {
                        let off = plan.ptr_vals[addr];
                        emit_extract_from_scalar_slot(
                            &mut out,
                            &mut fresh,
                            *dst,
                            ret_slot,
                            &plan.scalar_ty,
                            off,
                            ty,
                        );
                        continue;
                    }
                    IrInst::StorePtr {
                        addr,
                        val,
                        ty,
                        volatile: false,
                    } if plan.ptr_vals.contains_key(addr) => {
                        let off = plan.ptr_vals[addr];
                        let store_sz = type_sz(ty);
                        let uval =
                            coerce_to_scalar(&mut out, &mut fresh, *val, ty, &plan.scalar_ty);
                        if off == 0 && store_sz == plan.size {
                            out.push(IrInst::StoreLocal {
                                slot: ret_slot,
                                val: uval,
                                ty: plan.scalar_ty.clone(),
                            });
                        } else {
                            emit_store_byte_into_u16(&mut out, &mut fresh, ret_slot, off, uval);
                        }
                        continue;
                    }
                    IrInst::MemCopy {
                        dst_addr, src_addr, ..
                    } if plan.ptr_vals.contains_key(dst_addr) => {
                        let tmp = fresh();
                        out.push(IrInst::LoadPtr {
                            dst: tmp,
                            addr: *src_addr,
                            ty: plan.scalar_ty.clone(),
                            volatile: false,
                        });
                        out.push(IrInst::StoreLocal {
                            slot: ret_slot,
                            val: tmp,
                            ty: plan.scalar_ty.clone(),
                        });
                        continue;
                    }
                    IrInst::MemSet { dst_addr, val, len }
                        if plan.ptr_vals.contains_key(dst_addr) =>
                    {
                        let off = plan.ptr_vals[dst_addr];
                        let u8_ty = IrType::Int(IntType::U8);
                        if plan.size == 1 {
                            out.push(IrInst::StoreLocal {
                                slot: ret_slot,
                                val: *val,
                                ty: u8_ty,
                            });
                        } else {
                            let u16_ty = IrType::Int(IntType::U16);
                            let lo = fresh();
                            out.push(IrInst::Cast {
                                dst: lo,
                                val: *val,
                                from_ty: u8_ty,
                                to_ty: u16_ty.clone(),
                            });
                            if *len == 2 {
                                let c8 = fresh();
                                out.push(IrInst::ConstInt {
                                    dst: c8,
                                    ty: u16_ty.clone(),
                                    val: 8,
                                });
                                let hi = fresh();
                                out.push(IrInst::BinOp {
                                    dst: hi,
                                    op: crate::IrBinOp::Shl,
                                    mode: crate::ArithMode::Wrapping,
                                    ty: u16_ty.clone(),
                                    lhs: lo,
                                    rhs: c8,
                                    site_id: 0,
                                });
                                let both = fresh();
                                out.push(IrInst::BinOp {
                                    dst: both,
                                    op: crate::IrBinOp::BitOr,
                                    mode: crate::ArithMode::Wrapping,
                                    ty: u16_ty.clone(),
                                    lhs: lo,
                                    rhs: hi,
                                    site_id: 0,
                                });
                                out.push(IrInst::StoreLocal {
                                    slot: ret_slot,
                                    val: both,
                                    ty: u16_ty,
                                });
                            } else {
                                emit_store_byte_into_u16(&mut out, &mut fresh, ret_slot, off, lo);
                            }
                        }
                        continue;
                    }
                    _ => {}
                }
                out.push(inst);
            }
            if matches!(bb.term, Terminator::Return(None)) {
                let rv = fresh();
                out.push(IrInst::LoadLocal {
                    dst: rv,
                    slot: ret_slot,
                    ty: plan.scalar_ty.clone(),
                });
                bb.term = Terminator::Return(Some(rv));
            }
            bb.insts = out;
        }
        f.next_val = next_val;
    }

    // 4. Rewrite call sites: drop trailing `__sret` arg, capture returned scalar, store to dst.
    for (ci, caller) in program.functions.iter_mut().enumerate() {
        let mut changed = false;
        let mut next_val = caller.next_val;
        for bb in &mut caller.blocks {
            let mut out = Vec::with_capacity(bb.insts.len());
            for mut inst in std::mem::take(&mut bb.insts) {
                let mut post_store = None;
                if let IrInst::Call {
                    dst, func, args, ..
                } = &mut inst
                    && let Some(plan) = plans.get(func)
                {
                    let sret_addr = args.pop().unwrap();
                    let ret_val = next_val;
                    next_val += 1;
                    *dst = Some(ret_val);
                    post_store = Some(IrInst::StorePtr {
                        addr: sret_addr,
                        val: ret_val,
                        ty: plan.scalar_ty.clone(),
                        volatile: false,
                    });
                    changed = true;
                }
                out.push(inst);
                if let Some(st) = post_store {
                    out.push(st);
                }
            }
            bb.insts = out;
        }
        caller.next_val = next_val;
        if changed {
            dirty_fns.insert(ci);
        }
    }

    for fi in dirty_fns {
        run_cleanup_loop(&mut program.functions[fi], opt_config);
    }
}

fn emit_extract_from_scalar_slot(
    out: &mut Vec<IrInst>,
    fresh: &mut dyn FnMut() -> ValueId,
    dst: ValueId,
    slot: SlotId,
    scalar_ty: &IrType,
    off: u16,
    ty: &IrType,
) {
    if off == 0 && ty == scalar_ty {
        out.push(IrInst::LoadLocal {
            dst,
            slot,
            ty: scalar_ty.clone(),
        });
        return;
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
    if *ty == IrType::Bool {
        let u8_ty = IrType::Int(IntType::U8);
        let byte_val = if *scalar_ty == u8_ty {
            cur
        } else {
            let narrowed = fresh();
            out.push(IrInst::Cast {
                dst: narrowed,
                val: cur,
                from_ty: scalar_ty.clone(),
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
    } else {
        out.push(IrInst::Cast {
            dst,
            val: cur,
            from_ty: scalar_ty.clone(),
            to_ty: ty.clone(),
        });
    }
}

fn inst_may_write_memory(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::StorePtr { .. }
            | IrInst::MemSet { .. }
            | IrInst::MemCopy { .. }
            | IrInst::MemFill { .. }
            | IrInst::Call { .. }
            | IrInst::ExternCall { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::InlineAsm(_)
            | IrInst::StateTransition { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::PoolAlloc { .. }
            | IrInst::PoolFree { .. }
            | IrInst::PortOut { .. }
            | IrInst::PortIn { .. }
            | IrInst::PortBitOut { .. }
            | IrInst::PortBitIn { .. }
    )
}

/// Returns `true` iff no `LoadPtr` from `ptr_vals` in `f` can be reached along any path from
/// `bb0` after a memory-writing instruction (making eager load at the call site 100% alias-safe).
fn all_param_loads_precede_any_write(f: &IrFunction, ptr_vals: &HashMap<ValueId, u16>) -> bool {
    let mut bb_idx: HashMap<u32, usize> = HashMap::with_capacity(f.blocks.len());
    for (bi, bb) in f.blocks.iter().enumerate() {
        bb_idx.insert(bb.id, bi);
    }
    let nb = f.blocks.len();
    let mut dirty_in = vec![false; nb];
    let mut dirty_out = vec![false; nb];
    let mut block_writes = vec![false; nb];
    for (bi, bb) in f.blocks.iter().enumerate() {
        block_writes[bi] = bb.insts.iter().any(inst_may_write_memory);
    }
    for _ in 0..nb.saturating_add(1) {
        let mut changed = false;
        for (bi, bb) in f.blocks.iter().enumerate() {
            let out_d = dirty_in[bi] || block_writes[bi];
            if out_d != dirty_out[bi] {
                dirty_out[bi] = out_d;
                changed = true;
            }
            if out_d {
                bb.term.for_each_succ(|s| {
                    if let Some(&si) = bb_idx.get(&s)
                        && !dirty_in[si]
                    {
                        dirty_in[si] = true;
                        changed = true;
                    }
                });
            }
        }
        if !changed {
            break;
        }
    }
    for (bi, bb) in f.blocks.iter().enumerate() {
        let mut seen_write = dirty_in[bi];
        for inst in &bb.insts {
            if let IrInst::LoadPtr { addr, .. } = inst
                && ptr_vals.contains_key(addr)
                && seen_write
            {
                return false;
            }
            if inst_may_write_memory(inst) {
                seen_write = true;
            }
        }
    }
    true
}

/// #893 / #975: Scalarizes read-only 1-byte and 2-byte aggregate (`Struct`/`Bits`/`Array`)
/// reference parameters of private functions into `u8`/`u16` scalar parameters passed in
/// registers, eliminating caller RAM temporaries, 16-bit address materialization, and callee
/// `(hl)` loads.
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
        reads_before_any_write: bool,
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
                let reads_before_any_write = all_param_loads_precede_any_write(f, &ptr_vals);
                plans.push(ParamPlan {
                    param_idx,
                    scalar_ty,
                    ptr_vals,
                    reads_before_any_write,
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

    // 2. Verify all call sites pass a non-volatile, alias-safe address (#975):
    //    - Any non-volatile address (including `FieldAddr`/`IndexAddr`/`AddrGlobal`/`LoadLocal`)
    //      is alias-safe when all callee loads of this param precede any write in the callee;
    //    - Otherwise, allow unescaped local slots (including derived sub-field addresses) or
    //      immutable/ROM globals.
    let mut rejected: HashSet<(u32, usize)> = HashSet::new();
    for caller in &program.functions {
        let mut addr_of_local: HashMap<ValueId, SlotId> = HashMap::new();
        let mut derived_global: HashMap<ValueId, u32> = HashMap::new();
        let mut volatile_derived: HashSet<ValueId> = HashSet::new();
        for bb in &caller.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrLocal { dst, slot } => {
                        addr_of_local.insert(*dst, *slot);
                    }
                    IrInst::AddrGlobal { dst, global } => {
                        derived_global.insert(*dst, *global);
                        if program
                            .globals
                            .get(*global as usize)
                            .is_some_and(|g| g.volatile)
                        {
                            volatile_derived.insert(*dst);
                        }
                    }
                    IrInst::LoadLocal { dst, ty, .. } | IrInst::LoadPtr { dst, ty, .. }
                        if matches!(ty, IrType::VolatileRef { .. }) =>
                    {
                        volatile_derived.insert(*dst);
                    }
                    _ => {}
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
                    {
                        if let Some(&s) = derived.get(base)
                            && !derived.contains_key(dst)
                        {
                            derived.insert(*dst, s);
                            added = true;
                        }
                        if let Some(&g) = derived_global.get(base)
                            && !derived_global.contains_key(dst)
                        {
                            derived_global.insert(*dst, g);
                            added = true;
                        }
                        if volatile_derived.contains(base) && volatile_derived.insert(*dst) {
                            added = true;
                        }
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
                        let ok = args.get(plan.param_idx).is_some_and(|a| {
                            if volatile_derived.contains(a) {
                                return false;
                            }
                            if plan.reads_before_any_write {
                                return true;
                            }
                            if let Some(&slot) = derived.get(a)
                                && !escaped_slots.contains(&slot)
                                && args.iter().enumerate().all(|(j, other)| {
                                    j == plan.param_idx || derived.get(other) != Some(&slot)
                                })
                            {
                                return true;
                            }
                            derived_global.get(a).is_some_and(|&gid| {
                                program
                                    .globals
                                    .get(gid as usize)
                                    .is_some_and(|g| !g.mutable || g.in_rom)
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
                        emit_extract_from_scalar_slot(
                            &mut out, &mut fresh, *dst, slot, &scalar_ty, off, ty,
                        );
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;

    fn mk_struct_2b() -> StructDef {
        StructDef {
            name: "Pair".into(),
            fields: vec![
                ("lo".into(), IrType::Int(IntType::I8), 0),
                ("hi".into(), IrType::Int(IntType::U8), 1),
            ],
            size: 2,
            align: 1,
            export_asm_layout: None,
        }
    }

    fn mk_base_program(functions: Vec<IrFunction>, globals: Vec<IrGlobal>) -> IrProgram {
        let mut prog = IrProgram::default();
        prog.structs.push(mk_struct_2b());
        prog.globals = globals;
        prog.functions = functions;
        prog
    }

    #[test]
    fn scalarize_small_sret_rewrites_2b_sret_to_u16_return() {
        let pair_ty = IrType::Struct(0);
        let pair_ref_mut = IrType::Ref {
            mutable: true,
            inner: Box::new(pair_ty.clone()),
        };
        let callee = IrFunction {
            id: 0,
            name: "mk_pair".into(),
            is_pub: false,
            inline_hint: InlineHint::Never,
            param_count: 3,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "a".into(),
                    ty: IrType::Int(IntType::I8),
                    mutable: false,
                    space: None,
                    range: None,
                },
                LocalSlot {
                    id: 1,
                    name: "b".into(),
                    ty: IrType::Int(IntType::U8),
                    mutable: false,
                    space: None,
                    range: None,
                },
                LocalSlot {
                    id: 2,
                    name: "__sret".into(),
                    ty: pair_ref_mut,
                    mutable: false,
                    space: None,
                    range: None,
                },
            ],
            ret_ty: IrType::Unit,
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 2,
                        ty: IrType::Ref {
                            mutable: true,
                            inner: Box::new(pair_ty.clone()),
                        },
                    },
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 0,
                        ty: IrType::Int(IntType::I8),
                    },
                    IrInst::StorePtr {
                        addr: 0,
                        val: 1,
                        ty: IrType::Int(IntType::I8),
                        volatile: false,
                    },
                    IrInst::FieldAddr {
                        dst: 2,
                        base: 0,
                        byte_offset: 1,
                    },
                    IrInst::LoadLocal {
                        dst: 3,
                        slot: 1,
                        ty: IrType::Int(IntType::U8),
                    },
                    IrInst::StorePtr {
                        addr: 2,
                        val: 3,
                        ty: IrType::Int(IntType::U8),
                        volatile: false,
                    },
                ],
                term: Terminator::Return(None),
            }],
            next_val: 4,
            ..IrFunction::default()
        };

        let caller = IrFunction {
            id: 1,
            name: "main".into(),
            is_pub: true,
            param_count: 0,
            locals: vec![LocalSlot {
                id: 0,
                name: "tmp".into(),
                ty: pair_ty,
                mutable: true,
                space: None,
                range: None,
            }],
            ret_ty: IrType::Int(IntType::U8),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        ty: IrType::Int(IntType::I8),
                        val: -3,
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: IrType::Int(IntType::U8),
                        val: 10,
                    },
                    IrInst::AddrLocal { dst: 2, slot: 0 },
                    IrInst::Call {
                        dst: None,
                        func: 0,
                        args: vec![0, 1, 2],
                        site_id: None,
                    },
                    IrInst::LoadPtr {
                        dst: 3,
                        addr: 2,
                        ty: IrType::Int(IntType::U8),
                        volatile: false,
                    },
                ],
                term: Terminator::Return(Some(3)),
            }],
            next_val: 4,
            ..IrFunction::default()
        };

        let mut prog = mk_base_program(vec![callee, caller], vec![]);
        scalarize_small_sret(&mut prog, &OptConfig::default());

        assert_eq!(prog.functions[0].param_count, 2);
        assert_eq!(prog.functions[0].ret_ty, IrType::Int(IntType::U16));
        assert!(matches!(
            prog.functions[0].blocks[0].term,
            Terminator::Return(Some(_))
        ));
        let call = prog.functions[1].blocks[0]
            .insts
            .iter()
            .find(|i| matches!(i, IrInst::Call { .. }))
            .expect("call remains");
        if let IrInst::Call { dst, args, .. } = call {
            assert!(dst.is_some());
            assert_eq!(args.len(), 2);
        }
    }

    #[test]
    fn scalarize_small_ref_params_respects_alias_ordering_on_mutable_global() {
        let pair_ty = IrType::Struct(0);
        let pair_ref = IrType::Ref {
            mutable: false,
            inner: Box::new(pair_ty.clone()),
        };
        let g = IrGlobal {
            name: "G_PAIR".into(),
            ty: pair_ty,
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
        };

        // Callee writes to G_PAIR BEFORE reading `p`: must NOT scalarize mutable-global arg!
        let mutating_callee = IrFunction {
            id: 0,
            name: "mutate_then_read".into(),
            is_pub: false,
            param_count: 1,
            locals: vec![LocalSlot {
                id: 0,
                name: "p".into(),
                ty: pair_ref.clone(),
                mutable: false,
                space: None,
                range: None,
            }],
            ret_ty: IrType::Int(IntType::U8),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::AddrGlobal { dst: 0, global: 0 },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: IrType::Int(IntType::U8),
                        val: 42,
                    },
                    IrInst::StorePtr {
                        addr: 0,
                        val: 1,
                        ty: IrType::Int(IntType::U8),
                        volatile: false,
                    },
                    IrInst::LoadLocal {
                        dst: 2,
                        slot: 0,
                        ty: pair_ref.clone(),
                    },
                    IrInst::LoadPtr {
                        dst: 3,
                        addr: 2,
                        ty: IrType::Int(IntType::U8),
                        volatile: false,
                    },
                ],
                term: Terminator::Return(Some(3)),
            }],
            next_val: 4,
            ..IrFunction::default()
        };

        // Callee reads `p` BEFORE writing to G_PAIR: safe to scalarize mutable-global arg!
        let read_first_callee = IrFunction {
            id: 1,
            name: "read_then_mutate".into(),
            is_pub: false,
            param_count: 1,
            locals: vec![LocalSlot {
                id: 0,
                name: "p".into(),
                ty: pair_ref.clone(),
                mutable: false,
                space: None,
                range: None,
            }],
            ret_ty: IrType::Int(IntType::U8),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: pair_ref.clone(),
                    },
                    IrInst::LoadPtr {
                        dst: 1,
                        addr: 0,
                        ty: IrType::Int(IntType::U8),
                        volatile: false,
                    },
                    IrInst::AddrGlobal { dst: 2, global: 0 },
                    IrInst::StorePtr {
                        addr: 2,
                        val: 1,
                        ty: IrType::Int(IntType::U8),
                        volatile: false,
                    },
                ],
                term: Terminator::Return(Some(1)),
            }],
            next_val: 3,
            ..IrFunction::default()
        };

        let caller = IrFunction {
            id: 2,
            name: "main".into(),
            is_pub: true,
            param_count: 0,
            locals: vec![],
            ret_ty: IrType::Int(IntType::U8),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::AddrGlobal { dst: 0, global: 0 },
                    IrInst::Call {
                        dst: Some(1),
                        func: 0,
                        args: vec![0],
                        site_id: None,
                    },
                    IrInst::Call {
                        dst: Some(2),
                        func: 1,
                        args: vec![0],
                        site_id: None,
                    },
                ],
                term: Terminator::Return(Some(2)),
            }],
            next_val: 3,
            ..IrFunction::default()
        };

        let mut prog = mk_base_program(vec![mutating_callee, read_first_callee, caller], vec![g]);
        scalarize_small_ref_params(&mut prog, &OptConfig::default());

        assert_eq!(
            prog.functions[0].locals[0].ty, pair_ref,
            "write-before-read callee must NOT scalarize aliased mutable global ref"
        );
        assert_eq!(
            prog.functions[1].locals[0].ty,
            IrType::Int(IntType::U16),
            "read-before-write callee MUST scalarize mutable global ref"
        );
    }
}
