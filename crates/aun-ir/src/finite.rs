//! Bounded finite-value proofs. Unknown inputs stay unknown; enum types are never
//! treated as validity guarantees. This also handles sparse discriminants.
use crate::{
    sccp::{self, ConstVal},
    *,
};
use std::collections::{HashMap, HashSet, VecDeque};

type Set = HashSet<ConstVal>;
type Env = HashMap<u32, Set>;
type BitGlobals = HashMap<(u32, u16, u8), Set>;
type PtrParamMap = HashMap<u32, HashMap<u32, (u32, u16)>>;
const LIMIT: usize = 32;

fn singleton(v: ConstVal) -> Set {
    HashSet::from([v])
}

fn int_backing(ty: &IrType) -> Option<IntType> {
    match ty {
        IrType::Int(it) | IrType::Enum { repr: it, .. } => Some(*it),
        _ => None,
    }
}

fn matches_scalar_type(v: ConstVal, ty: &IrType) -> bool {
    match (v, ty) {
        (ConstVal::Int(it1, _), IrType::Int(it2) | IrType::Enum { repr: it2, .. }) => it1 == *it2,
        (ConstVal::Bool(_), IrType::Bool) => true,
        _ => false,
    }
}

/// Evaluates an IR instruction to a bounded finite set of constant values, consulting
/// both full-field `globals` and per-bitmask `bit_globals` (for `#[bits]` struct fields).
#[allow(clippy::too_many_arguments)]
fn eval(
    i: &IrInst,
    env: &Env,
    globals: &HashMap<(u32, u16), Set>,
    bit_globals: &BitGlobals,
    addrs: &HashMap<ValueId, (u32, u16)>,
    defs: &HashMap<ValueId, IrInst>,
    machines: &[MachineDef],
    next: u32,
) -> Option<Set> {
    match i {
        IrInst::ConstInt { ty, val, .. } => {
            let it = int_backing(ty)?;
            Some(singleton(ConstVal::Int(it, *val)))
        }
        IrInst::ConstBool { val, .. } => Some(singleton(ConstVal::Bool(*val))),
        IrInst::StateTag { machine_id, .. } => {
            let mdef = machines.get(*machine_id as usize)?;
            let set: Set = mdef
                .states
                .iter()
                .filter(|st| st.is_leaf)
                .map(|st| ConstVal::Int(IntType::U8, i64::from(st.id)))
                .collect();
            (!set.is_empty() && set.len() <= LIMIT).then_some(set)
        }
        IrInst::LoadLocal { slot, ty, .. } => env.get(&(next + slot)).cloned().or_else(|| {
            matches!(ty, IrType::Bool)
                .then(|| Set::from([ConstVal::Bool(false), ConstVal::Bool(true)]))
        }),
        IrInst::Phi { dst, .. } => env.get(dst).cloned(),
        IrInst::LoadPtr {
            addr,
            ty,
            volatile: false,
            ..
        } => globals
            .get(addrs.get(addr)?)
            .filter(|set| set.iter().all(|v| matches_scalar_type(*v, ty)))
            .cloned(),
        IrInst::Cast {
            val,
            from_ty,
            to_ty,
            ..
        } => env
            .get(val)?
            .iter()
            .map(|v| sccp::eval_cast(from_ty, to_ty, *v))
            .collect(),
        IrInst::Select {
            cond,
            true_val,
            false_val,
            ..
        } => {
            if let Some(cs) = env.get(cond)
                && cs.len() == 1
                && let Some(ConstVal::Bool(b)) = cs.iter().next()
            {
                return env.get(if *b { true_val } else { false_val }).cloned();
            }
            let a = env.get(true_val)?;
            let b = env.get(false_val)?;
            let mut u = a.clone();
            u.extend(b.iter().copied());
            (u.len() <= LIMIT).then_some(u)
        }
        IrInst::UnOp {
            op: crate::IrUnOp::Not,
            val,
            ..
        } => {
            if let Some(s) = env.get(val) {
                let mut out = Set::new();
                for v in s {
                    if let ConstVal::Bool(b) = v {
                        out.insert(ConstVal::Bool(!b));
                    } else {
                        return None;
                    }
                }
                (!out.is_empty()).then_some(out)
            } else {
                Some(Set::from([ConstVal::Bool(false), ConstVal::Bool(true)]))
            }
        }
        IrInst::BinOp {
            op,
            mode,
            ty,
            lhs,
            rhs,
            ..
        } => {
            if let (Some(a), Some(b)) = (env.get(lhs), env.get(rhs)) {
                if a.len() * b.len() > LIMIT {
                    return None;
                }
                return a
                    .iter()
                    .flat_map(|x| {
                        b.iter()
                            .map(move |y| sccp::eval_binop(*op, *mode, ty, *x, *y))
                    })
                    .collect();
            }
            // Any boolean-producing BinOp (e.g. `off != 0` packed into a `#[bits]` struct
            // literal alongside an enum field) always yields `{false, true}` (#738).
            if matches!(
                op,
                IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
            ) {
                return Some(Set::from([ConstVal::Bool(false), ConstVal::Bool(true)]));
            }
            // Bitfield extraction from a private `u8` global whose full byte exceeded `LIMIT`:
            // `(LoadPtr(addr) >> shift) & mask` or `(LoadPtr(addr) & mask) >> shift` or `LoadPtr(addr) & mask`.
            if int_backing(ty) == Some(IntType::U8)
                && !bit_globals.is_empty()
                && let Some((key, shift, mask)) = extract_u8_bitfield_read(i, addrs, defs)
                && let Some(bit_mask) = mask.checked_shl(shift)
                && let Some(raw_set) = bit_globals.get(&(key.0, key.1, bit_mask))
            {
                let set: Set = raw_set
                    .iter()
                    .filter_map(|v| match v {
                        ConstVal::Int(IntType::U8, b) => Some(ConstVal::Int(
                            IntType::U8,
                            ((*b as u8) >> shift) as i64 & i64::from(mask),
                        )),
                        _ => None,
                    })
                    .collect();
                if !set.is_empty() && set.len() <= LIMIT {
                    return Some(set);
                }
            }
            None
        }
        _ => None,
    }
}

fn const_u8_of(v: ValueId, defs: &HashMap<ValueId, IrInst>) -> Option<u8> {
    match defs.get(&v) {
        Some(IrInst::ConstInt { val, .. }) => Some((*val & 0xFF) as u8),
        _ => None,
    }
}

fn load_ptr_u8_key(
    v: ValueId,
    addrs: &HashMap<ValueId, (u32, u16)>,
    defs: &HashMap<ValueId, IrInst>,
) -> Option<(u32, u16)> {
    match defs.get(&v) {
        Some(IrInst::LoadPtr {
            addr,
            ty,
            volatile: false,
            ..
        }) if int_backing(ty) == Some(IntType::U8) => addrs.get(addr).copied(),
        _ => None,
    }
}

/// Recognizes `(LoadPtr(g, off) >> shift) & mask`, `(LoadPtr(g, off) & mask) >> shift`,
/// or `LoadPtr(g, off) & mask` on a `u8` field and returns `((g, off), shift, post_shift_mask)`.
fn extract_u8_bitfield_read(
    inst: &IrInst,
    addrs: &HashMap<ValueId, (u32, u16)>,
    defs: &HashMap<ValueId, IrInst>,
) -> Option<((u32, u16), u32, u8)> {
    let IrInst::BinOp { op, lhs, rhs, .. } = inst else {
        return None;
    };
    match op {
        IrBinOp::BitAnd => {
            let (inner, mask) = if let Some(m) = const_u8_of(*rhs, defs) {
                (*lhs, m)
            } else if let Some(m) = const_u8_of(*lhs, defs) {
                (*rhs, m)
            } else {
                return None;
            };
            if let Some(key) = load_ptr_u8_key(inner, addrs, defs) {
                return Some((key, 0, mask));
            }
            if let Some(IrInst::BinOp {
                op: IrBinOp::Shr,
                lhs: s_lhs,
                rhs: s_rhs,
                ..
            }) = defs.get(&inner)
                && let Some(shift) = const_u8_of(*s_rhs, defs)
                && shift < 8
                && let Some(key) = load_ptr_u8_key(*s_lhs, addrs, defs)
            {
                return Some((key, u32::from(shift), mask));
            }
            None
        }
        IrBinOp::Shr => {
            let shift = const_u8_of(*rhs, defs)?;
            if shift >= 8 {
                return None;
            }
            if let Some(key) = load_ptr_u8_key(*lhs, addrs, defs) {
                return Some((key, u32::from(shift), 0xFFu8 >> shift));
            }
            if let Some(IrInst::BinOp {
                op: IrBinOp::BitAnd,
                lhs: a_lhs,
                rhs: a_rhs,
                ..
            }) = defs.get(lhs)
            {
                let (inner, pre_mask) = if let Some(m) = const_u8_of(*a_rhs, defs) {
                    (*a_lhs, m)
                } else if let Some(m) = const_u8_of(*a_lhs, defs) {
                    (*a_rhs, m)
                } else {
                    return None;
                };
                let key = load_ptr_u8_key(inner, addrs, defs)?;
                return Some((key, u32::from(shift), pre_mask >> shift));
            }
            None
        }
        _ => None,
    }
}

fn addresses_with_params(
    p: &IrProgram,
    f: &IrFunction,
    ptr_params: Option<&HashMap<u32, (u32, u16)>>,
) -> HashMap<ValueId, (u32, u16)> {
    addresses_and_slots_with_params(p, f, ptr_params).0
}

fn addresses_and_slots_with_params(
    p: &IrProgram,
    f: &IrFunction,
    ptr_params: Option<&HashMap<u32, (u32, u16)>>,
) -> (HashMap<ValueId, (u32, u16)>, HashSet<u32>) {
    let mut map: HashMap<ValueId, (u32, u16)> = HashMap::new();
    let mut addr_local_slot: HashMap<ValueId, u32> = HashMap::new();
    let mut addr_escaped_slots: HashSet<u32> = HashSet::new();
    let mut written_slots: HashSet<u32> = HashSet::new();
    for b in &f.blocks {
        for i in &b.insts {
            match i {
                IrInst::AddrLocal { dst, slot } => {
                    addr_local_slot.insert(*dst, *slot);
                }
                IrInst::StoreLocal { slot, .. } => {
                    written_slots.insert(*slot);
                }
                _ => {}
            }
        }
    }
    // Any `AddrLocal` used by anything other than a non-volatile `LoadPtr` marks its slot written/escaped.
    for b in &f.blocks {
        for i in &b.insts {
            i.for_each_use(|v| {
                if let Some(&slot) = addr_local_slot.get(&v)
                    && !matches!(i, IrInst::LoadPtr { addr, volatile: false, .. } if *addr == v)
                {
                    written_slots.insert(slot);
                    addr_escaped_slots.insert(slot);
                }
            });
            b.term.for_each_use(|v| {
                if let Some(&slot) = addr_local_slot.get(&v) {
                    written_slots.insert(slot);
                    addr_escaped_slots.insert(slot);
                }
            });
        }
    }
    for b in &f.blocks {
        for i in &b.insts {
            match i {
                IrInst::AddrGlobal { dst, global } => {
                    map.insert(*dst, (*global, 0));
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    if let Some(pp) = ptr_params
                        && !written_slots.contains(slot)
                        && let Some(&g_off) = pp.get(slot)
                    {
                        map.insert(*dst, g_off);
                    }
                }
                IrInst::LoadPtr {
                    dst,
                    addr,
                    volatile: false,
                    ..
                } => {
                    if let Some(pp) = ptr_params
                        && let Some(&slot) = addr_local_slot.get(addr)
                        && !written_slots.contains(&slot)
                        && let Some(&g_off) = pp.get(&slot)
                    {
                        map.insert(*dst, g_off);
                    }
                }
                _ => {}
            }
        }
    }
    loop {
        let mut changed = false;
        for b in &f.blocks {
            for i in &b.insts {
                match i {
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } if !map.contains_key(dst) => {
                        if let Some(&(g, off)) = map.get(base)
                            && let Some(mut new_off) = off.checked_add(*byte_offset)
                        {
                            // Top-level array globals track element-relative offsets `0..stride`
                            // so constant-index accesses (`S_CH[6].flags`, `&mut S_CH[6]`) map
                            // to the same element-relative key as dynamic `S_CH[i]` (#738).
                            if let Some(global) = p.globals.get(g as usize)
                                && let IrType::Array { elem, .. } = &global.ty
                            {
                                let stride = p.type_size(elem);
                                if stride > 0 {
                                    new_off %= stride;
                                }
                            }
                            map.insert(*dst, (g, new_off));
                            changed = true;
                        }
                    }
                    IrInst::IndexAddr {
                        dst,
                        base,
                        elem_size,
                        ..
                    } if !map.contains_key(dst) => {
                        if let Some(&(g, 0)) = map.get(base)
                            && let Some(global) = p.globals.get(g as usize)
                            && let IrType::Array { elem, .. } = &global.ty
                            && p.type_size(elem) == *elem_size
                        {
                            map.insert(*dst, (g, 0));
                            changed = true;
                        }
                    }
                    IrInst::Phi { dst, incoming, .. }
                        if !map.contains_key(dst) && !incoming.is_empty() =>
                    {
                        let first = incoming.first().and_then(|(_, v)| map.get(v).copied());
                        if let Some(g_off) = first
                            && incoming.iter().all(|(_, v)| map.get(v) == Some(&g_off))
                        {
                            map.insert(*dst, g_off);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        // Propagate pointer copies stored into non-escaped local slots
        // (e.g. `let ch: &MdxntCh = &S_CH[owner_idx];` not promoted by mem2reg, #738).
        let mut slot_vals: HashMap<u32, Option<(u32, u16)>> = HashMap::new();
        for b in &f.blocks {
            for i in &b.insts {
                if let IrInst::StoreLocal { slot, val, .. } = i
                    && (*slot as usize) >= f.param_count
                    && !addr_escaped_slots.contains(slot)
                {
                    let v = map.get(val).copied();
                    match slot_vals.get_mut(slot) {
                        Some(None) => {}
                        Some(Some(prev)) => {
                            if v != Some(*prev) {
                                slot_vals.insert(*slot, None);
                            }
                        }
                        None => {
                            slot_vals.insert(*slot, v);
                        }
                    }
                }
            }
        }
        for b in &f.blocks {
            for i in &b.insts {
                match i {
                    IrInst::LoadLocal { dst, slot, .. } if !map.contains_key(dst) => {
                        if let Some(Some(g_off)) = slot_vals.get(slot) {
                            map.insert(*dst, *g_off);
                            changed = true;
                        }
                    }
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        volatile: false,
                        ..
                    } if !map.contains_key(dst) => {
                        if let Some(&slot) = addr_local_slot.get(addr)
                            && let Some(Some(g_off)) = slot_vals.get(&slot)
                        {
                            map.insert(*dst, *g_off);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            let tracked_slots: HashSet<u32> = slot_vals
                .into_iter()
                .filter_map(|(s, v)| v.map(|_| s))
                .collect();
            return (map, tracked_slots);
        }
    }
}

fn eligible_private_fns(p: &IrProgram, excluded_fns: &[u32]) -> HashSet<u32> {
    let mut addr_taken_fns: HashSet<u32> = HashSet::new();
    let mut asm_idents: HashSet<String> = HashSet::new();
    for f in &p.functions {
        for b in &f.blocks {
            for i in &b.insts {
                match i {
                    IrInst::AddrFn {
                        target: IrFnTarget::Fn(func),
                        ..
                    } => {
                        addr_taken_fns.insert(*func);
                    }
                    IrInst::InlineAsm(asm) => {
                        for id in asm_identifiers(&asm.template) {
                            asm_idents.insert(id.to_string());
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let mut eligible = HashSet::new();
    for f in &p.functions {
        if f.param_count == 0
            || f.is_pub
            || f.export_name.is_some()
            || f.is_test
            || f.interrupt_source.is_some()
            || p.is_isr_root(f)
            || f.owner_state.is_some()
            || f.mock_target.is_some()
            || f.name == "main"
            || excluded_fns.contains(&f.id)
            || addr_taken_fns.contains(&f.id)
            || asm_idents.contains(f.name.as_str())
            || f.is_fixed_abi
        {
            continue;
        }
        eligible.insert(f.id);
    }
    eligible
}

/// Identifies private functions whose pointer parameters only ever receive addresses derived from
/// a single private global (e.g. `step(&mut CH[i])`), allowing `global_values` and `analyze_function`
/// to track field reads/writes through `&T` / `&mut T` helpers without escaping the global.
fn collect_ptr_param_globals(
    p: &IrProgram,
    ssa_fns: &[IrFunction],
    candidate_globals: &HashSet<u32>,
    excluded_fns: &[u32],
) -> PtrParamMap {
    let eligible = eligible_private_fns(p, excluded_fns);
    if eligible.is_empty() || candidate_globals.is_empty() {
        return HashMap::new();
    }
    let mut current: PtrParamMap = HashMap::new();
    for _ in 0..4 {
        let mut observed: HashMap<(u32, u32), Option<(u32, u16)>> = HashMap::new();
        for f in ssa_fns {
            let addrs = addresses_with_params(p, f, current.get(&f.id));
            for b in &f.blocks {
                for i in &b.insts {
                    if let IrInst::Call {
                        func: cid, args, ..
                    } = i
                        && eligible.contains(cid)
                    {
                        for (idx, arg) in args.iter().enumerate() {
                            let val = addrs
                                .get(arg)
                                .copied()
                                .filter(|(g, _)| candidate_globals.contains(g));
                            match observed.get_mut(&(*cid, idx as u32)) {
                                Some(None) => {}
                                Some(Some(prev)) => {
                                    if val != Some(*prev) {
                                        observed.insert((*cid, idx as u32), None);
                                    }
                                }
                                None => {
                                    observed.insert((*cid, idx as u32), val);
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut next: PtrParamMap = HashMap::new();
        for ((cid, idx), g_off) in observed {
            if let Some(go) = g_off {
                next.entry(cid).or_default().insert(idx, go);
            }
        }
        if next == current {
            break;
        }
        current = next;
    }
    current
}

/// Extracts identifier-like tokens from assembly text, ignoring `;` comments.
pub fn asm_identifiers(text: &str) -> HashSet<&str> {
    let mut out = HashSet::new();
    for line in text.lines() {
        let code = line.split(';').next().unwrap_or(line);
        let bytes = code.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$' | b'.') {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'$' | b'.'))
                {
                    i += 1;
                }
                out.insert(&code[start..i]);
            } else {
                i += 1;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn register_scalar_fields(
    p: &IrProgram,
    g: u32,
    global: &IrGlobal,
    ty: &IrType,
    base_off: u16,
    elem_stride: u16,
    count: u32,
    has_isr: bool,
    sets: &mut HashMap<(u32, u16), Set>,
    field_tys: &mut HashMap<(u32, u16), IntType>,
) {
    match ty {
        IrType::Int(it) | IrType::Enum { repr: it, .. } => {
            // Always record the field's scalar type so typed non-volatile stores to
            // multi-byte sibling fields (e.g. `c.ptr = off` in a struct with a `u8`
            // enum field) do not look like type-punned writes that invalidate the
            // whole global when `has_isr` is true (#738).
            field_tys.insert((g, base_off), *it);
            // Multi-byte accesses may tear across an interrupt; single-byte
            // accesses are atomic on our 8-bit targets and ISR stores are included
            // in the function scan below.
            if has_isr && it.byte_size() > 1 {
                return;
            }
            let sz = it.byte_size() as usize;
            let mut set = Set::new();
            for k in 0..count {
                let start = (k as usize) * (elem_stride as usize) + (base_off as usize);
                let mut raw = 0i64;
                for n in 0..sz {
                    let byte = global.init.get(start + n).copied().unwrap_or(0);
                    raw |= i64::from(byte) << (n * 8);
                }
                set.insert(ConstVal::Int(*it, crate::opt::truncate_int(raw, *it)));
                if set.len() > LIMIT {
                    return;
                }
            }
            if !set.is_empty() {
                sets.insert((g, base_off), set);
            }
        }
        IrType::Struct(sid) => {
            if let Some(sdef) = p.structs.get(*sid as usize) {
                let is_packed_bits_u8 = sdef.size == 1
                    && (sdef.fields.is_empty()
                        || (sdef.fields.len() > 1
                            && sdef.fields.iter().all(|(_, _, foff)| *foff == 0)));
                if !is_packed_bits_u8 {
                    for (_, fty, foff) in &sdef.fields {
                        if let Some(off) = base_off.checked_add(*foff) {
                            register_scalar_fields(
                                p,
                                g,
                                global,
                                fty,
                                off,
                                elem_stride,
                                count,
                                has_isr,
                                sets,
                                field_tys,
                            );
                        }
                    }
                }
                if sdef.size == 1 && !field_tys.contains_key(&(g, base_off)) {
                    register_scalar_fields(
                        p,
                        g,
                        global,
                        &IrType::Int(IntType::U8),
                        base_off,
                        elem_stride,
                        count,
                        has_isr,
                        sets,
                        field_tys,
                    );
                }
            }
        }
        IrType::Array { elem, len } if count == 1 && base_off == 0 && *len > 0 => {
            let stride = p.type_size(elem);
            if stride > 0 {
                register_scalar_fields(
                    p, g, global, elem, 0, stride, *len, has_isr, sets, field_tys,
                );
            }
        }
        IrType::Array { elem, len } if *len > 0 && *len <= 64 => {
            // Nested array field inside a struct (e.g. `MdxntCh.fm_tl: [u8; 4]`): register each
            // element offset in `field_tys` so typed stores to nested array elements do not
            // invalidate sibling fields of the enclosing struct (#738).
            let stride = p.type_size(elem);
            if stride > 0 {
                for k in 0..*len {
                    if let Some(off) = u16::try_from(k)
                        .ok()
                        .and_then(|ku| ku.checked_mul(stride))
                        .and_then(|d| base_off.checked_add(d))
                    {
                        register_scalar_fields(
                            p,
                            g,
                            global,
                            elem,
                            off,
                            elem_stride,
                            count,
                            has_isr,
                            sets,
                            field_tys,
                        );
                    }
                }
            }
        }
        _ => {}
    }
}

/// Evaluates a chain of `BitAnd`/`BitOr` operations rooted at `old = LoadPtr(key)` into
/// `(keep_mask, or_vals)` such that `result == (old & keep_mask) | v` for some `v ∈ or_vals`.
/// Any bit `b` with `(keep_mask & b) == 0` is guaranteed overwritten by `v & b`;
/// any bit `b` with `(keep_mask & b) != 0` and `(v & b) == 0` for all `v` is preserved from `old`.
fn eval_u8_rmw_chain(
    val: ValueId,
    key: (u32, u16),
    addrs: &HashMap<ValueId, (u32, u16)>,
    defs: &HashMap<ValueId, IrInst>,
    env: &Env,
    depth: u8,
) -> Option<(u8, Vec<u8>)> {
    if depth > 16 {
        return None;
    }
    if load_ptr_u8_key(val, addrs, defs) == Some(key) {
        return Some((0xFF, vec![0]));
    }
    let IrInst::BinOp { op, lhs, rhs, .. } = defs.get(&val)? else {
        return None;
    };
    let const_set_u8 = |v: ValueId| -> Option<Vec<u8>> {
        if let Some(c) = const_u8_of(v, defs) {
            return Some(vec![c]);
        }
        let s = env.get(&v)?;
        let mut out = Vec::with_capacity(s.len());
        for cv in s {
            if let ConstVal::Int(IntType::U8, b) = cv {
                out.push(*b as u8);
            } else {
                return None;
            }
        }
        (!out.is_empty()).then_some(out)
    };
    match op {
        IrBinOp::BitAnd => {
            for (inner, mask_v) in [(*lhs, *rhs), (*rhs, *lhs)] {
                if let Some(c) = const_u8_of(mask_v, defs)
                    && let Some((km, mut ovs)) =
                        eval_u8_rmw_chain(inner, key, addrs, defs, env, depth + 1)
                {
                    for v in &mut ovs {
                        *v &= c;
                    }
                    ovs.sort_unstable();
                    ovs.dedup();
                    return Some((km & c, ovs));
                }
            }
            None
        }
        IrBinOp::BitOr => {
            for (inner, or_v) in [(*lhs, *rhs), (*rhs, *lhs)] {
                if let Some(rvs) = const_set_u8(or_v)
                    && let Some((km, ovs)) =
                        eval_u8_rmw_chain(inner, key, addrs, defs, env, depth + 1)
                {
                    if ovs.len() * rvs.len() > LIMIT {
                        return None;
                    }
                    let mut combined = Vec::with_capacity(ovs.len() * rvs.len());
                    for &v in &ovs {
                        for &r in &rvs {
                            combined.push(v | r);
                        }
                    }
                    combined.sort_unstable();
                    combined.dedup();
                    let new_km = if rvs.len() == 1 { km & !rvs[0] } else { km };
                    return Some((new_km, combined));
                }
            }
            None
        }
        _ => None,
    }
}

// Only infer invariants for private globals whose addresses are used exclusively
// for direct, nonvolatile accesses (including array elements and private `&T`/`&mut T`
// helpers). Invalidation is tracked per global: opaque writes (extern calls,
// indirect/raw stores, MemFill, fixed statics) do not affect unescaped, non-exported
// private globals unless inline assembly names them or references `__aun_ram`.
fn global_values(
    p: &IrProgram,
    ssa_fns: &[IrFunction],
    excluded: &[u32],
    excluded_fns: &[u32],
) -> (HashMap<(u32, u16), Set>, BitGlobals, PtrParamMap) {
    let has_isr = p.functions.iter().any(|f| p.is_isr_root(f));
    let mut sets: HashMap<(u32, u16), Set> = HashMap::new();
    let mut field_tys: HashMap<(u32, u16), IntType> = HashMap::new();
    let mut candidate_globals: HashSet<u32> = HashSet::new();
    for (g, global) in p.globals.iter().enumerate() {
        if excluded.contains(&(g as u32))
            || global.is_pub
            || global.volatile
            || global.fixed_addr.is_some()
            || global.is_extern
            || global.export_name.is_some()
            || global.export_asm_layout.is_some()
            || global.space.is_some()
            || global.owner_state.is_some()
            || global.zero_on_enter
            || global.owned_by_irq.is_some()
        {
            continue;
        }
        let before = sets.len();
        register_scalar_fields(
            p,
            g as u32,
            global,
            &global.ty,
            0,
            0,
            1,
            has_isr,
            &mut sets,
            &mut field_tys,
        );
        if sets.len() > before {
            candidate_globals.insert(g as u32);
        }
    }
    let ptr_params = collect_ptr_param_globals(p, ssa_fns, &candidate_globals, excluded_fns);

    // Seed per-bitmask sets for any `u8` bitfield read `(LoadPtr(g, off) >> s) & m`.
    let mut bit_sets: BitGlobals = HashMap::new();
    for f in ssa_fns {
        let addrs = addresses_with_params(p, f, ptr_params.get(&f.id));
        let defs: HashMap<_, _> = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter_map(|i| i.dst().map(|v| (v, i.clone())))
            .collect();
        for b in &f.blocks {
            for i in &b.insts {
                if let Some((key, shift, mask)) = extract_u8_bitfield_read(i, &addrs, &defs)
                    && field_tys.get(&key) == Some(&IntType::U8)
                    && let Some(bit_mask) = mask.checked_shl(shift)
                    && bit_mask != 0
                    && bit_mask != 0xFF
                    && !bit_sets.contains_key(&(key.0, key.1, bit_mask))
                    && let Some(init_set) = sets.get(&key)
                {
                    let bs: Set = init_set
                        .iter()
                        .filter_map(|v| match v {
                            ConstVal::Int(IntType::U8, b) => {
                                Some(ConstVal::Int(IntType::U8, i64::from((*b as u8) & bit_mask)))
                            }
                            _ => None,
                        })
                        .collect();
                    if !bs.is_empty() && bs.len() <= LIMIT {
                        bit_sets.insert((key.0, key.1, bit_mask), bs);
                    }
                }
            }
        }
    }

    let empty_bits = BitGlobals::new();
    for f in ssa_fns {
        let (addrs, tracked_local_slots) =
            addresses_and_slots_with_params(p, f, ptr_params.get(&f.id));
        let defs: HashMap<_, _> = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter_map(|i| i.dst().map(|v| (v, i.clone())))
            .collect();
        let mut env = Env::new();
        // Constants and pure expressions only (including Phi/Select joins such as
        // `if cond { EnvPhase::Dec } else { EnvPhase::Sus }` #738): do not use assumed
        // global invariants to prove the stores which establish those invariants.
        for _ in 0..4 {
            let mut env_changed = false;
            for b in &f.blocks {
                for i in &b.insts {
                    if let IrInst::Phi { dst, incoming, .. } = i {
                        let mut union = Set::new();
                        let mut all_known = !incoming.is_empty();
                        for &(_, iv) in incoming {
                            if let Some(s) = env.get(&iv) {
                                union.extend(s.iter().copied());
                                if union.len() > LIMIT {
                                    all_known = false;
                                    break;
                                }
                            } else {
                                all_known = false;
                                break;
                            }
                        }
                        if all_known && env.get(dst) != Some(&union) {
                            env.insert(*dst, union);
                            env_changed = true;
                        }
                    } else if let Some(dst) = i.dst()
                        && let Some(s) = eval(
                            i,
                            &env,
                            &HashMap::new(),
                            &empty_bits,
                            &addrs,
                            &defs,
                            &p.machines,
                            f.next_val,
                        )
                        && env.get(&dst) != Some(&s)
                    {
                        env.insert(dst, s);
                        env_changed = true;
                    }
                }
            }
            if !env_changed {
                break;
            }
        }
        for b in &f.blocks {
            for i in &b.insts {
                if let IrInst::InlineAsm(asm) = i {
                    let idents = asm_identifiers(&asm.template);
                    if idents.contains("__aun_ram") {
                        return (HashMap::new(), HashMap::new(), ptr_params);
                    }
                    sets.retain(|&(g, _), _| {
                        let name = &p.globals[g as usize].name;
                        !idents.contains(name.as_str())
                            && !idents.contains(format!("_{name}").as_str())
                    });
                    bit_sets.retain(|&(g, _, _), _| {
                        let name = &p.globals[g as usize].name;
                        !idents.contains(name.as_str())
                            && !idents.contains(format!("_{name}").as_str())
                    });
                }
                if let IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile,
                } = i
                    && let Some(&key) = addrs.get(addr)
                {
                    let expected_it = field_tys.get(&key).copied();
                    if *volatile || expected_it.is_none() || int_backing(ty) != expected_it {
                        sets.retain(|&(gg, _), _| gg != key.0);
                        bit_sets.retain(|&(gg, _, _), _| gg != key.0);
                    } else {
                        if let Some(vs) = env.get(val) {
                            if let Some(s) = sets.get_mut(&key) {
                                s.extend(vs.iter().copied());
                                if s.len() > LIMIT {
                                    sets.remove(&key);
                                }
                            }
                        } else {
                            sets.remove(&key);
                        }
                        // Update per-bitfield sets for `u8` fields (preserving unaffected masks across RMW).
                        if expected_it == Some(IntType::U8) {
                            let rmw = eval_u8_rmw_chain(*val, key, &addrs, &defs, &env, 0);
                            let mut to_remove = Vec::new();
                            for (&(bg, boff, bm), bset) in &mut bit_sets {
                                if bg != key.0 || boff != key.1 {
                                    continue;
                                }
                                if let Some((keep_mask, ref or_vals)) = rmw {
                                    if (bm & !keep_mask) == 0
                                        && or_vals.iter().all(|&v| (v & bm) == 0)
                                    {
                                        // All bits of `bm` are preserved unchanged from `old`.
                                    } else if (bm & keep_mask) == 0 {
                                        // All bits of `bm` are overwritten by `or_vals & bm`.
                                        for &v in or_vals {
                                            bset.insert(ConstVal::Int(
                                                IntType::U8,
                                                i64::from(v & bm),
                                            ));
                                        }
                                    } else {
                                        to_remove.push((bg, boff, bm));
                                    }
                                } else if let Some(vs) = env.get(val) {
                                    for v in vs {
                                        if let ConstVal::Int(IntType::U8, b) = v {
                                            bset.insert(ConstVal::Int(
                                                IntType::U8,
                                                i64::from((*b as u8) & bm),
                                            ));
                                        }
                                    }
                                } else {
                                    to_remove.push((bg, boff, bm));
                                }
                                if bset.len() > LIMIT {
                                    to_remove.push((bg, boff, bm));
                                }
                            }
                            for k in to_remove {
                                bit_sets.remove(&k);
                            }
                        }
                    }
                }
                if let IrInst::MemSet { dst_addr, val, len } = i
                    && let Some(&(g, off)) = addrs.get(dst_addr)
                {
                    let is_zero = env.get(val).is_some_and(|vs| {
                        vs.len() == 1
                            && matches!(vs.iter().next(), Some(ConstVal::Int(IntType::U8, 0)))
                    });
                    if is_zero {
                        let end_off = off.saturating_add(*len);
                        for (&(sg, soff), s) in &mut sets {
                            if sg == g
                                && soff >= off
                                && soff < end_off
                                && let Some(&it) = field_tys.get(&(sg, soff))
                            {
                                s.insert(ConstVal::Int(it, 0));
                            }
                        }
                        for (&(bg, boff, _), bs) in &mut bit_sets {
                            if bg == g && boff >= off && boff < end_off {
                                bs.insert(ConstVal::Int(IntType::U8, 0));
                            }
                        }
                    } else {
                        sets.retain(|&(gg, _), _| gg != g);
                        bit_sets.retain(|&(gg, _, _), _| gg != g);
                    }
                }
                i.for_each_use(|v| {
                    if let Some(&(g, _)) = addrs.get(&v) {
                        let allowed = matches!(i, IrInst::LoadPtr { addr, volatile: false, .. } if *addr == v)
                            || matches!(i, IrInst::StorePtr { addr, val, volatile: false, .. } if *addr == v && *val != v)
                            || matches!(i, IrInst::StoreLocal { slot, val, .. } if *val == v && tracked_local_slots.contains(slot))
                            || matches!(i, IrInst::FieldAddr { base, .. } if *base == v)
                            || matches!(i, IrInst::IndexAddr { base, .. } if *base == v)
                            || matches!(i, IrInst::Phi { dst, .. } if addrs.contains_key(dst))
                            || matches!(i, IrInst::MemSet { dst_addr, val, .. } if *dst_addr == v && *val != v)
                            || matches!(i, IrInst::Call { func: cid, args, .. } if args.iter().enumerate().all(|(idx, a)| *a != v || ptr_params.get(cid).is_some_and(|pp| pp.contains_key(&(idx as u32)))));
                        if !allowed {
                            sets.retain(|&(gg, _), _| gg != g);
                            bit_sets.retain(|&(gg, _, _), _| gg != g);
                        }
                    }
                });
                if let Some(dst) = i.dst()
                    && let Some(s) = eval(
                        i,
                        &env,
                        &HashMap::new(),
                        &empty_bits,
                        &addrs,
                        &defs,
                        &p.machines,
                        f.next_val,
                    )
                {
                    env.insert(dst, s);
                }
            }
            b.term.for_each_use(|v| {
                if let Some(&(g, _)) = addrs.get(&v) {
                    sets.retain(|&(gg, _), _| gg != g);
                    bit_sets.retain(|&(gg, _, _), _| gg != g);
                }
            });
        }
    }
    (sets, bit_sets, ptr_params)
}

fn merge(old: &mut Env, incoming: &Env) -> bool {
    let before = old.clone();
    old.retain(|v, set| {
        let Some(s) = incoming.get(v) else {
            return false;
        };
        set.extend(s.iter().copied());
        set.len() <= LIMIT
    });
    *old != before
}
fn edge(mut env: Env, cond: ValueId, taken: bool, defs: &HashMap<ValueId, IrInst>) -> Option<Env> {
    if let Some(s) = env.get(&cond)
        && !s.contains(&ConstVal::Bool(taken))
    {
        return None;
    }
    if let Some(IrInst::BinOp {
        op,
        mode,
        ty,
        lhs,
        rhs,
        ..
    }) = defs.get(&cond)
    {
        if (*op == IrBinOp::Eq && taken) || (*op == IrBinOp::Ne && !taken) {
            match (env.get(lhs).cloned(), env.get(rhs).cloned()) {
                (None, Some(s)) => {
                    env.insert(*lhs, s);
                }
                (Some(s), None) => {
                    env.insert(*rhs, s);
                }
                _ => {}
            }
        }
        if matches!(
            op,
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
        ) && let (Some(a), Some(b)) = (env.get(lhs).cloned(), env.get(rhs).cloned())
        {
            let keep_a: Set = a
                .iter()
                .filter(|x| {
                    b.iter().any(|y| {
                        sccp::eval_binop(*op, *mode, ty, **x, *y) == Some(ConstVal::Bool(taken))
                    })
                })
                .copied()
                .collect();
            let keep_b: Set = b
                .iter()
                .filter(|y| {
                    a.iter().any(|x| {
                        sccp::eval_binop(*op, *mode, ty, *x, **y) == Some(ConstVal::Bool(taken))
                    })
                })
                .copied()
                .collect();
            if keep_a.is_empty() || keep_b.is_empty() {
                return None;
            }
            env.insert(*lhs, keep_a);
            env.insert(*rhs, keep_b);
        }
    }
    env.insert(cond, singleton(ConstVal::Bool(taken)));
    Some(env)
}

fn addr_taken_locals(f: &IrFunction) -> HashSet<u32> {
    let mut taken = HashSet::new();
    for b in &f.blocks {
        for i in &b.insts {
            if let IrInst::AddrLocal { slot, .. } = i {
                taken.insert(*slot);
            }
        }
    }
    taken
}

fn analyze_function(
    p: &IrProgram,
    f: &IrFunction,
    globals: &HashMap<(u32, u16), Set>,
    bit_globals: &BitGlobals,
    ptr_params: Option<&HashMap<u32, (u32, u16)>>,
    entry_params: &HashMap<u32, Set>,
) -> Option<(HashMap<BlockId, Env>, HashMap<BlockId, Env>)> {
    if f.blocks.is_empty() {
        return Some((HashMap::new(), HashMap::new()));
    }
    let addrs = addresses_with_params(p, f, ptr_params);
    let addr_taken = addr_taken_locals(f);
    let defs: HashMap<_, _> = f
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|i| i.dst().map(|v| (v, i.clone())))
        .collect();
    let positions: HashMap<_, _> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(n, b)| (b.id, n))
        .collect();
    let mut entry_env = Env::new();
    for (&slot, set) in entry_params {
        if (slot as usize) < f.param_count && !addr_taken.contains(&slot) {
            entry_env.insert(f.next_val + slot, set.clone());
        }
    }
    let mut inputs = HashMap::from([(f.blocks[0].id, entry_env)]);
    let mut queue = VecDeque::from([f.blocks[0].id]);
    let mut outputs = HashMap::new();
    let mut steps = 0;
    while let Some(id) = queue.pop_front() {
        steps += 1;
        if steps > f.blocks.len() * 128 {
            return None;
        }
        let b = &f.blocks[positions[&id]];
        let mut env = inputs[&id].clone();
        for i in &b.insts {
            if let IrInst::StoreLocal { slot, val, .. } = i {
                if !addr_taken.contains(slot)
                    && let Some(s) = env.get(val).cloned()
                {
                    env.insert(f.next_val + slot, s);
                } else {
                    env.remove(&(f.next_val + slot));
                }
            }
            if let Some(dst) = i.dst() {
                if let Some(s) = eval(
                    i,
                    &env,
                    globals,
                    bit_globals,
                    &addrs,
                    &defs,
                    &p.machines,
                    f.next_val,
                ) {
                    env.insert(dst, s);
                } else {
                    env.remove(&dst);
                }
            }
        }
        outputs.insert(id, env.clone());
        let edges = match b.term {
            Terminator::Goto(to) => vec![(to, Some(env))],
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => vec![
                (then_bb, edge(env.clone(), cond, true, &defs)),
                (else_bb, edge(env, cond, false, &defs)),
            ],
            _ => vec![],
        };
        for (to, e) in edges {
            let Some(mut e) = e else {
                continue;
            };
            let phi_values: Vec<_> = f.blocks[positions[&to]]
                .insts
                .iter()
                .filter_map(|i| {
                    if let IrInst::Phi { dst, incoming, .. } = i {
                        let value = incoming
                            .iter()
                            .find(|(pred, _)| *pred == id)
                            .and_then(|(_, value)| e.get(value))
                            .cloned();
                        Some((*dst, value))
                    } else {
                        None
                    }
                })
                .collect();
            for (dst, value) in phi_values {
                if let Some(value) = value {
                    e.insert(dst, value);
                } else {
                    e.remove(&dst);
                }
            }
            if let Some(old) = inputs.get_mut(&to) {
                if merge(old, &e) {
                    queue.push_back(to);
                }
            } else {
                inputs.insert(to, e);
                queue.push_back(to);
            }
        }
    }
    Some((inputs, outputs))
}

fn param_values(
    p: &IrProgram,
    ssa_fns: &[IrFunction],
    globals: &HashMap<(u32, u16), Set>,
    bit_globals: &BitGlobals,
    ptr_params: &PtrParamMap,
    excluded_fns: &[u32],
) -> HashMap<u32, HashMap<u32, Set>> {
    let mut addr_taken_fns: HashSet<u32> = HashSet::new();
    let mut asm_idents: HashSet<String> = HashSet::new();
    for f in &p.functions {
        for b in &f.blocks {
            for i in &b.insts {
                match i {
                    IrInst::AddrFn {
                        target: IrFnTarget::Fn(func),
                        ..
                    } => {
                        addr_taken_fns.insert(*func);
                    }
                    IrInst::InlineAsm(asm) => {
                        for id in asm_identifiers(&asm.template) {
                            asm_idents.insert(id.to_string());
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut eligible: HashSet<u32> = HashSet::new();
    let mut fn_param_tys: HashMap<u32, Vec<IrType>> = HashMap::new();
    for f in &p.functions {
        if f.param_count == 0
            || f.is_pub
            || f.export_name.is_some()
            || f.is_test
            || f.interrupt_source.is_some()
            || p.is_isr_root(f)
            || f.owner_state.is_some()
            || f.mock_target.is_some()
            || f.name == "main"
            || excluded_fns.contains(&f.id)
            || addr_taken_fns.contains(&f.id)
            || asm_idents.contains(f.name.as_str())
            || asm_idents.contains(&format!("_{}", f.name))
        {
            continue;
        }
        eligible.insert(f.id);
        let tys = (0..f.param_count)
            .map(|idx| f.locals.get(idx).map_or(IrType::Unit, |l| l.ty.clone()))
            .collect();
        fn_param_tys.insert(f.id, tys);
    }
    if eligible.is_empty() {
        return HashMap::new();
    }

    // Only analyze callers that actually contain at least one direct call to an eligible callee.
    let callers_of_eligible: Vec<usize> = ssa_fns
        .iter()
        .enumerate()
        .filter_map(|(fi, caller)| {
            let calls_eligible = caller.blocks.iter().any(|b| {
                b.insts
                    .iter()
                    .any(|i| matches!(i, IrInst::Call { func, .. } if eligible.contains(func)))
            });
            calls_eligible.then_some(fi)
        })
        .collect();
    if callers_of_eligible.is_empty() {
        return HashMap::new();
    }

    let empty_params: HashMap<u32, Set> = HashMap::new();
    let mut current: HashMap<u32, HashMap<u32, Set>> = HashMap::new();
    let max_iters = ssa_fns.len().clamp(1, 8);

    for _ in 0..max_iters {
        // Compute per-caller argument observations in parallel, then merge in canonical order.
        type ParamObs = ((u32, usize), Option<Set>);
        let per_caller_obs: Vec<Vec<ParamObs>> =
            crate::parallel::par_map_indexed(&callers_of_eligible, |_, &fi| {
                let caller = &ssa_fns[fi];
                let caller_params = current.get(&caller.id).unwrap_or(&empty_params);
                let mut local_obs: Vec<ParamObs> = Vec::new();
                let Some((inputs, _)) = analyze_function(
                    p,
                    caller,
                    globals,
                    bit_globals,
                    ptr_params.get(&caller.id),
                    caller_params,
                ) else {
                    // Unconverged caller: conservatively mark all its callees' params unknown.
                    for b in &caller.blocks {
                        for i in &b.insts {
                            if let IrInst::Call { func, args, .. } = i
                                && eligible.contains(func)
                            {
                                for idx in 0..args.len() {
                                    local_obs.push(((*func, idx), None));
                                }
                            }
                        }
                    }
                    return local_obs;
                };
                let addrs = addresses_with_params(p, caller, ptr_params.get(&caller.id));
                let addr_taken = addr_taken_locals(caller);
                let defs: HashMap<_, _> = caller
                    .blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .filter_map(|i| i.dst().map(|v| (v, i.clone())))
                    .collect();
                for b in &caller.blocks {
                    let Some(mut env) = inputs.get(&b.id).cloned() else {
                        continue;
                    };
                    for i in &b.insts {
                        if let IrInst::Call { func, args, .. } = i
                            && eligible.contains(func)
                        {
                            let tys = &fn_param_tys[func];
                            for (idx, arg) in args.iter().enumerate() {
                                let arg_set = env.get(arg).filter(|s| {
                                    tys.get(idx).is_some_and(|ty| {
                                        s.iter().all(|v| matches_scalar_type(*v, ty))
                                    })
                                });
                                local_obs.push(((*func, idx), arg_set.cloned()));
                            }
                        }
                        if let IrInst::StoreLocal { slot, val, .. } = i {
                            if !addr_taken.contains(slot)
                                && let Some(s) = env.get(val).cloned()
                            {
                                env.insert(caller.next_val + slot, s);
                            } else {
                                env.remove(&(caller.next_val + slot));
                            }
                        }
                        if let Some(dst) = i.dst() {
                            if let Some(s) = eval(
                                i,
                                &env,
                                globals,
                                bit_globals,
                                &addrs,
                                &defs,
                                &p.machines,
                                caller.next_val,
                            ) {
                                env.insert(dst, s);
                            } else {
                                env.remove(&dst);
                            }
                        }
                    }
                }
                local_obs
            });

        // Map (callee_id, param_idx) -> Some(union) or None (proven unknown).
        let mut observed: HashMap<(u32, usize), Option<Set>> = HashMap::new();
        for obs_list in per_caller_obs {
            for (key, arg_set) in obs_list {
                match observed.get_mut(&key) {
                    Some(None) => {}
                    Some(Some(existing)) => {
                        if let Some(vs) = arg_set {
                            existing.extend(vs.iter().copied());
                            if existing.len() > LIMIT {
                                observed.insert(key, None);
                            }
                        } else {
                            observed.insert(key, None);
                        }
                    }
                    None => {
                        observed.insert(key, arg_set);
                    }
                }
            }
        }
        let mut next_params: HashMap<u32, HashMap<u32, Set>> = HashMap::new();
        for ((fid, idx), set_opt) in observed {
            if let Some(set) = set_opt
                && !set.is_empty()
            {
                next_params.entry(fid).or_default().insert(idx as u32, set);
            }
        }
        if next_params == current {
            break;
        }
        current = next_params;
    }
    current
}

pub fn fold_proven_branches(p: &mut IrProgram, config: &crate::opt::OptConfig) -> bool {
    fold_proven_branches_impl(p, config, false)
}

/// Persistent-SSA variant of [`fold_proven_branches`]: assumes functions in `p` are already in
/// SSA form (avoiding a full-program clone + `mem2reg` + `destruct_ssa` round-trip) and leaves
/// modified functions in SSA form.
pub(crate) fn fold_proven_branches_in_ssa(
    p: &mut IrProgram,
    config: &crate::opt::OptConfig,
) -> bool {
    fold_proven_branches_impl(p, config, true)
}

fn fold_proven_branches_impl(
    p: &mut IrProgram,
    config: &crate::opt::OptConfig,
    already_in_ssa: bool,
) -> bool {
    let has_target = |f: &IrFunction| {
        f.has_enum_match
            || f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                matches!(
                    i,
                    IrInst::Panic {
                        code: PanicCode::InvalidEnum,
                        ..
                    } | IrInst::StateTag { .. }
                )
            })
    };
    if !p.functions.iter().any(has_target) {
        return false;
    }
    let cloned_ssa_fns: Vec<IrFunction>;
    let ssa_fns: &[IrFunction] = if already_in_ssa {
        &p.functions
    } else {
        cloned_ssa_fns = crate::parallel::par_map_indexed(&p.functions, |_, f| {
            let mut c = f.clone();
            crate::ssa::mem2reg(&mut c);
            c
        });
        &cloned_ssa_fns
    };
    let (globals, bit_globals, ptr_params) = if config.prove_private_globals {
        global_values(
            p,
            ssa_fns,
            &config.excluded_private_globals,
            &config.excluded_private_fns,
        )
    } else {
        (HashMap::new(), HashMap::new(), HashMap::new())
    };
    let params = param_values(
        p,
        ssa_fns,
        &globals,
        &bit_globals,
        &ptr_params,
        &config.excluded_private_fns,
    );
    let empty_params: HashMap<u32, Set> = HashMap::new();
    let updated: Vec<Option<IrFunction>> =
        crate::parallel::par_map_indexed(ssa_fns, |fi, ssa_f| {
            if !has_target(&p.functions[fi]) || ssa_f.blocks.is_empty() {
                return None;
            }
            // SSA keeps refinements on a match scrutinee attached to all its uses,
            // including copies introduced by earlier SSA destruction.
            let mut candidate = ssa_f.clone();
            let entry_params = params.get(&candidate.id).unwrap_or(&empty_params);
            // Only use proofs after convergence. A partial loop analysis is not sound.
            let (_, outputs) = analyze_function(
                p,
                &candidate,
                &globals,
                &bit_globals,
                ptr_params.get(&candidate.id),
                entry_params,
            )?;
            let mut function_changed = false;
            for b in &mut candidate.blocks {
                if let Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } = b.term
                    && let Some(s) = outputs.get(&b.id).and_then(|env| env.get(&cond))
                    && s.len() == 1
                    && let Some(ConstVal::Bool(t)) = s.iter().next()
                {
                    b.term = Terminator::Goto(if *t { then_bb } else { else_bb });
                    function_changed = true;
                }
            }
            if function_changed {
                if !already_in_ssa {
                    crate::ssa::destruct_ssa_with_options(
                        &mut candidate,
                        config.rematerialize_local_loads,
                        config.demote_cross_block_ssa,
                    );
                }
                Some(candidate)
            } else {
                None
            }
        });
    let mut changed = false;
    for (fi, maybe_fn) in updated.into_iter().enumerate() {
        if let Some(f) = maybe_fn {
            p.functions[fi] = f;
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue957_addr_taken_local_mutated_via_out_param_is_not_const_folded() {
        let mut p = IrProgram::default();
        // fn read_out(out: &mut u8) -> bool { *out = 2; true }
        let mut callee = IrFunction {
            id: 0,
            name: "read_out".into(),
            ret_ty: IrType::Bool,
            param_count: 1,
            next_val: 3,
            ..Default::default()
        };
        callee.locals.push(LocalSlot {
            id: 0,
            name: "out".into(),
            ty: IrType::Ref {
                mutable: true,
                inner: Box::new(IrType::Int(IntType::U8)),
            },
            mutable: false,
            range: None,
            space: None,
        });
        callee.blocks.push(BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: IrType::Ref {
                        mutable: true,
                        inner: Box::new(IrType::Int(IntType::U8)),
                    },
                },
                IrInst::ConstInt {
                    dst: 1,
                    ty: IrType::Int(IntType::U8),
                    val: 2,
                },
                IrInst::StorePtr {
                    addr: 0,
                    val: 1,
                    ty: IrType::Int(IntType::U8),
                    volatile: false,
                },
                IrInst::ConstBool { dst: 2, val: true },
            ],
            term: Terminator::Return(Some(2)),
        });

        // fn step() -> u8 { let mut len = 0u8; read_out(&mut len); if len != 2 { 1 } else { 2 } }
        let mut caller = IrFunction {
            id: 1,
            name: "step".into(),
            ret_ty: IrType::Int(IntType::U8),
            is_pub: true,
            has_enum_match: true,
            next_val: 8,
            ..Default::default()
        };
        caller.locals.push(LocalSlot {
            id: 0,
            name: "len".into(),
            ty: IrType::Int(IntType::U8),
            mutable: true,
            range: None,
            space: None,
        });
        caller.blocks.push(BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ConstInt {
                    dst: 0,
                    ty: IrType::Int(IntType::U8),
                    val: 0,
                },
                IrInst::StoreLocal {
                    slot: 0,
                    val: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::AddrLocal { dst: 1, slot: 0 },
                IrInst::Call {
                    dst: Some(2),
                    func: 0,
                    args: vec![1],
                    site_id: None,
                },
            ],
            term: Terminator::Goto(1),
        });
        caller.blocks.push(BasicBlock {
            id: 1,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 3,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::ConstInt {
                    dst: 4,
                    ty: IrType::Int(IntType::U8),
                    val: 2,
                },
                IrInst::BinOp {
                    dst: 5,
                    op: IrBinOp::Ne,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::U8),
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
        caller.blocks.push(BasicBlock {
            id: 2,
            insts: vec![IrInst::ConstInt {
                dst: 6,
                ty: IrType::Int(IntType::U8),
                val: 1,
            }],
            term: Terminator::Return(Some(6)),
        });
        caller.blocks.push(BasicBlock {
            id: 3,
            insts: vec![IrInst::ConstInt {
                dst: 7,
                ty: IrType::Int(IntType::U8),
                val: 2,
            }],
            term: Terminator::Return(Some(7)),
        });

        p.functions.push(callee);
        p.functions.push(caller);

        let changed = fold_proven_branches(&mut p, &crate::opt::OptConfig::default());
        assert!(
            !changed,
            "branch on &mut out-param local must NOT be folded"
        );
        assert!(
            matches!(
                p.functions[1].blocks[1].term,
                Terminator::Branch {
                    then_bb: 2,
                    else_bb: 3,
                    ..
                }
            ),
            "expected Branch preserved, got {:?}",
            p.functions[1].blocks[1].term
        );
    }
}
