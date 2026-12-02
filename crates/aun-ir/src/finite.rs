//! Bounded finite-value proofs. Unknown inputs stay unknown; enum types are never
//! treated as validity guarantees. This also handles sparse discriminants.
use crate::{
    sccp::{self, ConstVal},
    *,
};
use std::collections::{HashMap, HashSet, VecDeque};

type Set = HashSet<ConstVal>;
type Env = HashMap<u32, Set>;
const LIMIT: usize = 32;

fn singleton(v: ConstVal) -> Set {
    HashSet::from([v])
}
fn eval(
    i: &IrInst,
    env: &Env,
    globals: &HashMap<(u32, u16), Set>,
    addrs: &HashMap<ValueId, (u32, u16)>,
    next: u32,
) -> Option<Set> {
    match i {
        IrInst::ConstInt {
            ty: IrType::Int(it),
            val,
            ..
        } => Some(singleton(ConstVal::Int(*it, *val))),
        IrInst::ConstBool { val, .. } => Some(singleton(ConstVal::Bool(*val))),
        IrInst::LoadLocal { slot, .. } => env.get(&(next + slot)).cloned(),
        IrInst::Phi { dst, .. } => env.get(dst).cloned(),
        IrInst::LoadPtr {
            addr,
            ty,
            volatile: false,
            ..
        } => globals
            .get(addrs.get(addr)?)
            .filter(|set| set.iter().all(|v| v.matches_type(ty)))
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
        IrInst::BinOp {
            op,
            mode,
            ty,
            lhs,
            rhs,
            ..
        } => {
            let (a, b) = (env.get(lhs)?, env.get(rhs)?);
            if a.len() * b.len() > LIMIT {
                return None;
            }
            a.iter()
                .flat_map(|x| {
                    b.iter()
                        .map(move |y| sccp::eval_binop(*op, *mode, ty, *x, *y))
                })
                .collect()
        }
        _ => None,
    }
}
fn addresses(f: &IrFunction) -> HashMap<ValueId, (u32, u16)> {
    let mut map: HashMap<ValueId, (u32, u16)> = HashMap::new();
    for b in &f.blocks {
        for i in &b.insts {
            if let IrInst::AddrGlobal { dst, global } = i {
                map.insert(*dst, (*global, 0));
            }
        }
    }
    loop {
        let mut changed = false;
        for b in &f.blocks {
            for i in &b.insts {
                if let IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } = i
                    && !map.contains_key(dst)
                    && let Some(&(g, off)) = map.get(base)
                    && let Some(new_off) = off.checked_add(*byte_offset)
                {
                    map.insert(*dst, (g, new_off));
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    map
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

// Only infer invariants for private scalar globals whose addresses are used
// exclusively for direct, nonvolatile accesses. Invalidation is tracked per
// global: opaque writes (extern calls, indirect/raw stores, MemFill, fixed
// statics) do not affect unescaped, non-exported private globals unless inline
// assembly names them or references `__aun_ram`.
fn global_values(p: &IrProgram, excluded: &[u32]) -> HashMap<(u32, u16), Set> {
    let has_isr = p.functions.iter().any(|f| p.is_isr_root(f));
    let mut sets: HashMap<(u32, u16), Set> = HashMap::new();
    let mut field_tys: HashMap<(u32, u16), IntType> = HashMap::new();
    for (g, global) in p.globals.iter().enumerate() {
        if excluded.contains(&(g as u32))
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
        let mut add_scalar = |off: u16, it: IntType| {
            // Multi-byte accesses may tear across an interrupt; single-byte
            // accesses are atomic on our 8-bit targets and ISR stores are included
            // in the function scan below.
            if has_isr && it.byte_size() > 1 {
                return;
            }
            let sz = it.byte_size() as usize;
            let start = off as usize;
            let mut raw = 0i64;
            for n in 0..sz {
                let byte = global.init.get(start + n).copied().unwrap_or(0);
                raw |= i64::from(byte) << (n * 8);
            }
            sets.insert(
                (g as u32, off),
                singleton(ConstVal::Int(it, crate::opt::truncate_int(raw, it))),
            );
            field_tys.insert((g as u32, off), it);
        };
        match &global.ty {
            IrType::Int(it) => add_scalar(0, *it),
            IrType::Struct(sid) => {
                if let Some(sdef) = p.structs.get(*sid as usize) {
                    for (_, fty, off) in &sdef.fields {
                        if let IrType::Int(it) = fty {
                            add_scalar(*off, *it);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    for f in &p.functions {
        let addrs = addresses(f);
        let mut env = Env::new();
        // Constants and pure expressions only: do not use assumed global
        // invariants to prove the stores which establish those invariants.
        for b in &f.blocks {
            for i in &b.insts {
                if let IrInst::InlineAsm { template, .. } = i {
                    let idents = asm_identifiers(template);
                    if idents.contains("__aun_ram") {
                        return HashMap::new();
                    }
                    sets.retain(|&(g, _), _| {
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
                {
                    if let Some(&key) = addrs.get(addr) {
                        let expected_ty = field_tys.get(&key).map(|it| IrType::Int(*it));
                        if *volatile || expected_ty.as_ref() != Some(ty) {
                            sets.retain(|&(gg, _), _| gg != key.0);
                        } else if let Some(vs) = env.get(val) {
                            if let Some(s) = sets.get_mut(&key) {
                                s.extend(vs.iter().copied());
                                if s.len() > LIMIT {
                                    sets.remove(&key);
                                }
                            }
                        } else {
                            sets.remove(&key);
                        }
                    }
                }
                i.for_each_use(|v| {
                    if let Some(&(g, _)) = addrs.get(&v) {
                        if !matches!(i, IrInst::LoadPtr { addr, volatile: false, .. } if *addr == v)
                            && !matches!(i, IrInst::StorePtr { addr, val, volatile: false, .. } if *addr == v && *val != v)
                            && !matches!(i, IrInst::FieldAddr { base, .. } if *base == v)
                        {
                            sets.retain(|&(gg, _), _| gg != g);
                        }
                    }
                });
                if let Some(dst) = i.dst() {
                    if let Some(s) = eval(i, &env, &HashMap::new(), &addrs, f.next_val) {
                        env.insert(dst, s);
                    }
                }
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = b.term {
                if let Some(&(g, _)) = addrs.get(&v) {
                    sets.retain(|&(gg, _), _| gg != g);
                }
            }
        }
    }
    sets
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
    if let Some(s) = env.get(&cond) {
        if !s.contains(&ConstVal::Bool(taken)) {
            return None;
        }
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
        ) {
            if let (Some(a), Some(b)) = (env.get(lhs).cloned(), env.get(rhs).cloned()) {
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
    }
    env.insert(cond, singleton(ConstVal::Bool(taken)));
    Some(env)
}

pub fn fold_proven_branches(p: &mut IrProgram, config: &crate::opt::OptConfig) -> bool {
    let globals = if config.prove_private_globals {
        global_values(p, &config.excluded_private_globals)
    } else {
        HashMap::new()
    };
    let mut changed = false;
    for original in &mut p.functions {
        if !original.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i,
                IrInst::Panic {
                    code: PanicCode::InvalidEnum,
                    ..
                }
            )
        }) {
            continue;
        }
        // SSA keeps refinements on a match scrutinee attached to all its uses,
        // including copies introduced by earlier SSA destruction.
        let mut candidate = original.clone();
        crate::ssa::mem2reg(&mut candidate);
        let f = &mut candidate;
        let addrs = addresses(f);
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
        if f.blocks.is_empty() {
            continue;
        }
        let mut inputs = HashMap::from([(f.blocks[0].id, Env::new())]);
        let mut queue = VecDeque::from([f.blocks[0].id]);
        let mut outputs = HashMap::new();
        let mut steps = 0;
        while let Some(id) = queue.pop_front() {
            steps += 1;
            if steps > f.blocks.len() * 128 {
                queue.push_back(id);
                break;
            }
            let b = &f.blocks[positions[&id]];
            let mut env = inputs[&id].clone();
            for i in &b.insts {
                if let IrInst::StoreLocal { slot, val, .. } = i {
                    if let Some(s) = env.get(val).cloned() {
                        env.insert(f.next_val + slot, s);
                    } else {
                        env.remove(&(f.next_val + slot));
                    }
                }
                if let Some(dst) = i.dst() {
                    if let Some(s) = eval(i, &env, &globals, &addrs, f.next_val) {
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
        // Only use proofs after convergence. A partial loop analysis is not sound.
        if !queue.is_empty() {
            continue;
        }
        let mut function_changed = false;
        for b in &mut f.blocks {
            if let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = b.term
            {
                if let Some(s) = outputs.get(&b.id).and_then(|env| env.get(&cond)) {
                    if s.len() == 1 {
                        if let Some(ConstVal::Bool(t)) = s.iter().next() {
                            b.term = Terminator::Goto(if *t { then_bb } else { else_bb });
                            function_changed = true;
                        }
                    }
                }
            }
        }
        if function_changed {
            crate::ssa::destruct_ssa_with_options(
                f,
                config.rematerialize_local_loads,
                config.demote_cross_block_ssa,
            );
            *original = candidate;
            changed = true;
        }
    }
    changed
}
