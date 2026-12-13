//! Compare typed callbacks against their final stack bounds (#526).
use super::*;

impl StackAnalysis {
    pub(crate) fn check_fn_targets(
        &mut self,
        program: &IrProgram,
        mut warnings: Option<&mut Vec<String>>,
    ) -> Result<(), String> {
        for (name, limit) in &program.fn_stack_checks {
            // Function bounds include the CALL address, pointer contracts exclude it.
            match self
                .function_bounds
                .get(&z80_sym(name))
                .and_then(|n| n.checked_sub(2))
            {
                Some(n) if n > *limit => {
                    return Err(format!(
                        "E007: function `{name}` needs {n} stack bytes, exceeding function pointer #[stack({limit})]"
                    ));
                }
                None => {
                    let msg = format!(
                        "cannot verify function pointer #[stack({limit})] for `{name}`: unknown stack bound"
                    );
                    if let Some(w) = &mut warnings {
                        w.push(msg);
                    } else {
                        eprintln!("warning: {msg}");
                    }
                }
                Some(_) => {
                    self.verified_targets.insert((name.clone(), *limit));
                }
            }
        }
        if !self.verified_targets.is_empty() {
            let closed = self.closed_trampolines(program);
            self.assumptions.retain(|a| {
                !a.detail.ends_with("on typed function pointer(s)") || !closed.contains(&a.symbol)
            });
        }
        Ok(())
    }

    fn closed_trampolines(&self, program: &IrProgram) -> HashSet<String> {
        use aun_ir::{IrFnTarget, IrInst};
        // Register-only signatures share the same trampoline. Stacked
        // arguments get signature-specific aliases (see stack_depth).
        let mut groups = HashMap::new();
        let interrupts = !program.isr_entries.is_empty()
            || program
                .functions
                .iter()
                .any(|f| f.interrupt_source.is_some());
        for f in &program.functions {
            let insts = || f.blocks.iter().flat_map(|b| &b.insts);
            if !insts().any(|i| matches!(i, IrInst::CallIndirect { .. })) {
                continue;
            }
            let defs: HashMap<_, _> = insts().filter_map(|i| i.dst().map(|d| (d, i))).collect();
            let sources = stored_callbacks(program, f, interrupts);
            for inst in insts() {
                let IrInst::CallIndirect { addr, sig, .. } = inst else {
                    continue;
                };
                let signature = sig.map(|id| &program.fn_ptr_sigs[id as usize]);
                let group = sig.filter(|_| {
                    signature.is_some_and(|s| {
                        s.params.iter().any(|(ty, r)| {
                            r.eq_ignore_ascii_case("stack") && program.type_size(ty) > 0
                        })
                    })
                });
                let closed = groups.entry(group).or_insert(true);
                let Some(bytes) = signature.and_then(|s| s.stack_bytes) else {
                    *closed = false;
                    continue;
                };
                // Follow all SSA alternatives, including loop-carried values.
                // A cycle alone is not evidence of a concrete function.
                let mut pending = vec![*addr];
                let mut seen = HashSet::new();
                let mut found = false;
                while let Some(v) = pending.pop() {
                    if !seen.insert(v) {
                        continue;
                    }
                    match defs.get(&v).copied() {
                        Some(IrInst::AddrFn { target, .. }) => {
                            let name = match *target {
                                IrFnTarget::Fn(id) => &program.functions[id as usize].name,
                                IrFnTarget::Extern(id) => program
                                    .naked_bodies
                                    .get(&id)
                                    .and_then(|b| b.export_name.as_ref())
                                    .unwrap_or(&program.externs[id as usize].name),
                            };
                            found = true;
                            *closed &= self.verified_targets.contains(&(name.clone(), bytes));
                        }
                        Some(IrInst::Select {
                            true_val,
                            false_val,
                            ..
                        }) => pending.extend([*true_val, *false_val]),
                        Some(IrInst::Phi { incoming, .. }) if !incoming.is_empty() => {
                            pending.extend(incoming.iter().map(|(_, v)| *v))
                        }
                        Some(IrInst::LoadLocal { .. } | IrInst::LoadPtr { .. })
                            if sources.contains_key(&v) =>
                        {
                            pending.extend(sources[&v].iter().copied())
                        }
                        // Host-supplied pointers and memory loads may have other targets.
                        _ => {
                            *closed = false;
                            break;
                        }
                    }
                }
                *closed &= found;
            }
        }
        let mut symbols = HashSet::new();
        for (group, closed) in groups {
            if closed {
                let suffix = group.map_or_else(String::new, |id| format!("_sig{id}"));
                for reg in ["hl", "iy"] {
                    symbols.insert(format!("__aun_jp_{reg}{suffix}"));
                }
            }
        }
        symbols
    }
}

// A callback is known only if every incoming path supplies the same
// typed location. Merge the possible values, never discard a bad path.
fn stored_callbacks(
    program: &IrProgram,
    f: &aun_ir::IrFunction,
    interrupts: bool,
) -> HashMap<u32, HashSet<u32>> {
    use aun_ir::{IrInst::*, IrType};
    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    enum Root {
        Local(u32),
        Global(u32),
    }
    type Facts = HashMap<(Root, u32), (u32, HashSet<u32>)>;
    let cfg = aun_ir::cfg::Cfg::build(f);
    let mut addresses = HashMap::new();
    // SSA definitions dominate uses, even if blocks are stored out of order.
    for &bi in cfg.rpo_indices() {
        for inst in &f.blocks[bi].insts {
            match inst {
                AddrLocal { dst, slot } => {
                    addresses.insert(*dst, (Root::Local(*slot), 0u32));
                }
                AddrGlobal { dst, global } => {
                    let g = &program.globals[*global as usize];
                    if !g.volatile
                        && !g.is_extern
                        && g.fixed_addr.is_none()
                        && g.owned_by_irq.is_none()
                        && !interrupts
                    {
                        addresses.insert(*dst, (Root::Global(*global), 0));
                    }
                }
                FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(root, off)) = addresses.get(base)
                        && let Some(at) = off.checked_add(u32::from(*byte_offset))
                        && at <= u32::from(u16::MAX)
                    {
                        addresses.insert(*dst, (root, at));
                    }
                }
                _ => {}
            }
        }
    }
    let mut escaped_locals = HashSet::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            let mut mark_if_local = |v: u32| {
                if let Some(&(Root::Local(slot), _)) = addresses.get(&v) {
                    escaped_locals.insert(slot);
                }
            };
            match inst {
                FieldAddr { .. }
                | LoadPtr {
                    volatile: false, ..
                } => {}
                StorePtr {
                    val,
                    volatile: false,
                    ..
                } => mark_if_local(*val),
                _ => inst.for_each_use(mark_if_local),
            }
        }
    }
    let clear_escaped = |stored: &mut Facts| {
        stored.retain(|&(r, _), _| matches!(r, Root::Local(s) if !escaped_locals.contains(&s)));
    };
    let mut sources = HashMap::new();
    let mut exits: HashMap<u32, Facts> = HashMap::new();
    let mut work: std::collections::VecDeque<_> = cfg.rpo_indices().iter().copied().collect();
    let index: HashMap<_, _> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    while let Some(bi) = work.pop_front() {
        let bb = &f.blocks[bi];
        // Unvisited back edges start at top. Once visited they can only
        // add targets or invalidate a location. The entry has no facts.
        let mut incoming = cfg.preds(bb.id).iter().filter_map(|p| exits.get(p));
        let mut stored = Facts::new();
        if Some(bb.id) != cfg.entry_block() {
            let Some(first) = incoming.next() else {
                continue;
            };
            stored.clone_from(first);
            for other in incoming {
                stored.retain(|key, (sig, values)| {
                    let Some((id, more)) = other.get(key) else {
                        return false;
                    };
                    if id != sig {
                        return false;
                    }
                    values.extend(more);
                    true
                });
            }
        }
        for inst in &bb.insts {
            match inst {
                AddrLocal { .. } | AddrGlobal { .. } | FieldAddr { .. } | Phi { .. } => {}
                StoreLocal { slot, val, ty } => {
                    let root = Root::Local(*slot);
                    stored.retain(|&(r, _), _| r != root);
                    if let IrType::FnPtr(sig) = ty {
                        stored.insert((root, 0), (*sig, HashSet::from([*val])));
                    }
                }
                StorePtr {
                    addr,
                    val,
                    ty,
                    volatile: false,
                } => {
                    let Some(&(root, off)) = addresses.get(addr) else {
                        clear_escaped(&mut stored);
                        continue;
                    };
                    let size = program.type_size_u32(ty);
                    stored.retain(|&(r, at), _| {
                        r != root || at + 2 <= off || off.saturating_add(size) <= at
                    });
                    if let IrType::FnPtr(sig) = ty {
                        stored.insert((root, off), (*sig, HashSet::from([*val])));
                    }
                }
                LoadLocal {
                    dst,
                    slot,
                    ty: IrType::FnPtr(sig),
                } => {
                    sources.remove(dst);
                    if let Some((id, v)) = stored.get(&(Root::Local(*slot), 0))
                        && id == sig
                    {
                        sources.insert(*dst, v.clone());
                    }
                }
                LoadPtr {
                    dst,
                    addr,
                    ty: IrType::FnPtr(sig),
                    volatile: false,
                } => {
                    sources.remove(dst);
                    if let Some((id, v)) = addresses.get(addr).and_then(|a| stored.get(a))
                        && id == sig
                    {
                        sources.insert(*dst, v.clone());
                    }
                }
                AddrFn { .. }
                | ConstInt { .. }
                | ConstBool { .. }
                | BinOp { .. }
                | UnOp { .. }
                | Cast { .. }
                | FixedInt { .. }
                | IndexAddr { .. }
                | MakeSlice { .. }
                | SlicePtr { .. }
                | SliceLen { .. }
                | StateTag { .. }
                | Check { .. }
                | BcdCompare { .. }
                | BcdByte { .. }
                | LoadLocal { .. }
                | LoadPtr {
                    volatile: false, ..
                }
                | Select { .. } => {}
                InlineAsm { .. } => stored.clear(),
                _ => clear_escaped(&mut stored),
            }
        }
        if exits.get(&bb.id) != Some(&stored) {
            exits.insert(bb.id, stored);
            work.extend(cfg.succs(bb.id).iter().map(|b| index[b]));
        }
    }
    sources
}

#[test]
fn issue526_forget_callbacks_on_possible_aliases() {
    use aun_ir::{IntType, IrInst::*, IrType};
    let p = aun_front::compile_str(0, "static mut CB: u16; pub fn run() {}").unwrap();
    let mut f = p.functions[0].clone();
    f.blocks[0].insts = vec![
        AddrGlobal { dst: 1, global: 0 },
        StorePtr {
            addr: 1,
            val: 2,
            ty: IrType::FnPtr(0),
            volatile: false,
        },
        LoadPtr {
            addr: 1,
            dst: 3,
            ty: IrType::FnPtr(0),
            volatile: false,
        },
    ];
    assert_eq!(
        stored_callbacks(&p, &f, false).get(&3),
        Some(&HashSet::from([2]))
    );
    assert!(stored_callbacks(&p, &f, true).is_empty());
    for barrier in [
        StorePtr {
            addr: 1,
            val: 4,
            ty: IrType::Int(IntType::U8),
            volatile: false,
        },
        StorePtr {
            addr: 9,
            val: 4,
            ty: IrType::Int(IntType::U8),
            volatile: false,
        },
        CallIndirect {
            dst: None,
            addr: 2,
            sig: None,
            args: vec![],
        },
    ] {
        f.blocks[0].insts.insert(2, barrier);
        assert!(stored_callbacks(&p, &f, false).is_empty());
        f.blocks[0].insts.remove(2);
    }
}
