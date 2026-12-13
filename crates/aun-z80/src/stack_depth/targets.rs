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
        for f in &program.functions {
            let insts = || f.blocks.iter().flat_map(|b| &b.insts);
            let defs: HashMap<_, _> = insts().filter_map(|i| i.dst().map(|d| (d, i))).collect();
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
