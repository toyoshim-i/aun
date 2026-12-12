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
        // A callback passed in by the host or loaded from mutable memory
        // can have additional targets. Keep the assumption in those cases.
        if !self.verified_targets.is_empty() && self.all_calls_closed(program) {
            self.assumptions
                .retain(|a| !a.detail.ends_with("on typed function pointer(s)"));
        }
        Ok(())
    }

    fn all_calls_closed(&self, program: &IrProgram) -> bool {
        use aun_ir::{IrFnTarget, IrInst};
        let mut any = false;
        for f in &program.functions {
            let mut defs = HashMap::new();
            for inst in f.blocks.iter().flat_map(|b| &b.insts) {
                if let IrInst::AddrFn { dst, target } = inst {
                    let name = match *target {
                        IrFnTarget::Fn(id) => &program.functions[id as usize].name,
                        IrFnTarget::Extern(id) => program
                            .naked_bodies
                            .get(&id)
                            .and_then(|b| b.export_name.as_ref())
                            .unwrap_or(&program.externs[id as usize].name),
                    };
                    defs.insert(*dst, name);
                }
            }
            for inst in f.blocks.iter().flat_map(|b| &b.insts) {
                if let IrInst::CallIndirect {
                    addr,
                    sig: Some(sig),
                    ..
                } = inst
                    && let Some(bytes) = program.fn_ptr_sigs[*sig as usize].stack_bytes
                {
                    any = true;
                    if !defs.get(addr).is_some_and(|name| {
                        self.verified_targets.contains(&(name.to_string(), bytes))
                    }) {
                        return false;
                    }
                }
            }
        }
        any
    }
}
