use super::*;

impl Checker {
    /// Registers an `extern "asm" { ... }` block (either top-level or state-scoped).
    pub(super) fn register_extern_asm_block(
        &mut self,
        block: &ExternAsmBlock,
        default_owner_state: Option<(u32, u8)>,
    ) {
        for es in &block.statics {
            let ty = self.resolve_type(&es.ty, es.span, false);
            let in_rom = es.in_rom
                || es.space.as_deref().and_then(|s| self.resolve_addr_space(s))
                    == Some(IrAddrSpace::Code);
            let id = self.program.globals.len() as u32;
            if let Some((mid, sid)) = default_owner_state {
                self.state_globals
                    .insert((mid, sid, es.name.clone()), (id, ty.clone(), es.is_mut));
            } else {
                self.global_ids
                    .insert(es.name.clone(), (id, ty.clone(), es.is_mut));
            }
            if let Some(er) = self.resolve_array_elem_range(&es.ty, es.span) {
                self.global_elem_ranges.insert(id, er);
            }
            self.program.globals.push(IrGlobal {
                name: es.name.clone(),
                ty,
                is_pub: false,
                mutable: es.is_mut,
                in_rom,
                volatile: es.is_volatile,
                fixed_addr: None,
                is_extern: true,
                align: 1,
                soa: false,
                space: es.space.clone(),
                owner_state: default_owner_state,
                owned_by_irq: None,
                export_name: None,
                zero_on_enter: false,
                export_asm_layout: None,
                init: Vec::new(),
            });
        }
        for attr in &block.attrs {
            if attr.name != "no_callback" && attr.name != "cfg" {
                self.error(
                    format!(
                        "unknown or unsupported attribute `#[{}]` on `extern \"asm\"` block",
                        attr.name
                    ),
                    attr.span,
                );
            }
        }
        let block_no_cb = block.attrs.iter().any(|a| a.name == "no_callback");
        for ef in &block.fns {
            let no_callback = block_no_cb || ef.attrs.iter().any(|a| a.name == "no_callback");
            let ef_owner_state = default_owner_state;
            let mut wcet_tstates: Option<u32> = None;
            let mut stack_bytes: Option<u16> = None;
            let mut max_iters: Option<u32> = None;
            let mut loop_bounds: HashMap<String, u32> = HashMap::new();
            for attr in &ef.attrs {
                match attr.name.as_str() {
                    "wcet" => {
                        if attr.args.len() != 1 {
                            self.error(
                                "`#[wcet(...)]` expects a single T-state limit such as `#[wcet(1200T)]`",
                                attr.span,
                            );
                            continue;
                        }
                        let raw = attr.args[0].trim();
                        let digits = raw
                            .strip_suffix('T')
                            .or_else(|| raw.strip_suffix('t'))
                            .unwrap_or(raw);
                        match digits.parse::<u32>() {
                            Ok(ts) => {
                                if wcet_tstates.is_some() {
                                    self.error(
                                        format!(
                                            "duplicate `#[wcet(...)]` attribute on `{}`",
                                            ef.name
                                        ),
                                        attr.span,
                                    );
                                }
                                wcet_tstates = Some(ts);
                            }
                            Err(_) => {
                                self.error(
                                    format!("invalid T-state bound `{raw}` in `#[wcet(...)]`"),
                                    attr.span,
                                );
                            }
                        }
                    }
                    "stack" => {
                        if attr.args.len() != 1 {
                            self.error(
                                "`#[stack(...)]` expects a single byte limit such as `#[stack(24)]`",
                                attr.span,
                            );
                            continue;
                        }
                        let raw = attr.args[0].trim();
                        let digits = raw
                            .strip_suffix('B')
                            .or_else(|| raw.strip_suffix('b'))
                            .unwrap_or(raw);
                        match digits.parse::<u16>() {
                            Ok(bytes) => {
                                if stack_bytes.is_some() {
                                    self.error(
                                        format!(
                                            "duplicate `#[stack(...)]` attribute on `{}`",
                                            ef.name
                                        ),
                                        attr.span,
                                    );
                                }
                                stack_bytes = Some(bytes);
                            }
                            Err(_) => {
                                self.error(
                                    format!("invalid stack byte bound `{raw}` in `#[stack(...)]`"),
                                    attr.span,
                                );
                            }
                        }
                    }
                    "max_iters" => {
                        if attr.args.is_empty() {
                            self.error("`#[max_iters(...)]` expects `N` or `label = N`", attr.span);
                            continue;
                        }
                        for arg in &attr.args {
                            let raw = arg.trim();
                            if let Some((lbl, val_part)) = raw.split_once('=') {
                                let lbl = lbl.trim();
                                let val_part = val_part.trim();
                                if lbl.is_empty() {
                                    self.error(
                                        "empty loop label in `#[max_iters(...)]`",
                                        attr.span,
                                    );
                                    continue;
                                }
                                match val_part.parse::<u32>() {
                                    Ok(n) => {
                                        loop_bounds.insert(lbl.to_string(), n);
                                    }
                                    Err(_) => {
                                        self.error(
                                            format!(
                                                "invalid iteration bound `{val_part}` in `#[max_iters(...)]`"
                                            ),
                                            attr.span,
                                        );
                                    }
                                }
                            } else {
                                match raw.parse::<u32>() {
                                    Ok(n) => {
                                        max_iters = Some(n);
                                    }
                                    Err(_) => {
                                        self.error(
                                            format!(
                                                "invalid iteration bound `{raw}` in `#[max_iters(...)]`"
                                            ),
                                            attr.span,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    "no_callback" | "fixed_mul" | "cfg" => {}
                    other => {
                        self.error(
                            format!(
                                "unknown or unsupported attribute `#[{other}]` on extern function `{}`",
                                ef.name
                            ),
                            attr.span,
                        );
                    }
                }
            }
            if ef.name.starts_with("__aun_bcd_") {
                self.error("extern name uses the reserved BCD helper prefix", ef.span);
            }
            let mut params = Vec::new();
            let mut sig_params = Vec::new();
            for p in &ef.params {
                let pty = self.resolve_type(&p.ty, p.span, true);
                if pty.is_aggregate() {
                    if matches!(pty, IrType::Bcd { .. }) {
                        self.error("extern asm BCD parameters require a reference", p.span);
                    } else {
                        self.error(
                            format!(
                                "`extern \"asm\"` function `{}` cannot take aggregate type `{pty:?}` by value (pass a `&` / `&mut` reference instead)",
                                ef.name
                            ),
                            p.span,
                        );
                    }
                }
                sig_params.push(pty.clone());
                params.push((p.name.clone(), pty, p.reg.clone()));
            }
            let (ret, ret_ty) = match &ef.ret {
                Some((rty, reg)) => {
                    let t = self.resolve_type(rty, ef.span, false);
                    if t.is_aggregate() {
                        self.error(
                            format!(
                                "`extern \"asm\"` function `{}` cannot return aggregate type `{t:?}` by value (pass an `&mut` out-parameter instead)",
                                ef.name
                            ),
                            ef.span,
                        );
                    }
                    (Some((t.clone(), reg.clone())), t)
                }
                None => (None, IrType::Unit),
            };
            let id = self.program.externs.len() as u32;
            for attr in &ef.attrs {
                if attr.name == "fixed_mul" {
                    if attr.args.len() != 1 {
                        self.error(
                            "`#[fixed_mul(...)]` expects a single fixed-point type such as `#[fixed_mul(q8_8)]`",
                            attr.span,
                        );
                        continue;
                    }
                    let raw = attr.args[0].trim();
                    let fixed_ty = if raw == "q8_8" {
                        Some(IrType::Fixed {
                            base: IntType::I16,
                            frac_bits: 8,
                        })
                    } else if raw == "q10_6" {
                        Some(IrType::Fixed {
                            base: IntType::I16,
                            frac_bits: 6,
                        })
                    } else if let Some((ty, _)) = self.type_aliases.get(raw).cloned() {
                        Some(ty)
                    } else if let Some(inner) =
                        raw.strip_prefix("fixed<").and_then(|s| s.strip_suffix('>'))
                        && let Some((b_str, f_str)) = inner.split_once(',')
                    {
                        let base = match b_str.trim() {
                            "u8" => Some(IntType::U8),
                            "i8" => Some(IntType::I8),
                            "u16" => Some(IntType::U16),
                            "i16" => Some(IntType::I16),
                            "u32" => Some(IntType::U32),
                            "i32" => Some(IntType::I32),
                            _ => None,
                        };
                        let frac = f_str.trim().parse::<u8>().ok();
                        match (base, frac) {
                            (Some(b), Some(f)) => Some(IrType::Fixed {
                                base: b,
                                frac_bits: f,
                            }),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let Some(IrType::Fixed { base, frac_bits }) = fixed_ty else {
                        self.error(
                            format!("`#[fixed_mul({raw})]` target must be a fixed-point type"),
                            attr.span,
                        );
                        continue;
                    };
                    let target_ty = IrType::Fixed { base, frac_bits };
                    if sig_params.len() != 2
                        || sig_params[0] != target_ty
                        || sig_params[1] != target_ty
                        || ret_ty != target_ty
                    {
                        self.error(
                            format!(
                                "`#[fixed_mul({raw})]` function `{}` must have signature `({raw}, {raw}) -> {raw}`",
                                ef.name
                            ),
                            attr.span,
                        );
                        continue;
                    }
                    if self.fixed_mul_hooks.insert((base, frac_bits), id).is_some() {
                        self.error(
                            format!("duplicate `#[fixed_mul({raw})]` binding"),
                            attr.span,
                        );
                    }
                }
            }
            let sig = FnSig {
                id,
                is_extern: true,
                is_unsafe: false,
                param_ranges: vec![None; sig_params.len()],
                params: sig_params,
                ret_ty,
                ret_range: None,
            };
            if let Some((mid, sid)) = default_owner_state {
                let mname = &self.program.machines[mid as usize].name;
                let sname = &self.program.machines[mid as usize].states[sid as usize].name;
                let mangled = format!("{mname}::{sname}::{}", ef.name);
                self.state_fns
                    .insert((mid, sid, ef.name.clone()), mangled.clone());
                self.fn_sigs.insert(mangled, sig);
            } else {
                self.fn_sigs.insert(ef.name.clone(), sig);
            }
            let fixed_addr = ef
                .fixed_addr
                .as_ref()
                .and_then(|e| self.eval_fixed_addr(e, "extern fn"));
            self.program.externs.push(IrExternFn {
                name: ef.name.clone(),
                params,
                ret,
                clobbers: ef.clobbers.clone(),
                requires_di: ef.requires_di,
                requires_banks: ef.requires_banks.clone(),
                fixed_addr,
                no_callback,
                owner_state: ef_owner_state,
                wcet_tstates,
                stack_bytes,
                max_iters,
                loop_bounds,
            });
        }
    }
}
