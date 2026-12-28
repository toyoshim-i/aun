use super::*;

impl Checker {
    pub(in crate::check) fn register_naked_fn_decl(
        &mut self,
        sig_name: &str,
        f: &FnDecl,
        owner_state: Option<(u32, u8)>,
    ) -> u32 {
        let mut params = Vec::new();
        let mut sig_params = Vec::new();
        for p in &f.params {
            let pty = self.resolve_type(&p.ty, p.span, true);
            let reg = match &p.reg {
                Some(r) => r.clone(),
                None => {
                    self.error(
                        format!(
                            "`#[naked]` function `{sig_name}` parameter `{}` must specify a register (`in REG` or `in stack`)",
                            p.name
                        ),
                        p.span,
                    );
                    "A".to_string()
                }
            };
            params.push((p.name.clone(), pty.clone(), reg));
            sig_params.push(pty);
        }
        let (ret, ret_ty) = match &f.ret_ty {
            Some(t) => {
                let rty = self.resolve_type(t, f.span, false);
                if rty.is_aggregate() {
                    self.error(
                        format!(
                            "`#[naked]` function `{sig_name}` cannot return aggregate type `{rty:?}` by value"
                        ),
                        f.span,
                    );
                }
                let rreg = match &f.ret_reg {
                    Some(r) => r.clone(),
                    None => {
                        self.error(
                            format!(
                                "`#[naked]` function `{sig_name}` return type must specify a register (`-> T in REG`)"
                            ),
                            f.span,
                        );
                        "A".to_string()
                    }
                };
                (Some((rty.clone(), rreg)), rty)
            }
            None => (None, IrType::Unit),
        };
        let export_name = self.parse_export_attr(&f.attrs, sig_name, "function");
        let asm_sym = export_name.clone().unwrap_or_else(|| sig_name.to_string());
        let mut requires_di = false;
        let mut requires_banks = Vec::new();
        let mut wcet_tstates = None;
        let mut stack_bytes = None;
        let ef_owner_state = owner_state;
        for attr in &f.attrs {
            match attr.name.as_str() {
                "requires" => {
                    for arg in &attr.args {
                        let a = arg.trim();
                        if a == "di" {
                            requires_di = true;
                        } else if let Some(inner) =
                            a.strip_prefix("bank(").and_then(|s| s.strip_suffix(')'))
                        {
                            for b in inner.split('+') {
                                let bt = b.trim();
                                if !bt.is_empty() {
                                    requires_banks.push(bt.to_string());
                                }
                            }
                        }
                    }
                }
                "wcet" => {
                    if let Some(arg) = attr.args.first() {
                        let clean = arg.trim().trim_end_matches('T').trim_end_matches('t');
                        if let Ok(v) = clean.parse::<u32>() {
                            wcet_tstates = Some(v);
                        } else {
                            self.error(
                                format!("invalid `#[wcet({arg})]` cycle budget on `{sig_name}`"),
                                attr.span,
                            );
                        }
                    }
                }
                "stack" => {
                    if let Some(arg) = attr.args.first() {
                        let raw = arg.trim();
                        let digits = raw
                            .strip_suffix('B')
                            .or_else(|| raw.strip_suffix('b'))
                            .unwrap_or(raw);
                        if let Ok(v) = digits.parse::<u16>() {
                            stack_bytes = Some(v);
                        } else {
                            self.error(
                                format!("invalid `#[stack({arg})]` byte budget on `{sig_name}`"),
                                attr.span,
                            );
                        }
                    }
                }
                "naked" | "export" | "cfg" => {}
                other => {
                    self.error(
                        format!(
                            "unknown or unsupported attribute `#[{other}]` on naked function `{sig_name}`"
                        ),
                        attr.span,
                    );
                }
            }
        }
        let clobbers = if f.clobbers.is_empty() {
            None
        } else {
            Some(f.clobbers.clone())
        };
        let id = self.program.externs.len() as u32;
        self.fn_sigs.insert(
            sig_name.to_string(),
            FnSig {
                id,
                is_extern: true,
                is_unsafe: f.is_unsafe,
                param_ranges: vec![None; sig_params.len()],
                params: sig_params,
                ret_ty,
                ret_range: None,
            },
        );
        self.program.externs.push(IrExternFn {
            name: asm_sym,
            params,
            ret,
            clobbers,
            requires_di,
            requires_banks,
            fixed_addr: None,
            no_callback: false,
            owner_state: ef_owner_state,
            wcet_tstates,
            stack_bytes,
            max_iters: None,
            loop_bounds: HashMap::new(),
        });
        self.naked_fn_extern_ids
            .insert(sig_name.to_string(), (id, f.is_exported, export_name));
        id
    }

    pub(in crate::check) fn lower_naked_fn_body(
        &mut self,
        sig_name: &str,
        f: &FnDecl,
        state_ctx: Option<(u32, u8)>,
    ) {
        let Some(&(ext_id, is_exported, ref export_name)) = self.naked_fn_extern_ids.get(sig_name)
        else {
            return;
        };
        let export_name = export_name.clone();
        // Extract the single `asm!(...)` expression (optionally wrapped in `unsafe { ... }`).
        fn extract_single_asm(blk: &Block) -> Option<&Expr> {
            let expr = match (blk.stmts.as_slice(), blk.tail.as_deref()) {
                ([Stmt::Expr(e)], None) => e,
                ([], Some(e)) => e,
                _ => return None,
            };
            match &expr.kind {
                ExprKind::InlineAsm { .. } => Some(expr),
                ExprKind::Unsafe { body } => extract_single_asm(body),
                _ => None,
            }
        }
        let Some(asm_expr) = extract_single_asm(&f.body) else {
            self.error(
                format!(
                    "`#[naked]` function `{sig_name}` body must contain a single `asm!(...)` expression"
                ),
                f.body.span,
            );
            return;
        };
        let ExprKind::InlineAsm {
            template,
            inputs,
            outputs,
            ..
        } = &asm_expr.kind
        else {
            unreachable!()
        };
        if !inputs.is_empty() || !outputs.is_empty() {
            self.error(
                format!(
                    "`#[naked]` function `{sig_name}` cannot use `in(...)`/`out(...)` operands inside `asm!`; declare registers in the function signature"
                ),
                asm_expr.span,
            );
            return;
        }
        let eff_state_ctx = state_ctx.or(self.program.externs[ext_id as usize].owner_state);
        let resolved = self.resolve_asm_template_with_ctx(template, eff_state_ctx, asm_expr.span);
        self.program.naked_bodies.insert(
            ext_id,
            NakedAsmBody {
                template: resolved,
                is_pub: is_exported,
                export_name,
            },
        );
    }

    fn validate_non_naked_reg_abi(
        &mut self,
        sig_name: &str,
        f: &FnDecl,
        sig_params: &[IrType],
        ret_ty: &IrType,
    ) -> (bool, Vec<usize>) {
        let mut ok = true;
        if self
            .program
            .target
            .as_ref()
            .is_some_and(|t| t.resolved_arch() != Ok(TargetArch::Z80))
        {
            self.error(
                format!(
                    "explicit register ABI (`in REG`) on non-naked function `{sig_name}` is only supported on `z80` targets"
                ),
                f.span,
            );
            ok = false;
        }
        if f.params.iter().any(|p| p.name == "self") {
            self.error(
                format!(
                    "explicit register ABI (`in REG`) on `{sig_name}` cannot take a `self` receiver"
                ),
                f.span,
            );
            ok = false;
        }
        if f.attrs.iter().any(|a| a.name == "specialize") {
            self.error(
                format!(
                    "explicit register ABI (`in REG`) on `{sig_name}` cannot be combined with `#[specialize(...)]`"
                ),
                f.span,
            );
            ok = false;
        }
        let is_reg_scalar = |ty: &IrType| {
            ty.is_scalar() && !matches!(ty, IrType::Slice { .. } | IrType::ConstSlice(_))
        };
        let mut p0_sz = 0u16;
        let mut reg_idx = 0usize;
        let mut stack_params: Vec<usize> = Vec::new();
        for (i, (p, pty)) in f.params.iter().zip(sig_params.iter()).enumerate() {
            let Some(reg) = p.reg.as_deref() else {
                self.error(
                    format!(
                        "parameter `{}` of explicit-ABI function `{sig_name}` must specify `in REG`",
                        p.name
                    ),
                    p.span,
                );
                ok = false;
                continue;
            };
            if !is_reg_scalar(pty) {
                self.error(
                    format!(
                        "parameter `{}` of `{sig_name}` has non-register type `{pty:?}`",
                        p.name
                    ),
                    p.span,
                );
                ok = false;
                continue;
            }
            let sz = self.program.type_size(pty);
            if reg.eq_ignore_ascii_case("stack") {
                if !matches!(sz, 1 | 2 | 4) {
                    self.error(
                        format!(
                            "non-naked Z80 `in stack` parameter `{}` ({sz}B) on `{sig_name}` must be 1, 2, or 4 bytes",
                            p.name
                        ),
                        p.span,
                    );
                    ok = false;
                } else {
                    stack_params.push(i);
                }
                continue;
            }
            if !stack_params.is_empty() {
                self.error(
                    format!(
                        "non-naked Z80 register parameter `{}` (`in {reg}`) on `{sig_name}` cannot follow `in stack` parameters",
                        p.name
                    ),
                    p.span,
                );
                ok = false;
                continue;
            }
            match reg_idx {
                0 => {
                    p0_sz = sz;
                    let valid = match sz {
                        1 => reg.eq_ignore_ascii_case("A"),
                        2 => reg.eq_ignore_ascii_case("HL"),
                        4 => reg.eq_ignore_ascii_case("DEHL") || reg.eq_ignore_ascii_case("HLDE"),
                        _ => false,
                    };
                    if !valid {
                        let expected = match sz {
                            1 => "`in A`",
                            2 => "`in HL`",
                            4 => "`in DEHL`",
                            _ => "a supported Z80 register",
                        };
                        self.error(
                            format!(
                                "non-naked Z80 parameter 0 `{}` ({sz}B) on `{sig_name}` must use {expected}, found `in {reg}` (use `#[naked]` for custom registers)",
                                p.name
                            ),
                            p.span,
                        );
                        ok = false;
                    }
                }
                1 => {
                    if p0_sz == 4 {
                        self.error(
                            format!(
                                "non-naked Z80 function `{sig_name}` with 4B parameter 0 in `DEHL` cannot take a 2nd register parameter"
                            ),
                            p.span,
                        );
                        ok = false;
                    } else if f.is_exported
                        && self.current_self_machine.is_none()
                        && p0_sz == 2
                        && sz == 1
                    {
                        self.error(
                            format!(
                                "`pub fn {sig_name}` with (2B, 1B) parameters uses SDCC stack passing for parameter 1 and cannot declare `in {reg}`"
                            ),
                            p.span,
                        );
                        ok = false;
                    } else {
                        let valid = match sz {
                            1 => reg.eq_ignore_ascii_case("E"),
                            2 => reg.eq_ignore_ascii_case("DE"),
                            _ => false,
                        };
                        if !valid {
                            let expected = match sz {
                                1 => "`in E`",
                                2 => "`in DE`",
                                _ => "a supported Z80 register",
                            };
                            self.error(
                                format!(
                                    "non-naked Z80 parameter 1 `{}` ({sz}B) on `{sig_name}` must use {expected}, found `in {reg}` (use `#[naked]` for custom registers)",
                                    p.name
                                ),
                                p.span,
                            );
                            ok = false;
                        }
                    }
                }
                _ => {
                    self.error(
                        format!(
                            "non-naked Z80 register ABI on `{sig_name}` supports at most 2 register parameters (use `in stack` or `#[naked]` for additional parameters)"
                        ),
                        p.span,
                    );
                    ok = false;
                }
            }
            reg_idx += 1;
        }
        if *ret_ty == IrType::Unit {
            if let Some(ref rreg) = f.ret_reg {
                self.error(
                    format!(
                        "unit-returning function `{sig_name}` cannot specify return register `in {rreg}`"
                    ),
                    f.span,
                );
                ok = false;
            }
        } else {
            let Some(rreg) = f.ret_reg.as_deref() else {
                self.error(
                    format!(
                        "explicit-ABI function `{sig_name}` with non-unit return type must specify `-> T in REG`"
                    ),
                    f.span,
                );
                return (false, Vec::new());
            };
            if !is_reg_scalar(ret_ty) {
                self.error(
                    format!(
                        "explicit-ABI function `{sig_name}` return type `{ret_ty:?}` is not register-returned"
                    ),
                    f.span,
                );
                ok = false;
            } else {
                let rsz = self.program.type_size(ret_ty);
                let valid = match rsz {
                    1 => rreg.eq_ignore_ascii_case("A"),
                    2 => rreg.eq_ignore_ascii_case("HL"),
                    4 => rreg.eq_ignore_ascii_case("DEHL") || rreg.eq_ignore_ascii_case("HLDE"),
                    _ => false,
                };
                if !valid {
                    let expected = match rsz {
                        1 => "`in A`",
                        2 => "`in HL`",
                        4 => "`in DEHL`",
                        _ => "a supported Z80 register",
                    };
                    self.error(
                        format!(
                            "non-naked Z80 return value ({rsz}B) on `{sig_name}` must use {expected}, found `in {rreg}` (use `#[naked]` for custom registers)"
                        ),
                        f.span,
                    );
                    ok = false;
                }
            }
        }
        if ok {
            (true, stack_params)
        } else {
            (false, Vec::new())
        }
    }

    pub(in crate::check) fn register_fn_decl(&mut self, sig_name: &str, f: &FnDecl) -> u32 {
        if !f.clobbers.is_empty() {
            self.error(
                format!(
                    "`clobbers(...)` on `{sig_name}` requires `#[naked]` (non-naked functions have compiler-computed clobbers)"
                ),
                f.span,
            );
        }
        let has_reg_abi = f.params.iter().any(|p| p.reg.is_some()) || f.ret_reg.is_some();
        if sig_name.starts_with("__aun_bcd_") && f.span.file_id != u16::MAX {
            self.error("function name uses the reserved BCD helper prefix", f.span);
        }

        let mut sig_params = Vec::new();
        let mut param_ranges = Vec::new();
        let mut param_elem_ranges = Vec::new();
        for p in &f.params {
            let (pty, prange) = self.resolve_type_with_range(&p.ty, p.span, true);
            let pelem = self.resolve_array_elem_range(&p.ty, p.span);
            sig_params.push(pty);
            param_ranges.push(prange);
            param_elem_ranges.push(pelem);
        }
        let ret_is_ref_or_slice = matches!(
            f.ret_ty,
            Some(TypeExpr::Ref { .. } | TypeExpr::Slice { .. })
        );
        let (ret_ty, ret_range) = match &f.ret_ty {
            Some(t) => self.resolve_type_with_range(t, f.span, ret_is_ref_or_slice),
            None => (IrType::Unit, None),
        };
        let id = self.program.functions.len() as u32;
        if let IrType::Ref {
            mutable: ret_mut, ..
        }
        | IrType::Slice {
            mutable: ret_mut, ..
        } = &ret_ty
        {
            let is_c_export =
                f.is_pub && self.current_self_type.is_none() && self.current_self_machine.is_none();
            let has_disallowed_attr = f.attrs.iter().any(|a| {
                matches!(
                    a.name.as_str(),
                    "export" | "interrupt" | "isr_entry" | "entry" | "pre_init" | "naked"
                )
            });
            if is_c_export || has_disallowed_attr {
                self.error(
                    format!(
                        "function `{sig_name}` cannot return a second-class reference/slice across a public/hardware ABI boundary (AD-3)"
                    ),
                    f.span,
                );
            }
            let ref_params: Vec<(usize, bool)> = sig_params
                .iter()
                .enumerate()
                .filter_map(|(idx, pty)| match pty {
                    IrType::Ref { mutable, .. } | IrType::Slice { mutable, .. } => {
                        Some((idx, *mutable))
                    }
                    _ => None,
                })
                .collect();
            if ref_params.len() != 1 {
                self.error(
                    format!(
                        "second-class reference/slice return on `{sig_name}` requires exactly one reference parameter (Level-1 AD-3), found {}",
                        ref_params.len()
                    ),
                    f.span,
                );
            } else {
                let (param_idx, param_mut) = ref_params[0];
                if *ret_mut && !param_mut {
                    self.error(
                        format!(
                            "function `{sig_name}` cannot return a mutable reference/slice from an immutable input reference (AD-3)"
                        ),
                        f.span,
                    );
                } else {
                    self.fn_ref_return_param
                        .insert(id, (param_idx, f.params[param_idx].name.clone(), *ret_mut));
                }
            }
        }
        let (is_fixed_abi, fixed_abi_stack_params) = if has_reg_abi {
            self.validate_non_naked_reg_abi(sig_name, f, &sig_params, &ret_ty)
        } else {
            (false, Vec::new())
        };
        if param_ranges.iter().any(|r| r.is_some()) {
            self.fn_param_ranges.insert(id, param_ranges.clone());
        }
        if param_elem_ranges.iter().any(|r| r.is_some()) {
            self.fn_param_elem_ranges.insert(id, param_elem_ranges);
        }
        if let Some(rr) = ret_range {
            self.fn_ret_ranges.insert(id, rr);
        }
        if !self.fn_sigs.get(sig_name).is_some_and(|s| s.is_extern) {
            self.fn_sigs.insert(
                sig_name.to_string(),
                FnSig {
                    id,
                    is_extern: false,
                    is_unsafe: f.is_unsafe,
                    params: sig_params.clone(),
                    param_ranges,
                    ret_ty: ret_ty.clone(),
                    ret_range,
                },
            );
        }

        let is_test = f.attrs.iter().any(|a| a.name == "test");
        let reentrant_attr = f.attrs.iter().find(|a| a.name == "reentrant");
        let is_reentrant = reentrant_attr.is_some();
        let mut reentrant_budget = None;
        if let Some(attr) = reentrant_attr
            && !attr.args.is_empty()
        {
            match attr.args.as_slice() {
                [arg] => {
                    let parsed = arg
                        .strip_prefix("max_depth=")
                        .and_then(|s| s.parse::<u16>().ok());
                    match parsed {
                        Some(n) if (1..=255).contains(&n) => {
                            let gid = self.program.globals.len() as u32;
                            self.program.globals.push(IrGlobal {
                                name: format!("__aun_rdepth_{}", sig_name.replace("::", "__")),
                                ty: IrType::Int(IntType::U8),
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
                                export_asm_layout: None,
                                zero_on_enter: false,
                                init: vec![0u8],
                            });
                            self.reentrant_depth_globals.insert(id, (gid, n));
                            reentrant_budget = Some(ReentrantBudget {
                                max_depth: n,
                                enforced: false,
                            });
                        }
                        _ => {
                            self.error(
                                "`#[reentrant(max_depth = N)]` expects an integer `1..=255`",
                                attr.span,
                            );
                        }
                    }
                }
                _ => {
                    self.error(
                        "`#[reentrant]` accepts at most one argument: `max_depth = N`",
                        attr.span,
                    );
                }
            }
        }
        let parse_prio = |args: &[String]| -> Option<u8> {
            args.iter().find_map(|arg| {
                arg.strip_prefix("prio=")
                    .or_else(|| arg.strip_prefix("prio(").and_then(|s| s.strip_suffix(')')))
                    .and_then(|s| s.parse::<u8>().ok())
            })
        };
        let interrupt_attr = f.attrs.iter().find(|a| a.name == "interrupt");
        let interrupt_source = interrupt_attr.and_then(|a| a.args.first().cloned());
        let isr_priority = interrupt_attr.and_then(|attr| parse_prio(&attr.args));
        let isr_entry = f
            .attrs
            .iter()
            .find(|a| a.name == "isr_entry")
            .map(|isr_attr| parse_prio(&isr_attr.args).unwrap_or(0));
        if let Some(entry_attr) = f.attrs.iter().find(|a| a.name == "entry") {
            if !entry_attr.args.is_empty() {
                self.error("`#[entry]` does not take arguments", entry_attr.span);
            }
            if !f.is_pub {
                self.error(
                    format!("`#[entry]` function `{sig_name}` must be declared `pub fn`"),
                    entry_attr.span,
                );
            }
            if is_test {
                self.error(
                    format!("`#[entry]` cannot be combined with `#[test]` on `{sig_name}`"),
                    entry_attr.span,
                );
            }
            if let Some(prev_id) = self.program.entry_fn {
                let prev_name = self
                    .program
                    .functions
                    .get(prev_id as usize)
                    .map(|pf| pf.name.as_str())
                    .unwrap_or("<unknown>");
                self.error(
                    format!(
                        "multiple `#[entry]` functions declared: `{prev_name}` and `{sig_name}`"
                    ),
                    entry_attr.span,
                );
            } else {
                self.program.entry_fn = Some(id);
            }
        }
        if let Some(pre_init_attr) = f.attrs.iter().find(|a| a.name == "pre_init") {
            if !pre_init_attr.args.is_empty() {
                self.error("`#[pre_init]` does not take arguments", pre_init_attr.span);
            }
            if !f.params.is_empty() || ret_ty != IrType::Unit {
                self.error(
                    format!(
                        "`#[pre_init]` function `{sig_name}` must take no parameters and return `()`"
                    ),
                    pre_init_attr.span,
                );
            }
            if is_test
                || is_reentrant
                || interrupt_attr.is_some()
                || f.attrs.iter().any(|a| {
                    matches!(
                        a.name.as_str(),
                        "entry" | "isr_entry" | "hot" | "space" | "naked"
                    )
                })
            {
                self.error(
                    format!(
                        "`#[pre_init]` on `{sig_name}` cannot be combined with `#[entry]`, `#[interrupt]`, `#[isr_entry]`, `#[test]`, `#[reentrant]`, `#[hot]`, `#[space]`, or `#[naked]`"
                    ),
                    pre_init_attr.span,
                );
            }
            if let Some(prev_id) = self.program.pre_init_fn {
                let prev_name = self
                    .program
                    .functions
                    .get(prev_id as usize)
                    .map(|pf| pf.name.as_str())
                    .unwrap_or("<unknown>");
                self.error(
                    format!(
                        "multiple `#[pre_init]` functions declared: `{prev_name}` and `{sig_name}`"
                    ),
                    pre_init_attr.span,
                );
            } else {
                self.program.pre_init_fn = Some(id);
            }
        }
        let mut isr_using: Option<u8> = None;
        if let Some(ia) = interrupt_attr {
            for arg in ia.args.iter().skip(1) {
                if let Some(raw) = arg
                    .strip_prefix("using(")
                    .and_then(|s| s.strip_suffix(')'))
                    .or_else(|| arg.strip_prefix("using="))
                {
                    let target_cpu = self
                        .program
                        .target
                        .as_ref()
                        .and_then(|t| t.resolved_cpu().ok());
                    let target_arch = target_cpu.map(aun_ir::TargetCpu::arch);
                    match raw {
                        "bank1" | "bank2" | "bank3" => {
                            if target_arch.is_some_and(|a| a != TargetArch::Mcs51) {
                                self.error(
                                    format!(
                                        "`using({raw})` register bank selection is only supported on `mcs51` targets"
                                    ),
                                    ia.span,
                                );
                            } else {
                                isr_using = Some(match raw {
                                    "bank1" => 1,
                                    "bank2" => 2,
                                    "bank3" => 3,
                                    _ => unreachable!(),
                                });
                            }
                        }
                        "shadow" => {
                            if target_arch.is_some_and(|a| a != TargetArch::Z80) {
                                self.error(
                                    "`using(shadow)` register bank selection is only supported on `z80` targets"
                                        .to_string(),
                                    ia.span,
                                );
                            } else if let Some(aun_ir::TargetCpu::Z80(variant)) = target_cpu
                                && !variant.has_shadow_regs()
                            {
                                self.error(
                                    format!(
                                        "`using(shadow)` is not supported on `z80({})` (CPU has no alternate register set)",
                                        aun_ir::TargetCpu::Z80(variant).canonical_variant()
                                    ),
                                    ia.span,
                                );
                            } else if self.program.target.as_ref().is_some_and(|t| {
                                t.allow_regs
                                    .iter()
                                    .any(|r| aun_ir::backend::is_z80_shadow_reg(r))
                            }) {
                                self.error(
                                    "`#[interrupt(..., using(shadow))]` cannot be combined with shadow registers in target `allow_regs(...)`"
                                        .to_string(),
                                    ia.span,
                                );
                            } else if let Some(prev) = self
                                .program
                                .functions
                                .iter()
                                .find(|pf| pf.isr_using == Some(aun_ir::ISR_USING_SHADOW))
                            {
                                self.error(
                                    format!(
                                        "multiple `#[interrupt(..., using(shadow))]` handlers declared: `{}` and `{sig_name}` (Z80 has only one alternate register bank)",
                                        prev.name
                                    ),
                                    ia.span,
                                );
                            } else {
                                isr_using = Some(aun_ir::ISR_USING_SHADOW);
                            }
                        }
                        _ => {
                            self.error(
                                format!(
                                    "invalid register set `{raw}` in `#[interrupt(..., using(...))]`; expected `bank1`, `bank2`, `bank3` (mcs51), or `shadow` (z80)"
                                ),
                                ia.span,
                            );
                        }
                    }
                }
            }
        }
        if let Some(ref src_name) = interrupt_source {
            if !sig_params.is_empty() || ret_ty != IrType::Unit {
                self.error(
                    format!(
                        "`#[interrupt({src_name})]` handler `{sig_name}` must have signature `fn()`"
                    ),
                    f.span,
                );
            }
            if let Some(target) = &self.program.target {
                let exists = target
                    .interrupt_controllers
                    .iter()
                    .any(|ic| ic.sources.iter().any(|s| &s.name == src_name));
                if !exists {
                    self.error(
                        format!("unknown interrupt source `{src_name}` in `#[interrupt]`"),
                        f.span,
                    );
                }
            }
        }
        let expected_panic = f
            .attrs
            .iter()
            .find(|a| a.name == "should_panic")
            .and_then(|a| a.args.first())
            .and_then(|name| PanicCode::from_name(name));

        let mut locals: Vec<LocalSlot> = f
            .params
            .iter()
            .zip(sig_params)
            .enumerate()
            .map(|(i, (p, ty))| {
                LocalSlot::new(
                    i as SlotId,
                    p.name.clone(),
                    if ty.is_aggregate() {
                        IrType::Ref {
                            mutable: false,
                            inner: Box::new(ty),
                        }
                    } else {
                        ty
                    },
                    false,
                )
            })
            .collect();

        let mir_ret_ty = if ret_ty.is_aggregate() {
            let sret_slot = locals.len() as SlotId;
            locals.push(LocalSlot::new(
                sret_slot,
                "__sret".to_string(),
                IrType::Ref {
                    mutable: true,
                    inner: Box::new(ret_ty.clone()),
                },
                false,
            ));
            self.fn_sret.insert(id, (sret_slot, ret_ty));
            IrType::Unit
        } else {
            ret_ty
        };

        let owner_state = None;
        let mock_target = f
            .attrs
            .iter()
            .find(|a| a.name == "mock")
            .and_then(|a| a.args.first().cloned())
            .filter(|s| !s.is_empty());

        let mut cycle_budget = None;
        if let Some(budget_attr) = f.attrs.iter().find(|a| a.name == "budget") {
            if budget_attr.args.len() != 1 {
                self.error(
                    "`#[budget(...)]` expects a single argument such as `#[budget(8000T)]` or `#[budget(vblank = 8000T)]`",
                    budget_attr.span,
                );
            } else {
                let raw = budget_attr.args[0].trim();
                let (label, val_part) = if let Some((lhs, rhs)) = raw.split_once('=') {
                    let lbl = lhs.trim();
                    if lbl.is_empty() {
                        self.error("empty budget label in `#[budget(...)]`", budget_attr.span);
                    }
                    (Some(lbl.to_string()), rhs.trim())
                } else {
                    (None, raw)
                };
                let digits = val_part
                    .strip_suffix('T')
                    .or_else(|| val_part.strip_suffix('t'))
                    .unwrap_or(val_part);
                match digits.parse::<u32>() {
                    Ok(limit) => {
                        cycle_budget = Some((label, limit));
                    }
                    Err(_) => {
                        self.error(
                            format!("invalid T-state limit `{val_part}` in `#[budget(...)]`"),
                            budget_attr.span,
                        );
                    }
                }
            }
        }

        let mut requires_di = false;
        let mut requires_banks = Vec::new();
        for attr in f.attrs.iter().filter(|a| a.name == "requires") {
            for arg in &attr.args {
                let a = arg.trim();
                if a == "di" {
                    requires_di = true;
                } else if let Some(inner) =
                    a.strip_prefix("bank(").and_then(|s| s.strip_suffix(')'))
                {
                    for b in inner.split('+') {
                        let bt = b.trim();
                        if !bt.is_empty() {
                            requires_banks.push(bt.to_string());
                        }
                    }
                }
            }
        }
        let export_name = self.parse_export_attr(&f.attrs, sig_name, "function");
        if is_test && export_name.is_some() {
            self.error(
                format!("`#[export]` cannot be combined with `#[test]` on `{sig_name}`"),
                f.span,
            );
        }

        let mut seen_inline_always = false;
        let mut seen_inline_never = false;
        let mut seen_cold = false;
        let mut seen_hot = false;
        let mut specialize_params: Vec<usize> = Vec::new();
        let mut fn_space: Option<String> = None;
        let mut fn_space_recursive = false;
        let mut track_caller = false;
        for attr in &f.attrs {
            match attr.name.as_str() {
                "inline" => {
                    if attr.args.is_empty() {
                        seen_inline_always = true;
                    } else if attr.args.len() == 1 {
                        match attr.args[0].as_str() {
                            "always" => seen_inline_always = true,
                            "never" => seen_inline_never = true,
                            other => {
                                self.error(
                                    format!(
                                        "unknown `#[inline(...)]` mode `{other}` (expected `always` or `never`)"
                                    ),
                                    attr.span,
                                );
                            }
                        }
                    } else {
                        self.error(
                            "`#[inline(...)]` expects at most one argument (`always` or `never`)",
                            attr.span,
                        );
                    }
                }
                "cold" => {
                    if !attr.args.is_empty() {
                        self.error("`#[cold]` takes no arguments", attr.span);
                    }
                    seen_cold = true;
                    seen_inline_never = true;
                }
                "hot" => {
                    if !attr.args.is_empty() {
                        self.error("`#[hot]` takes no arguments", attr.span);
                    }
                    seen_hot = true;
                }
                "specialize" => {
                    if attr.args.is_empty() {
                        self.error(
                            "`#[specialize(...)]` requires at least one parameter name",
                            attr.span,
                        );
                    }
                    for pname in &attr.args {
                        let Some(slot_idx) = locals.iter().position(|l| l.name == *pname) else {
                            self.error(
                                format!(
                                    "unknown parameter `{pname}` in `#[specialize]` on `{sig_name}`"
                                ),
                                attr.span,
                            );
                            continue;
                        };
                        if pname == "self" || pname == "__sret" {
                            self.error(
                                format!(
                                    "`#[specialize({pname})]` on `{sig_name}` cannot specialize receiver or return slot"
                                ),
                                attr.span,
                            );
                            continue;
                        }
                        if !matches!(
                            locals[slot_idx].ty,
                            IrType::Bool | IrType::Int(_) | IrType::Enum { .. }
                        ) {
                            self.error(
                                format!(
                                    "`#[specialize({pname})]` on `{sig_name}` requires a scalar integer, bool, or enum parameter, found `{:?}`",
                                    locals[slot_idx].ty
                                ),
                                attr.span,
                            );
                            continue;
                        }
                        if specialize_params.contains(&slot_idx) {
                            self.error(
                                format!(
                                    "duplicate parameter `{pname}` in `#[specialize]` on `{sig_name}`"
                                ),
                                attr.span,
                            );
                            continue;
                        }
                        specialize_params.push(slot_idx);
                    }
                }
                "space" => {
                    let valid_arity = attr.args.len() == 1
                        || (attr.args.len() == 2 && attr.args[1].trim() == "recursive");
                    if !valid_arity || attr.args[0].trim().is_empty() {
                        self.error(
                            "`#[space(Name)]` or `#[space(Name, recursive)]` expected on function",
                            attr.span,
                        );
                    } else {
                        let sname = attr.args[0].trim().to_string();
                        if let Some(ref td) = self.program.target {
                            let valid = td.spaces.iter().any(|s| s.name == sname)
                                || td
                                    .bank_groups
                                    .iter()
                                    .any(|bg| bg.banks.iter().any(|b| b.name == sname));
                            if !valid {
                                self.error(
                                    format!(
                                        "unknown target memory space `{sname}` in `#[space({sname})]` on function `{sig_name}`"
                                    ),
                                    attr.span,
                                );
                            }
                        }
                        fn_space = Some(sname);
                        if attr.args.len() == 2 {
                            fn_space_recursive = true;
                        }
                    }
                }
                "track_caller" => {
                    track_caller = true;
                }
                "test" | "should_panic" | "reentrant" | "interrupt" | "isr_entry" | "entry"
                | "pre_init" | "mock" | "budget" | "requires" | "export" | "fixed_rounding"
                | "cfg" => {}
                other => {
                    self.error(
                        format!(
                            "unknown or unsupported attribute `#[{other}]` on function `{sig_name}`"
                        ),
                        attr.span,
                    );
                }
            }
        }
        if !specialize_params.is_empty() {
            if is_reentrant {
                self.error(
                    format!(
                        "function `{sig_name}` cannot combine `#[specialize]` with `#[reentrant]`"
                    ),
                    f.span,
                );
            }
            if interrupt_source.is_some() {
                self.error(
                    format!(
                        "function `{sig_name}` cannot combine `#[specialize]` with `#[interrupt]`"
                    ),
                    f.span,
                );
            }
            specialize_params.sort_unstable();
        }
        if seen_hot && seen_cold {
            self.error(
                format!("function `{sig_name}` cannot combine `#[hot]` with `#[cold]`"),
                f.span,
            );
        }
        if seen_inline_always && seen_inline_never {
            self.error(
                format!(
                    "function `{sig_name}` cannot combine `#[inline]`/`#[inline(always)]` with `#[inline(never)]`/`#[cold]`"
                ),
                f.span,
            );
        }
        let inline_hint = if seen_inline_never {
            InlineHint::Never
        } else if seen_inline_always {
            InlineHint::Always
        } else {
            InlineHint::Auto
        };

        self.program.functions.push(IrFunction {
            id,
            name: sig_name.to_string(),
            is_pub: f.is_exported,
            inline_hint,
            is_hot: seen_hot,
            is_cold: seen_cold,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: locals.len(),
            locals,
            ret_ty: mir_ret_ty,
            is_test,
            expected_panic,
            is_reentrant,
            reentrant_budget,
            interrupt_source,
            isr_entry,
            isr_priority,
            isr_using,
            requires_banks,
            requires_di,
            overlay_state: None,
            owner_state,
            mock_target,
            export_name,
            cycle_budget,
            source_file: (f.span.file_id != u16::MAX).then_some(f.span.file_id),
            opt_goal: None,
            specialize_params,
            space: fn_space,
            space_recursive: fn_space_recursive,
            is_fixed_abi,
            fixed_abi_stack_params,
            has_enum_match: false,
            track_caller,
            loop_bounds: HashMap::new(),
            blocks: vec![BasicBlock::default()],
            next_val: 0,
        });
        id
    }

    /// Resolves `impl Machine::State` / `impl Machine::Parent::Child` to `(machine_id, state_id)` (#849).
    pub(super) fn resolve_impl_state_target(&self, target: &str) -> Option<(u32, u8)> {
        let (mname, sname) = target.split_once("::")?;
        let &mid = self.machine_ids.get(mname)?;
        let sid = self.program.machines[mid as usize]
            .states
            .iter()
            .find(|s| s.name == sname)?
            .id;
        Some((mid, sid))
    }

    /// Registers a state-scoped private helper function defined in `state S { fn ... }` or
    /// `impl Machine::State { fn ... }` without adding it to the machine's dispatch table (#849).
    pub(super) fn register_state_private_fn(&mut self, mid: u32, sid: u8, f: &FnDecl) {
        let mname = self.program.machines[mid as usize].name.clone();
        let sname = self.program.machines[mid as usize].states[sid as usize]
            .name
            .clone();
        if f.is_pub {
            self.error(
                format!(
                    "state-scoped helper `{}` in `{mname}::{sname}` is private to its state and cannot be `pub`",
                    f.name
                ),
                f.span,
            );
        }
        if f.params.first().is_some_and(|p| p.name == "self") {
            self.error(
                format!(
                    "state-scoped helper `{}` in `{mname}::{sname}` cannot take `self`; use `on {sname} {{ ... }}` for machine dispatch methods",
                    f.name
                ),
                f.span,
            );
            return;
        }
        let mangled = format!("{mname}::{sname}::{}", f.name);
        if self.state_fns.contains_key(&(mid, sid, f.name.clone()))
            || self.fn_sigs.contains_key(&mangled)
        {
            self.error(
                format!(
                    "duplicate state-scoped helper `{}` in `{mname}::{sname}`",
                    f.name
                ),
                f.span,
            );
            return;
        }
        if f.attrs.iter().any(|a| a.name == "naked") {
            let naked_sym = mangled.replace("::", "__");
            let _eid = self.register_naked_fn_decl(&naked_sym, f, Some((mid, sid)));
            self.state_fns.insert((mid, sid, f.name.clone()), naked_sym);
            return;
        }
        let fid = self.register_fn_decl(&mangled, f);
        self.program.functions[fid as usize].is_pub = false;
        self.program.functions[fid as usize].owner_state = Some((mid, sid));
        let bnd_overlay = {
            let mdef = &self.program.machines[mid as usize];
            mdef.enclosing_boundary(sid).and_then(|bsid| {
                mdef.states[bsid as usize]
                    .overlay_slot
                    .clone()
                    .map(|sl| (sl, mdef.states[bsid as usize].name.clone()))
            })
        };
        if let Some(ovl) = bnd_overlay {
            self.program.functions[fid as usize].overlay_state = Some(ovl);
        }
        self.state_fns.insert((mid, sid, f.name.clone()), mangled);
    }

    /// Registers a state-scoped `const` item defined inside `state S { ... }` or
    /// `impl Machine::State { ... }` with `owner_state = Some((mid, sid))` (#849).
    pub(super) fn register_state_const(&mut self, mid: u32, sid: u8, c: &ConstDecl) {
        let ty = self.resolve_type(&c.ty, c.span, false);
        let space_attr: Option<String> = c
            .attrs
            .iter()
            .find(|a| a.name == "space")
            .and_then(|a| a.args.first().cloned());
        if matches!(
            ty,
            IrType::Array { .. } | IrType::Struct(_) | IrType::Bcd { .. }
        ) {
            if let Some(ref sname) = space_attr
                && self.program.target.is_some()
                && self.resolve_addr_space(sname).is_none()
            {
                self.error(format!("unknown target address space `{sname}`"), c.span);
            }
            if let Some(init) = self.eval_const_bytes(&c.value, &ty) {
                let export_name = self.parse_export_attr(&c.attrs, &c.name, "const");
                let mut align = 1u16;
                for attr in &c.attrs {
                    if attr.name == "layout" {
                        let (_, a) = self.parse_layout_attr(attr);
                        if let Some(n) = a {
                            align = n;
                        }
                    } else if attr.name == "align"
                        && let Some(n) = attr.args.first().and_then(|s| s.parse::<u16>().ok())
                    {
                        align = n;
                    }
                }
                align = align.max(self.type_align(&ty));
                let mname = &self.program.machines[mid as usize].name;
                let sname = &self.program.machines[mid as usize].states[sid as usize].name;
                let mangled = format!("{mname}__{}__{}", sname.replace("::", "__"), c.name);
                let id = self.program.globals.len() as u32;
                if let Some(er) = self.resolve_array_elem_range(&c.ty, c.span) {
                    self.global_elem_ranges.insert(id, er);
                    self.check_const_array_elem_range(&ty, &init, er, c.span);
                }
                self.state_globals
                    .insert((mid, sid, c.name.clone()), (id, ty.clone(), false));
                self.program.globals.push(IrGlobal {
                    name: mangled,
                    ty,
                    is_pub: false,
                    mutable: false,
                    in_rom: true,
                    volatile: false,
                    fixed_addr: None,
                    is_extern: false,
                    align,
                    soa: false,
                    space: space_attr,
                    owner_state: Some((mid, sid)),
                    owned_by_irq: None,
                    export_name,
                    zero_on_enter: false,
                    export_asm_layout: None,
                    init,
                });
            } else {
                self.error(
                    "const aggregate initializer must be a compile-time constant",
                    c.span,
                );
            }
        } else {
            if space_attr.is_some() || c.attrs.iter().any(|a| a.name == "space") {
                self.error(
                    "`#[space(...)]` is only supported on aggregate `const` items (arrays, structs, or `bcd`)",
                    c.span,
                );
            }
            if let Some(v) = self.eval_const_expr(&c.value, &ty) {
                self.consts.insert(c.name.clone(), (ty, v));
            } else {
                self.error("const initializer must be a compile-time constant", c.span);
            }
        }
    }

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

    pub(in crate::check) fn lower_functions(&mut self, file: &File) {
        let mut machine_impls: HashMap<u32, Vec<&ImplDecl>> = HashMap::new();
        for item in &file.items {
            if let Item::Impl(imp) = item
                && let Some(&mid) = self.machine_ids.get(&imp.target)
            {
                machine_impls.entry(mid).or_default().push(imp);
            }
        }
        let mut top_fn_idx = 0usize;
        for item in &file.items {
            match item {
                Item::Fn(f) => {
                    if f.attrs.iter().any(|a| a.name == "naked") {
                        self.lower_naked_fn_body(&f.name, f, None);
                    } else {
                        let id = self.top_fn_ids[top_fn_idx] as usize;
                        top_fn_idx += 1;
                        let mut lowerer = FnLowerer::new(self, id, None);
                        lowerer.lower_fn(f);
                    }
                }
                Item::Machine(m) => {
                    let mid = self.machine_ids[&m.name];
                    self.current_self_machine = Some(mid);
                    let extra_impls = machine_impls.get(&mid).map(Vec::as_slice).unwrap_or(&[]);
                    let mut lowered_fids: HashSet<u32> = HashSet::new();
                    for method in m
                        .methods
                        .iter()
                        .chain(extra_impls.iter().flat_map(|imp| imp.methods.iter()))
                    {
                        let mangled = format!("{}::{}", m.name, method.name);
                        if let Some(sig) = self.fn_sigs.get(&mangled).cloned()
                            && lowered_fids.insert(sig.id)
                        {
                            let mut lowerer =
                                FnLowerer::new(self, sig.id as usize, Some((mid, None, false)));
                            lowerer.lower_fn(method);
                        }
                    }
                    let all_on_blocks: Vec<&OnStateBlock> = m
                        .on_blocks
                        .iter()
                        .chain(extra_impls.iter().flat_map(|imp| imp.on_blocks.iter()))
                        .collect();
                    for ob in &all_on_blocks {
                        if ob.state_name == "_" {
                            continue;
                        }
                        let state_id_opt = self.program.machines[mid as usize]
                            .states
                            .iter()
                            .find(|s| s.name == ob.state_name)
                            .map(|s| s.id);
                        let Some(sid) = state_id_opt else {
                            continue;
                        };
                        for method in &ob.methods {
                            let mangled = format!("{}::{}::{}", m.name, ob.state_name, method.name);
                            if method.attrs.iter().any(|a| a.name == "naked") {
                                if let Some(&(eid, _, _)) = self.naked_fn_extern_ids.get(&mangled)
                                    && !self.program.naked_bodies.contains_key(&eid)
                                {
                                    self.lower_naked_fn_body(&mangled, method, Some((mid, sid)));
                                }
                                continue;
                            }
                            let is_hook = method.name == "on_enter" || method.name == "on_exit";
                            if let Some(sig) = self.fn_sigs.get(&mangled).cloned()
                                && lowered_fids.insert(sig.id)
                            {
                                let mut lowerer = FnLowerer::new(
                                    self,
                                    sig.id as usize,
                                    Some((mid, Some(sid), is_hook)),
                                );
                                lowerer.lower_fn(method);
                            }
                        }
                    }
                    // Lower wildcard `on _ { ... }` fallback bodies for leaf states whose slot was
                    // filled by the wildcard (#243).
                    let leaf_states: Vec<(u8, String)> = self.program.machines[mid as usize]
                        .states
                        .iter()
                        .filter(|s| s.is_leaf)
                        .map(|s| (s.id, s.name.clone()))
                        .collect();
                    for ob in &all_on_blocks {
                        if ob.state_name != "_" {
                            continue;
                        }
                        for (sid, sname) in &leaf_states {
                            let sid = *sid;
                            for method in &ob.methods {
                                let mangled = format!("{}::{}::{}", m.name, sname, method.name);
                                if method.attrs.iter().any(|a| a.name == "naked") {
                                    if let Some(&(eid, _, _)) =
                                        self.naked_fn_extern_ids.get(&mangled)
                                        && !self.program.naked_bodies.contains_key(&eid)
                                    {
                                        self.lower_naked_fn_body(
                                            &mangled,
                                            method,
                                            Some((mid, sid)),
                                        );
                                    }
                                    continue;
                                }
                                let is_hook = method.name == "on_enter" || method.name == "on_exit";
                                if let Some(sig) = self.fn_sigs.get(&mangled).cloned()
                                    && lowered_fids.insert(sig.id)
                                {
                                    let mut lowerer = FnLowerer::new(
                                        self,
                                        sig.id as usize,
                                        Some((mid, Some(sid), is_hook)),
                                    );
                                    lowerer.lower_fn(method);
                                }
                            }
                        }
                    }
                    if let Some(st_fns) = self.pending_state_fns.remove(&mid) {
                        for (sid, f) in st_fns {
                            if let Some(mangled) =
                                self.state_fns.get(&(mid, sid, f.name.clone())).cloned()
                            {
                                if f.attrs.iter().any(|a| a.name == "naked") {
                                    self.lower_naked_fn_body(&mangled, &f, Some((mid, sid)));
                                } else if let Some(sig) = self.fn_sigs.get(&mangled).cloned()
                                    && lowered_fids.insert(sig.id)
                                {
                                    let mut lowerer = FnLowerer::new(self, sig.id as usize, None);
                                    lowerer.lower_fn(&f);
                                }
                            }
                        }
                    }
                    self.current_self_machine = None;
                }
                Item::Impl(imp) => {
                    if self.machine_ids.contains_key(&imp.target) {
                        continue;
                    }
                    if let Some((mid, sid)) = self.resolve_impl_state_target(&imp.target) {
                        for method in &imp.methods {
                            if let Some(mangled) = self
                                .state_fns
                                .get(&(mid, sid, method.name.clone()))
                                .cloned()
                            {
                                if method.attrs.iter().any(|a| a.name == "naked") {
                                    self.lower_naked_fn_body(&mangled, method, Some((mid, sid)));
                                } else if let Some(sig) = self.fn_sigs.get(&mangled).cloned() {
                                    let mut lowerer = FnLowerer::new(self, sig.id as usize, None);
                                    lowerer.lower_fn(method);
                                }
                            }
                        }
                        continue;
                    }
                    let target_opt = if let Some(&sid) = self.struct_ids.get(&imp.target) {
                        Some((imp.target.clone(), IrType::Struct(sid)))
                    } else if let Some(&(repr, _)) = self.enums.get(&imp.target) {
                        Some((
                            imp.target.clone(),
                            IrType::Enum {
                                name: imp.target.clone(),
                                repr,
                            },
                        ))
                    } else {
                        None
                    };
                    if let Some((tname, tty)) = target_opt {
                        self.current_self_type = Some((tname.clone(), tty));
                        for method in &imp.methods {
                            let mangled = format!("{tname}::{}", method.name);
                            if let Some(sig) = self.fn_sigs.get(&mangled).cloned() {
                                let mut lowerer = FnLowerer::new(self, sig.id as usize, None);
                                lowerer.lower_fn(method);
                            }
                        }
                        self.current_self_type = None;
                    }
                }
                _ => {}
            }
        }
    }

    pub(in crate::check) fn intern_rom_bytes(&mut self, bytes: &[u8]) -> u32 {
        if let Some(&id) = self.str_globals.get(bytes) {
            return id;
        }
        let id = self.program.globals.len() as u32;
        let len = bytes.len() as u32;
        self.str_globals.insert(bytes.to_vec(), id);
        self.program.globals.push(IrGlobal {
            name: format!("__aun_str_{id}"),
            ty: IrType::Array {
                elem: Box::new(IrType::Int(IntType::U8)),
                len,
            },
            is_pub: false,
            mutable: false,
            in_rom: true,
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
            init: bytes.to_vec(),
        });
        id
    }

    pub(in crate::check) fn intern_bcd_rom_bytes(&mut self, bytes: &[u8], digits: u8) -> u32 {
        let key = (digits, bytes.to_vec());
        if let Some(&id) = self.bcd_lit_globals.get(&key) {
            return id;
        }
        let id = self.program.globals.len() as u32;
        self.bcd_lit_globals.insert(key, id);
        self.program.globals.push(IrGlobal {
            name: format!("__aun_bcd_lit_{id}"),
            ty: IrType::Bcd { digits },
            is_pub: false,
            mutable: false,
            in_rom: true,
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
            init: bytes.to_vec(),
        });
        id
    }

    pub(super) fn parse_export_attr(
        &mut self,
        attrs: &[Attr],
        default_name: &str,
        item_kind: &str,
    ) -> Option<String> {
        for attr in attrs {
            if attr.name == "export_name" {
                self.error(
                    "use `#[export(\"...\")]` instead of `#[export_name = \"...\"]`",
                    attr.span,
                );
            }
        }
        let export_attrs: Vec<&Attr> = attrs.iter().filter(|a| a.name == "export").collect();
        let attr = *export_attrs.first()?;
        if export_attrs.len() > 1 {
            self.error(
                format!("duplicate `#[export]` attribute on {item_kind}"),
                export_attrs[1].span,
            );
        }
        let sym = if attr.args.is_empty() {
            default_name.replace("::", "__")
        } else if attr.args.len() == 1 && !attr.args[0].is_empty() {
            attr.args[0].clone()
        } else {
            self.error(
                format!(
                    "`#[export]` on {item_kind} takes either no arguments or a single non-empty symbol name string: `#[export(\"name\")]`"
                ),
                attr.span,
            );
            return None;
        };
        if sym.contains(char::is_whitespace) || sym.starts_with(|c: char| c.is_ascii_digit()) {
            self.error(
                format!("invalid `#[export(\"{sym}\")]` symbol identifier"),
                attr.span,
            );
            return None;
        }
        if self
            .exported_symbols
            .insert(sym.clone(), attr.span)
            .is_some()
        {
            self.error(format!("duplicate exported symbol `{sym}`"), attr.span);
        }
        Some(sym)
    }

    pub(super) fn parse_export_asm_layout(&mut self, attrs: &[Attr]) -> Option<String> {
        let attr = attrs.iter().find(|a| a.name == "export_asm_layout")?;
        if attr.args.is_empty() {
            return Some(String::new());
        }
        if attr.args.len() > 1 {
            self.error(
                "`#[export_asm_layout]` accepts at most one prefix argument",
                attr.span,
            );
            return None;
        }
        let raw = attr.args[0].trim();
        let prefix = raw
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(raw)
            .to_string();
        if prefix.is_empty()
            || prefix.starts_with(|c: char| c.is_ascii_digit())
            || !prefix
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            self.error(
                format!("invalid `#[export_asm_layout(\"{prefix}\")]` identifier prefix"),
                attr.span,
            );
            return None;
        }
        Some(prefix)
    }

    /// Returns `(soa, None)` requested by `#[layout(soa)]`, rejecting any unknown argument
    /// (use `#[align(N)]` for alignment).
    pub(super) fn parse_layout_attr(&mut self, attr: &Attr) -> (bool, Option<u16>) {
        let mut soa = false;
        for arg in &attr.args {
            if arg == "soa" {
                soa = true;
            } else {
                self.error(format!("unknown `#[layout]` argument `{arg}`"), attr.span);
            }
        }
        (soa, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn register_soa_pool_fields(
        &mut self,
        pool_gid: u32,
        pool_name: &str,
        ty: &IrType,
        is_mut: bool,
        align: u16,
        space: Option<String>,
        owner_state: Option<(u32, u8)>,
        owned_by_irq: Option<String>,
        zero_on_enter: bool,
        span: Span,
    ) -> Option<(IrType, Vec<u8>)> {
        let (elem, capacity, is_pool) = match ty {
            IrType::Pool { elem, capacity } => (elem.as_ref(), *capacity, true),
            IrType::Array { elem, len } if *len > 0 && *len <= u32::from(u16::MAX) => {
                (elem.as_ref(), *len as u16, false)
            }
            _ => {
                self.error(
                    "`#[layout(soa)]` requires a `Pool<Struct, N>` or `[Struct; N]` with a struct element type",
                    span,
                );
                return None;
            }
        };
        let IrType::Struct(sid) = elem else {
            self.error(
                "`#[layout(soa)]` requires a `Pool<Struct, N>` or `[Struct; N]` with a struct element type",
                span,
            );
            return None;
        };
        if self.bit_structs.contains_key(sid) {
            self.error(
                "`#[layout(soa)]` is not supported on `#[bits]` packed structs",
                span,
            );
            return None;
        }
        let sdef = self.program.structs[*sid as usize].clone();
        if sdef.fields.is_empty() {
            self.error(
                "`#[layout(soa)]` requires a struct with at least one field",
                span,
            );
            return None;
        }
        let mut fields = Vec::with_capacity(sdef.fields.len());
        let mut next_gid = pool_gid + 1;
        for (fname, fty, foff) in &sdef.fields {
            fields.push((fname.clone(), next_gid, fty.clone(), *foff));
            next_gid += 1;
        }
        let info = SoaPoolInfo {
            struct_id: *sid,
            capacity,
            fields,
        };
        let _ = (
            pool_name,
            is_mut,
            align,
            space,
            owner_state,
            owned_by_irq,
            zero_on_enter,
        );
        if is_pool {
            self.soa_pools.insert(pool_gid, info);
            let bm_bytes = usize::from(capacity.div_ceil(8));
            Some((
                IrType::Pool {
                    elem: Box::new(IrType::Unit),
                    capacity,
                },
                vec![0u8; bm_bytes],
            ))
        } else {
            self.soa_arrays.insert(pool_gid, info);
            Some((IrType::Unit, Vec::new()))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_soa_pool_field_globals(
        &mut self,
        pool_gid: u32,
        pool_name: &str,
        is_mut: bool,
        align: u16,
        space: Option<String>,
        owner_state: Option<(u32, u8)>,
        owned_by_irq: Option<String>,
        zero_on_enter: bool,
    ) {
        let Some(info) = self
            .soa_pools
            .get(&pool_gid)
            .or_else(|| self.soa_arrays.get(&pool_gid))
            .cloned()
        else {
            return;
        };
        for (fname, expected_gid, fty, _) in &info.fields {
            debug_assert_eq!(self.program.globals.len() as u32, *expected_gid);
            let arr_ty = IrType::Array {
                elem: Box::new(fty.clone()),
                len: u32::from(info.capacity),
            };
            let arr_sz = self.program.type_size(&arr_ty) as usize;
            self.program.globals.push(IrGlobal {
                name: format!("__soa_{pool_name}_{fname}"),
                ty: arr_ty,
                is_pub: false,
                mutable: is_mut,
                in_rom: false,
                volatile: false,
                fixed_addr: None,
                is_extern: false,
                align,
                soa: false,
                space: space.clone(),
                owner_state,
                owned_by_irq: owned_by_irq.clone(),
                export_name: None,
                zero_on_enter,
                export_asm_layout: None,
                init: vec![0u8; arr_sz],
            });
        }
    }

    pub(super) fn parse_zero_on_enter(
        &mut self,
        attrs: &[Attr],
        is_mut: bool,
        in_state: bool,
    ) -> bool {
        let Some(attr) = attrs.iter().find(|a| a.name == "zero_on_enter") else {
            return false;
        };
        if !attr.args.is_empty() {
            self.error("`#[zero_on_enter]` takes no arguments", attr.span);
        }
        if !in_state {
            self.error(
                "`#[zero_on_enter]` is only valid on state-scoped `static mut` buffers inside a `machine` state",
                attr.span,
            );
            return false;
        }
        if !is_mut {
            self.error(
                "`#[zero_on_enter]` requires a mutable `static mut` state buffer",
                attr.span,
            );
            return false;
        }
        true
    }

    pub(super) fn parse_owned_by_irq(
        &mut self,
        attrs: &[Attr],
        is_mut: bool,
        span: Span,
    ) -> Option<String> {
        let attr = attrs.iter().find(|a| a.name == "owned_by")?;
        if attr.args.len() != 1 {
            self.error(
                "`#[owned_by(IrqName)]` expects 1 interrupt source argument",
                attr.span,
            );
            return None;
        }
        if !is_mut {
            self.error(
                "`#[owned_by(...)]` is only valid on `static mut` globals",
                span,
            );
        }
        let src_name = attr.args[0].clone();
        if let Some(target) = &self.program.target {
            let exists = target
                .interrupt_controllers
                .iter()
                .any(|ic| ic.sources.iter().any(|s| s.name == src_name));
            if !exists {
                self.error(
                    format!("unknown interrupt source `{src_name}` in `#[owned_by]`"),
                    attr.span,
                );
            }
        }
        Some(src_name)
    }

    pub(in crate::check) fn check_queue_spsc_safety(&mut self) {
        if self.queue_spsc_accesses.is_empty() {
            return;
        }
        let n = self.program.functions.len();
        let addr_taken = aun_ir::call_graph::AddrTakenTargets::collect(&self.program);
        let mut callees: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut has_non_isr_caller = vec![false; n];
        let mut has_isr_caller = vec![false; n];
        let mut is_machine_or_non_isr_addr_taken = vec![false; n];

        for m in &self.program.machines {
            for st in &m.states {
                if let Some(fid) = st.on_enter {
                    is_machine_or_non_isr_addr_taken[fid as usize] = true;
                }
                if let Some(fid) = st.on_exit {
                    is_machine_or_non_isr_addr_taken[fid as usize] = true;
                }
                for &fid in st.methods.values() {
                    is_machine_or_non_isr_addr_taken[fid as usize] = true;
                }
            }
        }
        for (i, f) in self.program.functions.iter().enumerate() {
            let caller_is_isr = self.program.is_isr_root(f);
            for bb in &f.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::Call { func: cid, .. } if (*cid as usize) < n => {
                            let c = *cid as usize;
                            callees[i].push(c);
                            if caller_is_isr {
                                has_isr_caller[c] = true;
                            } else {
                                has_non_isr_caller[c] = true;
                            }
                        }
                        IrInst::CallIndirect { sig, .. } => {
                            addr_taken.for_indirect_call(&self.program, *sig, |c| {
                                if c < n {
                                    callees[i].push(c);
                                    if caller_is_isr {
                                        has_isr_caller[c] = true;
                                    } else {
                                        has_non_isr_caller[c] = true;
                                    }
                                }
                            });
                        }
                        IrInst::AddrFn {
                            target: IrFnTarget::Fn(cid),
                            ..
                        } if (*cid as usize) < n => {
                            if !caller_is_isr {
                                is_machine_or_non_isr_addr_taken[*cid as usize] = true;
                            }
                        }
                        IrInst::StateTransition { machine_id, .. } => {
                            let m = &self.program.machines[*machine_id as usize];
                            for st in &m.states {
                                for fid in st.on_enter.into_iter().chain(st.on_exit) {
                                    callees[i].push(fid as usize);
                                    if caller_is_isr {
                                        has_isr_caller[fid as usize] = true;
                                    } else {
                                        has_non_isr_caller[fid as usize] = true;
                                    }
                                }
                            }
                        }
                        IrInst::StateDispatch {
                            machine_id, method, ..
                        } => {
                            let m = &self.program.machines[*machine_id as usize];
                            for st in &m.states {
                                if let Some(&fid) = st.methods.get(method) {
                                    callees[i].push(fid as usize);
                                    if caller_is_isr {
                                        has_isr_caller[fid as usize] = true;
                                    } else {
                                        has_non_isr_caller[fid as usize] = true;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut isr_reachers: Vec<std::collections::BTreeSet<String>> =
            vec![std::collections::BTreeSet::new(); n];
        let mut work = std::collections::VecDeque::new();
        for (i, f) in self.program.functions.iter().enumerate() {
            if let Some(ref src) = f.interrupt_source {
                isr_reachers[i].insert(src.clone());
                work.push_back(i);
            } else if f.isr_entry.is_some() {
                isr_reachers[i].insert(format!("isr_entry:{}", f.name));
                work.push_back(i);
            }
        }
        while let Some(u) = work.pop_front() {
            let srcs: Vec<String> = isr_reachers[u].iter().cloned().collect();
            for &v in &callees[u] {
                let mut added = false;
                for s in &srcs {
                    if isr_reachers[v].insert(s.clone()) {
                        added = true;
                    }
                }
                if added {
                    work.push_back(v);
                }
            }
        }

        let mut main_reachable = vec![false; n];
        let mut mwork = std::collections::VecDeque::new();
        for (i, f) in self.program.functions.iter().enumerate() {
            if self.program.is_isr_root(f) {
                continue;
            }
            if f.is_pub
                || f.is_test
                || f.name == "main"
                || is_machine_or_non_isr_addr_taken[i]
                || has_non_isr_caller[i]
                || !has_isr_caller[i]
            {
                main_reachable[i] = true;
                mwork.push_back(i);
            }
        }
        while let Some(u) = mwork.pop_front() {
            for &v in &callees[u] {
                if !self.program.is_isr_root(&self.program.functions[v]) && !main_reachable[v] {
                    main_reachable[v] = true;
                    mwork.push_back(v);
                }
            }
        }

        let mut seen: HashMap<(u32, bool), (std::collections::BTreeSet<String>, Span)> =
            HashMap::new();
        let accesses = std::mem::take(&mut self.queue_spsc_accesses);
        for (fn_idx, gid, is_push, span) in accesses {
            let mut ctxs = Vec::new();
            for s in &isr_reachers[fn_idx] {
                ctxs.push(format!("Irq({s})"));
            }
            if main_reachable[fn_idx] || isr_reachers[fn_idx].is_empty() {
                ctxs.push("Main".to_string());
            }
            let entry = seen
                .entry((gid, is_push))
                .or_insert_with(|| (std::collections::BTreeSet::new(), span));
            let prev_len = entry.0.len();
            for c in ctxs {
                entry.0.insert(c);
            }
            if prev_len <= 1 && entry.0.len() > 1 {
                let gname = self.program.globals[gid as usize].name.clone();
                let op = if is_push { "push" } else { "pop" };
                let ctx_list: Vec<String> = entry.0.iter().cloned().collect();
                self.error(
                    format!(
                        "SPSC safety violation: multiple contexts ({}) call `.{op}()` on `{gname}` without `critical`/`di`",
                        ctx_list.join(", ")
                    ),
                    span,
                );
            }
        }
    }
}
