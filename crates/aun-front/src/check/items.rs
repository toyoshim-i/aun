use super::*;
use std::collections::HashSet;

impl Checker {
    pub(super) fn resolve_addr_space(&self, name: &str) -> Option<IrAddrSpace> {
        self.program
            .target
            .as_ref()
            .and_then(|t| {
                t.spaces
                    .iter()
                    .find(|s| s.name == name)
                    .map(|s| s.kind)
                    .or_else(|| {
                        t.bank_groups
                            .iter()
                            .any(|bg| bg.banks.iter().any(|b| b.name == name))
                            .then_some(IrAddrSpace::Flat)
                    })
            })
            .or_else(|| IrAddrSpace::parse_name(name))
    }

    pub(super) fn intern_fn_ptr_sig(&mut self, sig: IrFnPtrSig) -> u32 {
        if let Some(pos) = self.program.fn_ptr_sigs.iter().position(|s| s == &sig) {
            return pos as u32;
        }
        let id = self.program.fn_ptr_sigs.len() as u32;
        self.program.fn_ptr_sigs.push(sig);
        id
    }

    pub(super) fn resolve_type(&mut self, ty: &TypeExpr, span: Span, allow_ref: bool) -> IrType {
        self.resolve_type_with_range(ty, span, allow_ref).0
    }

    pub(super) fn resolve_type_with_range(
        &mut self,
        ty: &TypeExpr,
        span: Span,
        allow_ref: bool,
    ) -> (IrType, Option<IntRange>) {
        match ty {
            TypeExpr::Infer => {
                self.error(
                    "`_` type inference is only valid in `as| _`, `as% _`, or `as! _` conversions",
                    span,
                );
                (IrType::Unit, None)
            }
            TypeExpr::Ranged { base, min, max } => {
                let (base_ty, base_range) = self.resolve_type_with_range(base, span, allow_ref);
                let IrType::Int(it) = base_ty else {
                    self.error(
                        "range annotation `in a..=b` is only valid on integer types",
                        span,
                    );
                    return (base_ty, None);
                };
                if *min > *max {
                    self.error(
                        format!("empty integer range `{min}..={max}` (lower bound exceeds upper bound)"),
                        span,
                    );
                    return (base_ty, None);
                }
                let full = IntRange::full(it);
                let req = IntRange::new(*min, *max);
                if !full.contains(req) {
                    self.error(
                        format!(
                            "range `{min}..={max}` does not fit in `{it}` ({}..={})",
                            full.min, full.max
                        ),
                        span,
                    );
                    return (base_ty, None);
                }
                let eff = match base_range {
                    Some(br) => match br.intersect(req) {
                        Some(inter) => inter,
                        None => {
                            self.error(
                                format!(
                                    "range `{min}..={max}` does not overlap base range `{}..={}`",
                                    br.min, br.max
                                ),
                                span,
                            );
                            req
                        }
                    },
                    None => req,
                };
                (base_ty, Some(eff))
            }
            TypeExpr::Named(name) => {
                if let Some((alias_ty, alias_range)) = self.type_aliases.get(name).cloned() {
                    if !allow_ref && matches!(alias_ty, IrType::Ref { .. }) {
                        self.error(
                            format!("reference type alias `{name}` is not allowed in this position"),
                            span,
                        );
                    }
                    return (alias_ty, alias_range);
                }
                (self.resolve_type_inner(ty, span, allow_ref), None)
            }
            _ => (self.resolve_type_inner(ty, span, allow_ref), None),
        }
    }

    fn resolve_type_inner(&mut self, ty: &TypeExpr, span: Span, allow_ref: bool) -> IrType {
        match ty {
            TypeExpr::Infer | TypeExpr::Ranged { .. } => {
                self.resolve_type_with_range(ty, span, allow_ref).0
            }
            TypeExpr::Bcd { digits } => IrType::Bcd { digits: *digits },
            TypeExpr::Unit => IrType::Unit,
            TypeExpr::Never => IrType::Never,
            TypeExpr::Named(name) => match name.as_str() {
                "bool" => IrType::Bool,
                "u8" => IrType::Int(IntType::U8),
                "i8" => IrType::Int(IntType::I8),
                "u16" => IrType::Int(IntType::U16),
                "i16" => IrType::Int(IntType::I16),
                "u32" => IrType::Int(IntType::U32),
                "i32" => IrType::Int(IntType::I32),
                "q8_8" => IrType::Fixed {
                    base: IntType::I16,
                    frac_bits: 8,
                },
                "q10_6" => IrType::Fixed {
                    base: IntType::I16,
                    frac_bits: 6,
                },
                "Self" => {
                    if let Some((_, ref ty)) = self.current_self_type {
                        ty.clone()
                    } else if let Some(mid) = self.current_self_machine {
                        IrType::Machine(mid)
                    } else {
                        self.error(
                            "`Self` is only valid inside a `machine` or `impl` block",
                            span,
                        );
                        IrType::Unit
                    }
                }
                other => {
                    if let Some(&id) = self.struct_ids.get(other) {
                        IrType::Struct(id)
                    } else if let Some(&id) = self.machine_ids.get(other) {
                        IrType::Machine(id)
                    } else if let Some(&(repr, _)) = self.enums.get(other) {
                        IrType::Enum { name: other.to_string(), repr }
                    } else {
                        self.error(format!("unknown type `{other}`"), span);
                        IrType::Unit
                    }
                }
            },
            TypeExpr::Fixed { base, frac_bits } => {
                let base_ty = self.resolve_type(base, span, false);
                match base_ty {
                    IrType::Int(it) => {
                        if *frac_bits == 0 || *frac_bits >= it.bit_width() {
                            self.error(
                                format!(
                                    "invalid fractional bits `{frac_bits}` for `{it}` (must be 1..{})",
                                    it.bit_width()
                                ),
                                span,
                            );
                        }
                        IrType::Fixed {
                            base: it,
                            frac_bits: *frac_bits,
                        }
                    }
                    _ => {
                        self.error("`fixed<Base, Frac>` requires an integer Base type", span);
                        IrType::Unit
                    }
                }
            }
            TypeExpr::Ref { mutable, inner } => {
                if !allow_ref {
                    self.error(
                        "second-class references (`&T` / `&mut T`) cannot be stored in structs, statics, or returned from functions (AD-3)",
                        span,
                    );
                }
                let inner_ty = self.resolve_type(inner, span, false);
                IrType::Ref {
                    mutable: *mutable,
                    inner: Box::new(inner_ty),
                }
            }
            TypeExpr::VolatileRef { mutable, inner } => {
                let inner_ty = self.resolve_type(inner, span, false);
                if !matches!(
                    inner_ty,
                    IrType::Bool
                        | IrType::Int(_)
                        | IrType::Enum { .. }
                        | IrType::Fixed { .. }
                        | IrType::Handle(_)
                ) {
                    self.error(
                        format!(
                            "`&volatile` target must be a scalar type (bool, int, enum, fixed, or Handle), found `{inner_ty:?}`"
                        ),
                        span,
                    );
                }
                IrType::VolatileRef {
                    mutable: *mutable,
                    inner: Box::new(inner_ty),
                }
            }
            TypeExpr::FnPtr {
                params,
                ret,
                requires_di,
                requires_banks,
                clobbers,
            } => {
                let resolved_params: Vec<(IrType, String)> = params
                    .iter()
                    .map(|(pty, reg)| (self.resolve_type(pty, span, true), reg.clone()))
                    .collect();
                let resolved_ret = ret
                    .as_ref()
                    .map(|(rty, reg)| (self.resolve_type(rty, span, false), reg.clone()));
                let sig = IrFnPtrSig {
                    params: resolved_params,
                    ret: resolved_ret,
                    clobbers: clobbers.clone(),
                    requires_di: *requires_di,
                    requires_banks: requires_banks.clone(),
                    wcet_tstates: None,
                    stack_bytes: None,
                };
                IrType::FnPtr(self.intern_fn_ptr_sig(sig))
            }
            TypeExpr::ConstSlice(inner) => {
                let inner_ty = self.resolve_type(inner, span, false);
                IrType::ConstSlice(Box::new(inner_ty))
            }
            TypeExpr::Slice { mutable, inner } => {
                if !allow_ref {
                    self.error(
                        "second-class slices (`&[T]` / `&mut [T]`) cannot be stored in structs, statics, or returned (AD-3)",
                        span,
                    );
                }
                let inner_ty = self.resolve_type(inner, span, false);
                IrType::Slice {
                    mutable: *mutable,
                    elem: Box::new(inner_ty),
                }
            }
            TypeExpr::Array { elem, len } => {
                let elem_ty = self.resolve_type(elem, span, false);
                IrType::Array {
                    elem: Box::new(elem_ty),
                    len: *len,
                }
            }
            TypeExpr::Pool { elem, capacity } => {
                // 2-byte handles for `N >= 256` are not implemented (see the language reference).
                if *capacity == 0 || *capacity > 255 {
                    self.error(
                        format!("`Pool<T, {capacity}>` capacity must be in 1..=255 for 1-byte Handle<T>"),
                        span,
                    );
                }
                let elem_ty = self.resolve_type(elem, span, false);
                if let IrType::Machine(mid) = elem_ty
                    && self.program.machines[mid as usize].smc
                {
                    self.error(
                        format!(
                            "`#[smc]` machine `{}` cannot be stored in `Pool` (SMC requires a singleton instance)",
                            self.program.machines[mid as usize].name
                        ),
                        span,
                    );
                }
                IrType::Pool {
                    elem: Box::new(elem_ty),
                    capacity: *capacity,
                }
            }
            TypeExpr::Queue { elem, capacity } => {
                if !capacity.is_power_of_two() || !(2..=128).contains(capacity) {
                    self.error(
                        format!("`Queue<T, {capacity}>` capacity must be a power of two in 2..=128"),
                        span,
                    );
                }
                let elem_ty = self.resolve_type(elem, span, false);
                if let IrType::Machine(mid) = elem_ty
                    && self.program.machines[mid as usize].smc
                {
                    self.error(
                        format!(
                            "`#[smc]` machine `{}` cannot be stored in `Queue` (SMC requires a singleton instance)",
                            self.program.machines[mid as usize].name
                        ),
                        span,
                    );
                }
                IrType::Queue {
                    elem: Box::new(elem_ty),
                    capacity: *capacity,
                }
            }
            TypeExpr::Handle(elem) => {
                let elem_ty = self.resolve_type(elem, span, false);
                IrType::Handle(Box::new(elem_ty))
            }
        }
    }

    pub(super) fn collect_items(&mut self, file: &File) {
        // Pass 0: collect target hardware definition if present
        for item in &file.items {
            if let Item::Include { span, .. } = item {
                self.error("`include!` requires compiling from a file path", *span);
            }
            if let Item::Target(t) = item {
                let mut spaces = Vec::with_capacity(t.spaces.len());
                for (n, explicit_kind, s, e, sp) in &t.spaces {
                    let kind = match explicit_kind {
                        Some(k) => match IrAddrSpace::parse_name(k) {
                            Some(parsed) => parsed,
                            None => {
                                self.error(format!("unknown target space kind `{k}`"), *sp);
                                IrAddrSpace::Flat
                            }
                        },
                        None => IrAddrSpace::parse_name(n).unwrap_or(IrAddrSpace::Flat),
                    };
                    spaces.push(SpaceDef {
                        name: n.clone(),
                        kind,
                        start: *s,
                        end: *e,
                    });
                }
                let resolved_arch = match TargetArch::parse(&t.arch) {
                    Some(arch) => arch,
                    None => {
                        self.error(
                            format!(
                                "unknown target architecture `{}` (supported: z80, mcs51, ch559, 8051)",
                                t.arch
                            ),
                            t.span,
                        );
                        TargetArch::Z80
                    }
                };
                let (default_disable, default_enable) = resolved_arch.default_interrupt_asm();
                self.program.target = Some(TargetDef {
                    name: t.name.clone(),
                    arch: t.arch.clone(),
                    spaces,
                    stacks: t
                        .stacks
                        .iter()
                        .map(|(n, s, e, _)| SpaceDef {
                            name: n.clone(),
                            kind: IrAddrSpace::Flat,
                            start: *s,
                            end: *e,
                        })
                        .collect(),
                    bank_groups: t
                        .bank_groups
                        .iter()
                        .map(|bg| BankGroupDef {
                            name: bg.name.clone(),
                            start: bg.start,
                            end: bg.end,
                            banks: bg
                                .banks
                                .iter()
                                .map(|(n, s, e, di, _)| BankDef {
                                    name: n.clone(),
                                    start: *s,
                                    end: *e,
                                    requires_di: *di,
                                })
                                .collect(),
                            default_banks: bg.default_banks.clone(),
                            switches: bg
                                .switches
                                .iter()
                                .map(|(combo, ops)| {
                                    (
                                        combo.clone(),
                                        ops.iter()
                                            .map(|(p, v)| PortWriteOp {
                                                port: *p,
                                                val_expr: v.clone(),
                                            })
                                            .collect(),
                                    )
                                })
                                .collect(),
                        })
                        .collect(),
                    interrupt_controllers: t
                        .interrupt_controllers
                        .iter()
                        .map(|ic| IntCtrlDef {
                            name: ic.name.clone(),
                            disable_asm: ic
                                .disable_asm
                                .clone()
                                .unwrap_or_else(|| default_disable.to_string()),
                            enable_asm: ic
                                .enable_asm
                                .clone()
                                .unwrap_or_else(|| default_enable.to_string()),
                            sources: ic
                                .sources
                                .iter()
                                .map(|(n, mode, v, r, _)| IntSourceDef {
                                    name: n.clone(),
                                    mode: mode.clone(),
                                    vector_addr: *v,
                                    rearm: r
                                        .iter()
                                        .map(|(p, e)| PortWriteOp {
                                            port: *p,
                                            val_expr: e.clone(),
                                        })
                                        .collect(),
                                })
                                .collect(),
                        })
                        .collect(),
                    overlay_slots: t
                        .overlay_slots
                        .iter()
                        .map(|os| OverlaySlotDef {
                            name: os.name.clone(),
                            start: os.start,
                            end: os.end,
                            space: os.space.clone(),
                            load_fn: os.load_fn.clone(),
                        })
                        .collect(),
                    on_swap_fn: t.on_swap_fn.clone(),
                    reserved_regs: t.reserved_regs.clone(),
                    allow_regs: t.allow_regs.clone(),
                });
                for reg in &t.allow_regs {
                    if t.reserved_regs.iter().any(|r| r.eq_ignore_ascii_case(reg)) {
                        self.error(
                            format!("register `{reg}` cannot appear in both `reserved_regs` and `allow_regs`"),
                            t.span,
                        );
                    }
                }
                if let Some(ref td) = self.program.target {
                    let u8t = IrType::Int(IntType::U8);
                    for (idx, (sp_name, _, _, _)) in td.all_space_names().into_iter().enumerate() {
                        self.consts.insert(format!("SPACE_{sp_name}"), (u8t.clone(), idx as i64));
                    }
                }
            }
        }

        // Pre-register built-in `struct LoadOp { blob_id: u8, space: u8, dst: u16, size: u16 }`
        // unless user code explicitly defines `struct LoadOp`.
        if !file
            .items
            .iter()
            .any(|it| matches!(it, Item::Struct(s) if s.name == "LoadOp"))
        {
            let u8t = IrType::Int(IntType::U8);
            let u16t = IrType::Int(IntType::U16);
            let id = self.program.structs.len() as u32;
            self.struct_ids.insert("LoadOp".into(), id);
            self.program.structs.push(StructDef {
                name: "LoadOp".into(),
                fields: vec![
                    ("blob_id".into(), u8t.clone(), 0),
                    ("space".into(), u8t, 1),
                    ("dst".into(), u16t.clone(), 2),
                    ("size".into(), u16t, 4),
                ],
                size: 6,
                export_asm_layout: None,
            });
        }

        // Pass 1: register struct names and enums
        for item in &file.items {
            match item {
                Item::Struct(s) => {
                    let id = self.program.structs.len() as u32;
                    let export_asm_layout = self.parse_export_asm_layout(&s.attrs);
                    self.struct_ids.insert(s.name.clone(), id);
                    self.program.structs.push(StructDef {
                        name: s.name.clone(),
                        fields: Vec::new(),
                        size: 0,
                        export_asm_layout,
                    });
                }
                Item::Machine(m) => {
                    let id = self.program.machines.len() as u32;
                    self.machine_ids.insert(m.name.clone(), id);
                    let is_smc = m.attrs.iter().any(|a| a.name == "smc");
                    if is_smc
                        && self
                            .program
                            .target
                            .as_ref()
                            .is_some_and(|t| t.resolved_arch() != Ok(TargetArch::Z80))
                    {
                        self.error(
                            "`#[smc]` self-modifying dispatch is only supported on `z80` targets",
                            m.span,
                        );
                    }
                    self.program.machines.push(MachineDef {
                        id,
                        name: m.name.clone(),
                        strict_transitions: m.attrs.iter().any(|a| a.name == "strict_transitions"),
                        smc: is_smc,
                        shared_fields: Vec::new(),
                        states: Vec::new(),
                        initial_state: 0,
                        transitions: Vec::new(),
                        tag_offset: 0,
                        payload_offset: 2,
                        total_size: 2,
                    });
                }
                Item::Enum(e) => {
                    let export_asm_layout = self.parse_export_asm_layout(&e.attrs);
                    let repr = match &e.repr {
                        Some(t) => match self.resolve_type(t, e.span, false) {
                            IrType::Int(it) => it,
                            _ => {
                                self.error("enum repr must be an integer type", e.span);
                                IntType::U8
                            }
                        },
                        None => IntType::U8,
                    };
                    let mut map = HashMap::new();
                    let mut ordered = Vec::with_capacity(e.variants.len());
                    let mut next_val = 0i64;
                    for (vname, explicit, vspan) in &e.variants {
                        let v = explicit.map(|x| x as i64).unwrap_or(next_val);
                        if v < repr.min_i64() || v > repr.max_i64() {
                            self.error(format!("enum variant `{vname}` is out of range for `{repr}`"), *vspan);
                        }
                        if export_asm_layout.is_some()
                            && (v < i64::from(i16::MIN) || v > i64::from(u16::MAX))
                        {
                            self.error(
                                format!(
                                    "enum variant `{vname}` value {v} does not fit in a 16-bit `#[export_asm_layout]` equate"
                                ),
                                *vspan,
                            );
                        }
                        if map.insert(vname.clone(), v).is_some() {
                            self.error(format!("duplicate enum variant `{vname}`"), *vspan);
                        } else {
                            ordered.push((vname.clone(), v));
                        }
                        next_val = v.saturating_add(1);
                    }
                    self.program.enums.push(aun_ir::EnumDef {
                        name: e.name.clone(),
                        repr,
                        variants: ordered,
                        export_asm_layout,
                    });
                    self.enums.insert(e.name.clone(), (repr, map));
                }
                _ => {}
            }
        }

        // Pass 1.5: resolve type aliases (`type Vol = u8 in 0..=15;`).
        for item in &file.items {
            if let Item::TypeAlias(ta) = item {
                let (mut ir_ty, range) = self.resolve_type_with_range(&ta.ty, ta.span, true);
                if let IrType::FnPtr(sig_id) = ir_ty {
                    let mut wcet = None;
                    let mut stack = None;
                    for attr in &ta.attrs {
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
                                    Ok(ts) => wcet = Some(ts),
                                    Err(_) => self.error(
                                        format!("invalid T-state bound `{raw}` in `#[wcet(...)]`"),
                                        attr.span,
                                    ),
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
                                    Ok(bytes) => stack = Some(bytes),
                                    Err(_) => self.error(
                                        format!("invalid stack byte bound `{raw}` in `#[stack(...)]`"),
                                        attr.span,
                                    ),
                                }
                            }
                            _ => {}
                        }
                    }
                    if wcet.is_some() || stack.is_some() {
                        let mut sig = self.program.fn_ptr_sigs[sig_id as usize].clone();
                        sig.wcet_tstates = wcet;
                        sig.stack_bytes = stack;
                        ir_ty = IrType::FnPtr(self.intern_fn_ptr_sig(sig));
                    }
                }
                if self.type_aliases.insert(ta.name.clone(), (ir_ty, range)).is_some() {
                    self.error(format!("duplicate type alias `{}`", ta.name), ta.span);
                }
            }
        }

        // Pass 2: resolve struct and machine field layouts (forbid references in fields!)
        for item in &file.items {
            match item {
                Item::Struct(s) => {
                    let id = self.struct_ids[&s.name];
                    let bits_attr = s.attrs.iter().find(|a| a.name == "bits");
                    if let Some(ba) = bits_attr {
                        if !ba.args.is_empty() {
                            self.error("`#[bits]` does not take arguments", ba.span);
                        }
                        let mut bit_fields = Vec::with_capacity(s.fields.len());
                        let mut cur_byte = 0u16;
                        let mut cur_bit = 0u8;
                        for (fname, fty, fdefault, fspan) in &s.fields {
                            let (ir_ty, frange) = self.resolve_type_with_range(fty, *fspan, false);
                            if let Some(dexpr) = fdefault {
                                self.struct_field_defaults.push((
                                    id,
                                    fname.clone(),
                                    ir_ty.clone(),
                                    frange,
                                    dexpr.clone(),
                                    *fspan,
                                ));
                            }
                            let (bit_width, value_range) = match &ir_ty {
                                IrType::Bool => (1u8, Some(IntRange::new(0, 1))),
                                IrType::Int(IntType::U8) => {
                                    if let Some(r) = frange {
                                        if r.min < 0 || r.max > 255 {
                                            self.error(
                                                format!(
                                                    "`#[bits]` field `{fname}` range must be within `0..=255`"
                                                ),
                                                *fspan,
                                            );
                                            (8u8, Some(IntRange::new(0, 255)))
                                        } else {
                                            let hi = r.max as u32;
                                            let bw = if hi == 0 {
                                                1
                                            } else {
                                                (32 - hi.leading_zeros()) as u8
                                            };
                                            (bw, Some(r))
                                        }
                                    } else {
                                        (8u8, Some(IntRange::new(0, 255)))
                                    }
                                }
                                IrType::Int(IntType::U16)
                                    if frange.is_some_and(|r| r.min >= 0 && r.max <= 255) =>
                                {
                                    let r = frange.unwrap();
                                    let hi = r.max as u32;
                                    let bw = if hi == 0 {
                                        1
                                    } else {
                                        (32 - hi.leading_zeros()) as u8
                                    };
                                    (bw, Some(r))
                                }
                                IrType::Enum { name, .. } => {
                                    if let Some((_, variants)) = self.enums.get(name) {
                                        let min_v = variants.values().copied().min().unwrap_or(0);
                                        let max_v = variants.values().copied().max().unwrap_or(0);
                                        if min_v < 0 || max_v > 255 {
                                            self.error(
                                                format!(
                                                    "`#[bits]` enum field `{fname}` variants must be in `0..=255`"
                                                ),
                                                *fspan,
                                            );
                                            (8u8, Some(IntRange::new(0, 255)))
                                        } else {
                                            let hi = max_v as u32;
                                            let bw = if hi == 0 {
                                                1
                                            } else {
                                                (32 - hi.leading_zeros()) as u8
                                            };
                                            (bw, Some(IntRange::new(min_v, max_v)))
                                        }
                                    } else {
                                        (8u8, None)
                                    }
                                }
                                _ => {
                                    self.error(
                                        format!(
                                            "unsupported field type for `{fname}` in `#[bits]` struct `{}`: expected `bool`, `u8` (optionally ranged), `u16 in 0..=255`, or `u8`-range `enum`",
                                            s.name
                                        ),
                                        *fspan,
                                    );
                                    (8u8, None)
                                }
                            };
                            if cur_bit + bit_width > 8 {
                                cur_byte += 1;
                                cur_bit = 0;
                            }
                            bit_fields.push(BitFieldInfo {
                                name: fname.clone(),
                                ty: ir_ty,
                                declared_range: frange,
                                value_range,
                                byte_offset: cur_byte,
                                bit_offset: cur_bit,
                                bit_width,
                            });
                            cur_bit += bit_width;
                            if cur_bit == 8 {
                                cur_byte += 1;
                                cur_bit = 0;
                            }
                        }
                        let num_bytes = if cur_bit > 0 {
                            cur_byte + 1
                        } else {
                            cur_byte.max(1)
                        };
                        let fields = (0..num_bytes)
                            .map(|b| (format!("__bits_{b}"), IrType::Int(IntType::U8), b))
                            .collect();
                        let def = &mut self.program.structs[id as usize];
                        def.fields = fields;
                        def.size = num_bytes;
                        self.bit_structs.insert(id, bit_fields);
                    } else {
                        let mut offset = 0u16;
                        let mut fields = Vec::new();
                        for (fname, fty, fdefault, fspan) in &s.fields {
                            let (ir_ty, frange) = self.resolve_type_with_range(fty, *fspan, false);
                            if let Some(dexpr) = fdefault {
                                self.struct_field_defaults.push((
                                    id,
                                    fname.clone(),
                                    ir_ty.clone(),
                                    frange,
                                    dexpr.clone(),
                                    *fspan,
                                ));
                            }
                            if let Some(r) = frange {
                                self.struct_field_ranges.insert((id, fname.clone()), r);
                            }
                            let fsize = self.program.type_size(&ir_ty);
                            fields.push((fname.clone(), ir_ty, offset));
                            offset += fsize;
                        }
                        let def = &mut self.program.structs[id as usize];
                        def.fields = fields;
                        def.size = offset;
                    }
                }
                Item::Machine(m) => {
                    let id = self.machine_ids[&m.name];
                    let mut offset = 0u16;
                    let mut shared_fields = Vec::new();
                    for (fname, fty, fspan) in &m.shared_fields {
                        let ir_ty = self.resolve_type(fty, *fspan, false);
                        let fsize = self.program.type_size(&ir_ty);
                        shared_fields.push((fname.clone(), ir_ty, offset));
                        offset += fsize;
                    }
                    let tag_offset = offset;
                    let payload_offset = tag_offset + 2; // 2-byte tag/dispatch pointer

                    let mut states: Vec<StateDef> = Vec::new();
                    let mut state_name_to_id: HashMap<String, u8> = HashMap::new();
                    let mut init_child_names: Vec<Option<String>> = Vec::new();
                    let mut pending_statics: Vec<(u8, StaticDecl)> = Vec::new();
                    let mut state_limit_reported = false;

                    #[allow(clippy::too_many_arguments)]
                    fn flatten_state(
                        checker: &mut Checker,
                        st: &StateDecl,
                        parent_id: Option<u8>,
                        prefix: &str,
                        base_off: u16,
                        anc_slot: Option<&str>,
                        states: &mut Vec<StateDef>,
                        state_name_to_id: &mut HashMap<String, u8>,
                        init_child_names: &mut Vec<Option<String>>,
                        pending_statics: &mut Vec<(u8, StaticDecl)>,
                        state_limit_reported: &mut bool,
                    ) -> u16 {
                        if states.len() >= 32 {
                            if !*state_limit_reported {
                                *state_limit_reported = true;
                                checker.error(
                                    "state machine exceeds 32-state limit for 32-bit transition bitmasks",
                                    st.span,
                                );
                            }
                            return 0;
                        }
                        let sid = states.len() as u8;
                        let qname = if prefix.is_empty() {
                            st.name.clone()
                        } else {
                            format!("{prefix}::{}", st.name)
                        };
                        state_name_to_id.insert(qname.clone(), sid);

                        let mut soff = base_off;
                        let mut sfields = Vec::new();
                        for (fname, fty, fspan) in &st.fields {
                            let ir_ty = checker.resolve_type(fty, *fspan, false);
                            let fsize = checker.program.type_size(&ir_ty);
                            sfields.push((fname.clone(), ir_ty, soff));
                            soff += fsize;
                        }
                        let own_size = soff - base_off;

                        let overlay_slot = st
                            .attrs
                            .iter()
                            .find(|a| a.name == "overlay")
                            .and_then(|a| a.args.first().cloned());
                        if let Some(ref slot_name) = overlay_slot {
                            if anc_slot == Some(slot_name.as_str()) {
                                checker.error(
                                    format!(
                                        "nested state `{qname}` cannot share overlay slot `{slot_name}` with an ancestor"
                                    ),
                                    st.span,
                                );
                            }
                            if let Some(target) = &checker.program.target
                                && !target.overlay_slots.iter().any(|s| &s.name == slot_name)
                            {
                                checker.error(
                                    format!(
                                        "unknown overlay slot `{slot_name}` in `#[overlay({slot_name})]`"
                                    ),
                                    st.span,
                                );
                            }
                        }

                        let swap_attr = st.attrs.iter().find(|a| a.name == "swap_boundary");
                        let swap_boundary = swap_attr.is_some();
                        let code_space = swap_attr.and_then(|a| a.args.first().cloned());
                        let extra_code_spaces: Vec<String> = swap_attr
                            .map(|a| a.args.iter().skip(1).cloned().collect())
                            .unwrap_or_default();
                        let mut seen_spaces: HashSet<&str> = HashSet::new();
                        for sp_name in code_space.iter().chain(extra_code_spaces.iter()) {
                            if !seen_spaces.insert(sp_name.as_str()) {
                                checker.error(
                                    format!(
                                        "duplicate target space/bank `{sp_name}` in `#[swap_boundary(...)]`"
                                    ),
                                    st.span,
                                );
                                continue;
                            }
                            if checker.program.target.is_some()
                                && checker.resolve_addr_space(sp_name).is_none()
                            {
                                checker.error(
                                    format!(
                                        "unknown target space/bank `{sp_name}` in `#[swap_boundary({sp_name})]`"
                                    ),
                                    st.span,
                                );
                            }
                        }

                        let is_leaf = st.children.is_empty();
                        states.push(StateDef {
                            id: sid,
                            name: qname.clone(),
                            parent: parent_id,
                            is_leaf,
                            initial_child: None,
                            leaf_range: (sid, sid),
                            fields: sfields,
                            size: own_size,
                            on_enter: None,
                            on_exit: None,
                            methods: HashMap::new(),
                            overlay_slot: overlay_slot.clone(),
                            swap_boundary,
                            code_space,
                            extra_code_spaces,
                        });
                        init_child_names.push(st.initial_child.clone());
                        for sd in &st.statics {
                            pending_statics.push((sid, sd.clone()));
                        }

                        let next_anc_slot = overlay_slot.as_deref().or(anc_slot);
                        let mut max_child_size = 0u16;
                        for child in &st.children {
                            let csz = flatten_state(
                                checker,
                                child,
                                Some(sid),
                                &qname,
                                soff,
                                next_anc_slot,
                                states,
                                state_name_to_id,
                                init_child_names,
                                pending_statics,
                                state_limit_reported,
                            );
                            max_child_size = max_child_size.max(csz);
                        }
                        let total_sub = own_size + max_child_size;
                        states[sid as usize].size = total_sub;
                        total_sub
                    }

                    let mut max_state_size = 0u16;
                    for st in &m.states {
                        let sub_sz = flatten_state(
                            self,
                            st,
                            None,
                            "",
                            0,
                            None,
                            &mut states,
                            &mut state_name_to_id,
                            &mut init_child_names,
                            &mut pending_statics,
                            &mut state_limit_reported,
                        );
                        max_state_size = max_state_size.max(sub_sz);
                    }

                    // Resolve `initial_child` for composite states (default to first direct child)
                    for sid in 0..states.len() {
                        if states[sid].is_leaf {
                            continue;
                        }
                        let parent_qname = states[sid].name.clone();
                        let resolved = if let Some(ref ic) = init_child_names[sid] {
                            let full = format!("{parent_qname}::{ic}");
                            if let Some(&cid) =
                                state_name_to_id.get(&full).or_else(|| state_name_to_id.get(ic))
                            {
                                Some(cid)
                            } else {
                                self.error(
                                    format!(
                                        "unknown `initial {ic}` inside state `{parent_qname}`"
                                    ),
                                    m.span,
                                );
                                None
                            }
                        } else {
                            states
                                .iter()
                                .find(|c| c.parent == Some(sid as u8))
                                .map(|c| c.id)
                        };
                        states[sid].initial_child = resolved;
                    }

                    // Compute descendant `leaf_range` for each state (contiguous in DFS pre-order)
                    let parents: Vec<Option<u8>> = states.iter().map(|s| s.parent).collect();
                    let is_leafs: Vec<bool> = states.iter().map(|s| s.is_leaf).collect();
                    let is_anc = |anc: u8, mut desc: u8| -> bool {
                        for _ in 0..=parents.len() {
                            if desc == anc {
                                return true;
                            }
                            match parents[desc as usize] {
                                Some(p) if p != desc => desc = p,
                                _ => return false,
                            }
                        }
                        false
                    };
                    for sid in 0..states.len() {
                        let mut lo = u8::MAX;
                        let mut hi = 0u8;
                        for cid in 0..states.len() {
                            if is_leafs[cid] && is_anc(sid as u8, cid as u8) {
                                lo = lo.min(cid as u8);
                                hi = hi.max(cid as u8);
                            }
                        }
                        if lo <= hi {
                            states[sid].leaf_range = (lo, hi);
                        }
                    }

                    let def_tmp = MachineDef {
                        id,
                        name: m.name.clone(),
                        strict_transitions: false,
                        smc: false,
                        shared_fields: Vec::new(),
                        states,
                        initial_state: 0,
                        transitions: Vec::new(),
                        tag_offset,
                        payload_offset,
                        total_size: 0,
                    };

                    let raw_initial = if let Some(init_name) = &m.initial_state {
                        if let Some(&sid) = state_name_to_id.get(init_name) {
                            sid
                        } else {
                            self.error(
                                format!("unknown initial state `{init_name}` in machine `{}`", m.name),
                                m.span,
                            );
                            0
                        }
                    } else {
                        0
                    };
                    let initial_state = def_tmp.resolve_to_leaf(raw_initial);

                    let mut transitions = vec![0u32; def_tmp.states.len()];
                    for (from, targets, tspan) in &m.transitions {
                        let Some(&fid) = state_name_to_id.get(from) else {
                            self.error(
                                format!("unknown source state `{from}` in `transitions`"),
                                *tspan,
                            );
                            continue;
                        };
                        let f_leaves: Vec<u8> = def_tmp
                            .states
                            .iter()
                            .filter(|s| s.is_leaf && def_tmp.is_ancestor(fid, s.id))
                            .map(|s| s.id)
                            .collect();
                        for to in targets {
                            if let Some(&tid) = state_name_to_id.get(to) {
                                let to_leaf = def_tmp.resolve_to_leaf(tid);
                                for fl in &f_leaves {
                                    transitions[*fl as usize] |= 1u32 << to_leaf;
                                }
                            } else {
                                self.error(
                                    format!("unknown target state `{to}` in `transitions`"),
                                    *tspan,
                                );
                            }
                        }
                    }

                    self.pending_state_statics.insert(id, pending_statics);

                    let def = &mut self.program.machines[id as usize];
                    def.shared_fields = shared_fields;
                    def.states = def_tmp.states;
                    def.initial_state = initial_state;
                    def.transitions = transitions;
                    def.tag_offset = tag_offset;
                    def.payload_offset = payload_offset;
                    def.total_size = payload_offset + max_state_size;
                }
                _ => {}
            }
        }

        // Pass 3a: resolve all const types once and evaluate scalar consts to a fixed point
        // so forward and cross-module scalar const references resolve before aggregate consts
        // and static initializers.
        let mut const_tys: std::collections::VecDeque<IrType> = std::collections::VecDeque::new();
        let mut pending_scalar_consts = Vec::new();
        for item in &file.items {
            if let Item::Const(c) = item {
                let ty = self.resolve_type(&c.ty, c.span, false);
                self.const_decl_types.insert(c.name.clone(), ty.clone());
                if !matches!(ty, IrType::Array { .. } | IrType::Struct(_) | IrType::Bcd { .. }) {
                    pending_scalar_consts.push((c, ty.clone()));
                } else {
                    self.aggregate_consts
                        .insert(c.name.clone(), (ty.clone(), c.value.clone()));
                }
                const_tys.push_back(ty);
            }
        }
        loop {
            let mut next_pending = Vec::new();
            let mut progressed = false;
            for (c, ty) in pending_scalar_consts {
                let diag_before = self.diagnostics.len();
                if let Some(v) = self.eval_const_expr(&c.value, &ty) {
                    self.consts.insert(c.name.clone(), (ty, v));
                    progressed = true;
                } else if self.diagnostics.len() == diag_before {
                    next_pending.push((c, ty));
                }
            }
            pending_scalar_consts = next_pending;
            if !progressed {
                break;
            }
        }
        for (c, _) in pending_scalar_consts {
            self.error("const initializer must be a compile-time constant", c.span);
        }

        // Pass 3a.5: evaluate declared struct field default initializers (`struct S { a: u8 = 1u8 }`)
        // to a fixed point so nested structs with defaults resolve in any declaration order.
        let mut pending_field_defaults = std::mem::take(&mut self.struct_field_defaults);
        loop {
            let mut next_pending = Vec::new();
            let mut progressed = false;
            for (sid, fname, fty, frange, dexpr, fspan) in pending_field_defaults {
                if let Some(bytes) = self.eval_const_bytes(&dexpr, &fty) {
                    if let Some(r) = frange
                        && let Some(iv) = self.eval_const_expr(&dexpr, &fty)
                        && (iv < r.min || iv > r.max)
                    {
                        self.error(
                            format!(
                                "default value {iv} for field `{fname}` is outside declared range `{}..={}`",
                                r.min, r.max
                            ),
                            dexpr.span,
                        );
                    }
                    self.struct_field_default_bytes.insert((sid, fname), bytes);
                    progressed = true;
                } else {
                    next_pending.push((sid, fname, fty, frange, dexpr, fspan));
                }
            }
            pending_field_defaults = next_pending;
            if !progressed {
                break;
            }
        }
        for (_, fname, _, _, dexpr, _) in pending_field_defaults {
            self.error(
                format!("default initializer for field `{fname}` must be a compile-time constant matching the field type"),
                dexpr.span,
            );
        }

        // Pass 3b: aggregate consts, statics, extern "asm", and function signatures
        for item in &file.items {
            match item {
                Item::Const(c) => {
                    let ty = const_tys.pop_front().unwrap();
                    if matches!(ty, IrType::Array { .. } | IrType::Struct(_) | IrType::Bcd { .. }) {
                        if let Some(init) = self.eval_const_bytes(&c.value, &ty) {
                            let export_name = self.parse_export_name(&c.attrs, "const");
                            let id = self.program.globals.len() as u32;
                            self.global_ids.insert(c.name.clone(), (id, ty.clone(), false));
                            self.program.globals.push(IrGlobal {
                                name: c.name.clone(),
                                ty,
                                is_pub: c.is_exported,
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
                    }
                }
                Item::Static(st) => {
                    let ty = self.resolve_type(&st.ty, st.span, false);
                    let size = self.program.type_size(&ty) as usize;
                    let mut init = vec![0u8; size];
                    if let Some(init_expr) = &st.init
                        && let Some(bytes) = self.eval_const_bytes(init_expr, &ty)
                    {
                        for (dst, src) in init.iter_mut().zip(bytes.iter()) {
                            *dst = *src;
                        }
                    }
                    let mut align = 1u16;
                    let mut soa = false;
                    let mut space_attr: Option<String> = None;
                    for attr in &st.attrs {
                        if attr.name == "layout" {
                            let (s, a) = self.parse_layout_attr(attr);
                            if s {
                                soa = true;
                            }
                            if let Some(n) = a {
                                align = n;
                            }
                        } else if attr.name == "align"
                            && let Some(n) = attr.args.first().and_then(|s| s.parse::<u16>().ok())
                        {
                            align = n;
                        } else if attr.name == "space"
                            && let Some(sp) = attr.args.first()
                        {
                            space_attr = Some(sp.clone());
                        }
                    }
                    let effective_space = st.space.clone().or(space_attr);
                    if let Some(ref sname) = effective_space
                        && self.program.target.is_some()
                        && self.resolve_addr_space(sname).is_none()
                    {
                        self.error(format!("unknown target address space `{sname}`"), st.span);
                    }
                    let in_rom = match effective_space
                        .as_deref()
                        .and_then(|s| self.resolve_addr_space(s))
                    {
                        Some(IrAddrSpace::Code) => true,
                        Some(
                            IrAddrSpace::Data
                            | IrAddrSpace::IData
                            | IrAddrSpace::XData
                            | IrAddrSpace::Sfr
                            | IrAddrSpace::Bit,
                        ) => false,
                        _ => !st.is_mut && st.fixed_addr.is_none(),
                    };
                    let is_banked_space = effective_space.as_deref().is_some_and(|sname| {
                        if let Some(ref td) = self.program.target {
                            !td.spaces.first().is_some_and(|s| s.name == sname)
                        } else {
                            true
                        }
                    });
                    if st.init.is_none()
                        && st.is_mut
                        && !in_rom
                        && !is_banked_space
                        && st.fixed_addr.is_none()
                        && let Some(bytes) = self.default_bytes_for_type(&ty, None)
                        && bytes.iter().any(|&b| b != 0)
                    {
                        for (dst, src) in init.iter_mut().zip(bytes.iter()) {
                            *dst = *src;
                        }
                    }
                    if st.is_mut && !in_rom && is_banked_space && init.iter().any(|&b| b != 0) {
                        let sname = effective_space.as_deref().unwrap_or("bank");
                        self.error(
                            format!(
                                "banked `static mut {}` in `{sname}` cannot have a non-zero initializer (use `= 0` or initialize at runtime)",
                                st.name
                            ),
                            st.span,
                        );
                    }
                    let fixed_addr = st
                        .fixed_addr
                        .as_ref()
                        .and_then(|e| self.eval_fixed_addr(e, "static"));
                    let owned_by_irq = self.parse_owned_by_irq(&st.attrs, st.is_mut, st.span);
                    let export_name = self.parse_export_name(&st.attrs, "static");
                    let _ = self.parse_zero_on_enter(&st.attrs, st.is_mut, false);
                    let export_asm_layout = self.parse_export_asm_layout(&st.attrs);
                    let id = self.program.globals.len() as u32;
                    self.global_ids
                        .insert(st.name.clone(), (id, ty.clone(), st.is_mut));
                    let mut storage_ty = ty.clone();
                    let mut storage_init = init;
                    if soa {
                        if let Some((bty, binit)) = self.register_soa_pool_fields(
                            id,
                            &st.name,
                            &ty,
                            st.is_mut,
                            align,
                            effective_space.clone(),
                            None,
                            owned_by_irq.clone(),
                            false,
                            st.span,
                        ) {
                            storage_ty = bty;
                            storage_init = binit;
                        }
                    }
                    self.program.globals.push(IrGlobal {
                        name: st.name.clone(),
                        ty: storage_ty,
                        is_pub: st.is_exported,
                        mutable: st.is_mut,
                        in_rom,
                        volatile: st.is_volatile,
                        fixed_addr,
                        is_extern: false,
                        align,
                        soa,
                        space: effective_space.clone(),
                        owner_state: None,
                        owned_by_irq: owned_by_irq.clone(),
                        export_name,
                        zero_on_enter: false,
                        export_asm_layout,
                        init: storage_init,
                    });
                    if soa {
                        self.push_soa_pool_field_globals(
                            id,
                            &st.name,
                            st.is_mut,
                            align,
                            effective_space,
                            None,
                            owned_by_irq,
                            false,
                        );
                    }
                }
                Item::Machine(m) => {
                    let mid = self.machine_ids[&m.name];
                    self.current_self_machine = Some(mid);
                    // Register state-scoped `static mut` buffers declared inside `state S { ... }`
                    if let Some(st_statics) = self.pending_state_statics.remove(&mid) {
                        for (sid, st) in st_statics {
                            let ty = self.resolve_type(&st.ty, st.span, false);
                            let size = self.program.type_size(&ty) as usize;
                            let mut init = vec![0u8; size];
                            if let Some(init_expr) = &st.init
                                && let Some(bytes) = self.eval_const_bytes(init_expr, &ty)
                            {
                                for (dst, src) in init.iter_mut().zip(bytes.iter()) {
                                    *dst = *src;
                                }
                            }
                            let mut align = 1u16;
                            let mut soa = false;
                            let mut space_attr: Option<String> = None;
                            for attr in &st.attrs {
                                if attr.name == "layout" {
                                    let (s, a) = self.parse_layout_attr(attr);
                                    if s {
                                        soa = true;
                                    }
                                    if let Some(n) = a {
                                        align = n;
                                    }
                                } else if attr.name == "align"
                                    && let Some(n) =
                                        attr.args.first().and_then(|s| s.parse::<u16>().ok())
                                {
                                    align = n;
                                } else if attr.name == "space"
                                    && let Some(sp) = attr.args.first()
                                {
                                    space_attr = Some(sp.clone());
                                }
                            }
                            let effective_space = st.space.clone().or(space_attr);
                            if let Some(ref sname) = effective_space
                                && self.program.target.is_some()
                                && self.resolve_addr_space(sname).is_none()
                            {
                                self.error(
                                    format!("unknown target address space `{sname}`"),
                                    st.span,
                                );
                            }
                            if st.is_mut && init.iter().any(|&b| b != 0) {
                                self.error(
                                    format!(
                                        "state-scoped `static mut {}` cannot have a non-zero initializer (state buffers share overlaid RAM; initialize on state entry)",
                                        st.name
                                    ),
                                    st.span,
                                );
                            }
                            let owned_by_irq =
                                self.parse_owned_by_irq(&st.attrs, st.is_mut, st.span);
                            let export_name = self.parse_export_name(&st.attrs, "static");
                            let zero_on_enter =
                                self.parse_zero_on_enter(&st.attrs, st.is_mut, true);
                            if st.init.is_none()
                                && zero_on_enter
                                && let Some(bytes) = self.default_bytes_for_type(&ty, None)
                                && bytes.iter().any(|&b| b != 0)
                            {
                                for (dst, src) in init.iter_mut().zip(bytes.iter()) {
                                    *dst = *src;
                                }
                            }
                            let export_asm_layout = self.parse_export_asm_layout(&st.attrs);
                            let gid = self.program.globals.len() as u32;
                            let mangled = format!(
                                "{}__{}__{}",
                                self.program.machines[mid as usize].name,
                                self.program.machines[mid as usize].states[sid as usize]
                                    .name
                                    .replace("::", "_"),
                                st.name
                            );
                            let fixed_addr = st
                                .fixed_addr
                                .as_ref()
                                .and_then(|e| self.eval_fixed_addr(e, "static"));
                            self.state_globals
                                .insert((mid, sid, st.name.clone()), (gid, ty.clone(), st.is_mut));
                            let mut storage_ty = ty.clone();
                            let mut storage_init = init;
                            if soa {
                                if let Some((bty, binit)) = self.register_soa_pool_fields(
                                    gid,
                                    &mangled,
                                    &ty,
                                    st.is_mut,
                                    align,
                                    effective_space.clone(),
                                    Some((mid, sid)),
                                    owned_by_irq.clone(),
                                    zero_on_enter,
                                    st.span,
                                ) {
                                    storage_ty = bty;
                                    storage_init = binit;
                                }
                            }
                            self.program.globals.push(IrGlobal {
                                name: mangled.clone(),
                                ty: storage_ty,
                                is_pub: st.is_exported,
                                mutable: st.is_mut,
                                in_rom: false,
                                volatile: st.is_volatile,
                                fixed_addr,
                                is_extern: false,
                                align,
                                soa,
                                space: effective_space.clone(),
                                owner_state: Some((mid, sid)),
                                owned_by_irq: owned_by_irq.clone(),
                                export_name,
                                zero_on_enter,
                                export_asm_layout,
                                init: storage_init,
                            });
                            if soa {
                                self.push_soa_pool_field_globals(
                                    gid,
                                    &mangled,
                                    st.is_mut,
                                    align,
                                    effective_space,
                                    Some((mid, sid)),
                                    owned_by_irq,
                                    zero_on_enter,
                                );
                            }
                        }
                    }
                    // Register shared methods
                    for method in &m.methods {
                        let mangled = format!("{}::{}", m.name, method.name);
                        self.register_fn_decl(&mangled, method);
                    }
                    // Register per-state `on <State>` methods
                    for ob in &m.on_blocks {
                        let state_id_opt = self.program.machines[mid as usize]
                            .states
                            .iter()
                            .find(|s| s.name == ob.state_name)
                            .map(|s| s.id);
                        let Some(sid) = state_id_opt else {
                            self.error(
                                format!("unknown state `{}` in `on` block of `{}`", ob.state_name, m.name),
                                ob.span,
                            );
                            continue;
                        };
                        for method in &ob.methods {
                            let mangled = format!("{}::{}::{}", m.name, ob.state_name, method.name);
                            if method.attrs.iter().any(|a| a.name == "naked") {
                                if !self.program.machines[mid as usize].smc {
                                    self.error(
                                        format!(
                                            "`#[naked]` state method `{}` on `{}` requires `#[smc]` on `machine {}`",
                                            method.name, m.name, m.name
                                        ),
                                        method.span,
                                    );
                                }
                                let eid = self.register_naked_fn_decl(&mangled, method, Some((mid, sid)));
                                self.program
                                    .naked_state_methods
                                    .entry((mid, method.name.clone()))
                                    .or_default()
                                    .insert(sid, eid);
                                continue;
                            }
                            let fid = self.register_fn_decl(&mangled, method);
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
                            let st = &mut self.program.machines[mid as usize].states[sid as usize];
                            if method.name == "on_enter" {
                                st.on_enter = Some(fid);
                            } else if method.name == "on_exit" {
                                st.on_exit = Some(fid);
                            } else {
                                st.methods.insert(method.name.clone(), fid);
                            }
                        }
                    }
                    // Inherit missing non-hook methods top-down from parent states into children
                    let num_states = self.program.machines[mid as usize].states.len();
                    for sid in 0..num_states {
                        if let Some(pid) = self.program.machines[mid as usize].states[sid].parent {
                            let p_methods =
                                self.program.machines[mid as usize].states[pid as usize]
                                    .methods
                                    .clone();
                            let c_methods =
                                &mut self.program.machines[mid as usize].states[sid].methods;
                            for (mname, fid) in p_methods {
                                c_methods.entry(mname).or_insert(fid);
                            }
                        }
                    }
                    // Inherit missing `#[naked]` state methods top-down and create synthetic dispatch externs (#177).
                    let naked_method_names: Vec<String> = self
                        .program
                        .naked_state_methods
                        .keys()
                        .filter(|(m_id, _)| *m_id == mid)
                        .map(|(_, mn)| mn.clone())
                        .collect();
                    for mname in naked_method_names {
                        for sid in 0..num_states {
                            if let Some(pid) =
                                self.program.machines[mid as usize].states[sid].parent
                                && let Some(&peid) = self
                                    .program
                                    .naked_state_methods
                                    .get(&(mid, mname.clone()))
                                    .and_then(|mp| mp.get(&pid))
                            {
                                self.program
                                    .naked_state_methods
                                    .entry((mid, mname.clone()))
                                    .or_default()
                                    .entry(sid as u8)
                                    .or_insert(peid);
                            }
                        }
                        let state_eids: Vec<u32> = self
                            .program
                            .naked_state_methods
                            .get(&(mid, mname.clone()))
                            .map(|mp| mp.values().copied().collect())
                            .unwrap_or_default();
                        if let Some(&first_eid) = state_eids.first() {
                            let base = self.program.externs[first_eid as usize].clone();
                            let mut merged_clobbers: Option<Vec<String>> = base.clobbers.clone();
                            let mut all_have_stack = base.stack_bytes.is_some();
                            let mut max_stack = base.stack_bytes.unwrap_or(0);
                            let mut all_have_wcet = base.wcet_tstates.is_some();
                            let mut max_wcet = base.wcet_tstates.unwrap_or(0);
                            let mut req_di = base.requires_di;
                            for &eid in &state_eids[1..] {
                                let ef = self.program.externs[eid as usize].clone();
                                if ef.params.len() != base.params.len()
                                    || ef
                                        .params
                                        .iter()
                                        .zip(base.params.iter())
                                        .any(|((_, t1, r1), (_, t2, r2))| {
                                            t1 != t2 || !r1.eq_ignore_ascii_case(r2)
                                        })
                                    || ef.ret != base.ret
                                {
                                    self.error(
                                        format!(
                                            "`#[naked]` state method `{mname}` on `{}` has mismatched register ABI across states",
                                            m.name
                                        ),
                                        m.span,
                                    );
                                }
                                req_di |= ef.requires_di;
                                match (&mut merged_clobbers, &ef.clobbers) {
                                    (Some(mc), Some(ec)) => {
                                        for c in ec {
                                            if !mc.iter().any(|x| x.eq_ignore_ascii_case(c)) {
                                                mc.push(c.clone());
                                            }
                                        }
                                    }
                                    _ => merged_clobbers = None,
                                }
                                if let Some(sb) = ef.stack_bytes {
                                    max_stack = max_stack.max(sb);
                                } else {
                                    all_have_stack = false;
                                }
                                if let Some(wt) = ef.wcet_tstates {
                                    max_wcet = max_wcet.max(wt);
                                } else {
                                    all_have_wcet = false;
                                }
                            }
                            let disp_eid = self.program.externs.len() as u32;
                            self.program.externs.push(IrExternFn {
                                name: format!("{}_disp_{mname}", m.name),
                                params: base.params,
                                ret: base.ret,
                                clobbers: merged_clobbers,
                                requires_di: req_di,
                                requires_banks: base.requires_banks,
                                fixed_addr: None,
                                no_callback: false,
                                owner_state: None,
                                wcet_tstates: all_have_wcet.then_some(max_wcet),
                                stack_bytes: all_have_stack.then_some(max_stack),
                                max_iters: None,
                                loop_bounds: HashMap::new(),
                            });
                            self.program
                                .naked_dispatch_externs
                                .insert((mid, mname), disp_eid);
                        }
                    }
                    self.current_self_machine = None;
                }
                Item::Impl(imp) => {
                    if let Some((tname, tty)) = self.resolve_impl_target(&imp.target, imp.span) {
                        self.current_self_type = Some((tname.clone(), tty));
                        for method in &imp.methods {
                            let mangled = format!("{tname}::{}", method.name);
                            if self.fn_sigs.contains_key(&mangled) {
                                self.error(
                                    format!(
                                        "duplicate method `{}` in `impl {tname}`",
                                        method.name
                                    ),
                                    method.span,
                                );
                                continue;
                            }
                            let fid = self.register_fn_decl(&mangled, method);
                            // `pub fn` inside `impl` controls module visibility, not C ABI root export.
                            self.program.functions[fid as usize].is_pub = false;
                        }
                        self.current_self_type = None;
                    }
                }
                Item::ExternAsm(block) => {
                    for es in &block.statics {
                        let ty = self.resolve_type(&es.ty, es.span, false);
                        let in_rom = es.in_rom
                            || es
                                .space
                                .as_deref()
                                .and_then(|s| self.resolve_addr_space(s))
                                == Some(IrAddrSpace::Code);
                        let id = self.program.globals.len() as u32;
                        self.global_ids
                            .insert(es.name.clone(), (id, ty.clone(), es.is_mut));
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
                            owner_state: None,
                            owned_by_irq: None,
                            export_name: None,
                            zero_on_enter: false,
                            export_asm_layout: None,
                            init: Vec::new(),
                        });
                    }
                    let block_no_cb = block.attrs.iter().any(|a| a.name == "no_callback");
                    let block_owner_state = block
                        .attrs
                        .iter()
                        .find(|a| a.name == "overlay")
                        .and_then(|a| a.args.first())
                        .and_then(|arg| self.resolve_overlay_owner_state(arg, block.span));
                    for ef in &block.fns {
                        let no_callback = block_no_cb
                            || ef.attrs.iter().any(|a| a.name == "no_callback");
                        let ef_owner_state = ef
                            .attrs
                            .iter()
                            .find(|a| a.name == "overlay")
                            .and_then(|a| a.args.first())
                            .and_then(|arg| self.resolve_overlay_owner_state(arg, ef.span))
                            .or(block_owner_state);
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
                                                    format!("duplicate `#[wcet(...)]` attribute on `{}`", ef.name),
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
                                                    format!("duplicate `#[stack(...)]` attribute on `{}`", ef.name),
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
                                        self.error(
                                            "`#[max_iters(...)]` expects `N` or `label = N`",
                                            attr.span,
                                        );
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
                                _ => {}
                            }
                        }
                        if ef.name.starts_with("__aun_bcd_") {self.error("extern name uses the reserved BCD helper prefix",ef.span);}
                        let mut params = Vec::new();
                        let mut sig_params = Vec::new();
                        for p in &ef.params {
                            let pty = self.resolve_type(&p.ty, p.span, true);
                            if matches!(pty, IrType::Bcd{..}) {self.error("extern asm BCD parameters require a reference",p.span);}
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
                        self.fn_sigs.insert(
                            ef.name.clone(),
                            FnSig {
                                id,
                                is_extern: true,
                                is_unsafe: false,
                                param_ranges: vec![None; sig_params.len()],
                                params: sig_params,
                                ret_ty,
                                ret_range: None,
                            },
                        );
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
                Item::Fn(f) => {
                    if f.attrs.iter().any(|a| a.name == "naked") {
                        self.register_naked_fn_decl(&f.name, f, None);
                    } else {
                        let id = self.register_fn_decl(&f.name, f);
                        self.top_fn_ids.push(id);
                    }
                }
                _ => {}
            }
        }
    }

    fn resolve_overlay_owner_state(&mut self, arg: &str, span: Span) -> Option<(u32, u8)> {
        if let Some((mname, sname)) = arg.split_once("::")
            && let Some(&mid) = self.machine_ids.get(mname)
        {
            if let Some(st) = self.program.machines[mid as usize]
                .states
                .iter()
                .find(|s| s.name == sname)
            {
                return Some((mid, st.id));
            }
            // Try nested `[mod::]Machine::State...` if module prefix is present
        }
        let segs: Vec<&str> = arg.split("::").collect();
        for split in (1..segs.len()).rev() {
            let m_cand = segs[..split].join("::");
            if let Some(&mid) = self.machine_ids.get(&m_cand) {
                let s_cand = segs[split..].join("::");
                if let Some(st) = self.program.machines[mid as usize]
                    .states
                    .iter()
                    .find(|s| s.name == s_cand)
                {
                    return Some((mid, st.id));
                }
            }
        }
        // Fallback: unambiguous single state name across machines
        let mut matches = Vec::new();
        for m in &self.program.machines {
            if let Some(st) = m.states.iter().find(|s| s.name == arg) {
                matches.push((m.id, st.id));
            }
        }
        if matches.len() == 1 {
            return Some(matches[0]);
        }
        self.error(format!("unknown state `{arg}` in `#[overlay({arg})]`"), span);
        None
    }

    pub(super) fn register_naked_fn_decl(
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
        let export_name = self.parse_export_name(&f.attrs, "function");
        let asm_sym = export_name.clone().unwrap_or_else(|| sig_name.to_string());
        let mut requires_di = false;
        let mut requires_banks = Vec::new();
        let mut wcet_tstates = None;
        let mut stack_bytes = None;
        let mut ef_owner_state = owner_state;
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
                        if let Ok(v) = arg.trim().parse::<u16>() {
                            stack_bytes = Some(v);
                        } else {
                            self.error(
                                format!("invalid `#[stack({arg})]` byte budget on `{sig_name}`"),
                                attr.span,
                            );
                        }
                    }
                }
                "overlay" => {
                    if let Some(arg) = attr.args.first() {
                        ef_owner_state = self.resolve_overlay_owner_state(arg.trim(), attr.span);
                    }
                }
                _ => {}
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
        self.naked_fn_extern_ids.insert(
            sig_name.to_string(),
            (id, f.is_exported, export_name),
        );
        id
    }

    pub(super) fn lower_naked_fn_body(
        &mut self,
        sig_name: &str,
        f: &FnDecl,
        state_ctx: Option<(u32, u8)>,
    ) {
        let Some(&(ext_id, is_exported, ref export_name)) =
            self.naked_fn_extern_ids.get(sig_name)
        else {
            return;
        };
        let export_name = export_name.clone();
        // Extract the single `asm!(...)` expression (optionally wrapped in `unsafe { ... }`).
        fn extract_single_asm<'a>(blk: &'a Block) -> Option<&'a Expr> {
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
        let resolved = self.resolve_asm_template_with_ctx(template, state_ctx, asm_expr.span);
        self.program.naked_bodies.insert(
            ext_id,
            NakedAsmBody {
                template: resolved,
                is_pub: is_exported,
                export_name,
            },
        );
    }

    pub(super) fn register_fn_decl(&mut self, sig_name: &str, f: &FnDecl) -> u32 {
        if f.params.iter().any(|p| p.reg.is_some())
            || f.ret_reg.is_some()
            || !f.clobbers.is_empty()
        {
            self.error(
                format!(
                    "register ABI (`in REG` / `clobbers(...)`) on `{sig_name}` requires `#[naked]`"
                ),
                f.span,
            );
        }
        if sig_name.starts_with("__aun_bcd_") && f.span.file_id != u16::MAX {self.error("function name uses the reserved BCD helper prefix",f.span);}

        let mut sig_params = Vec::new();
        let mut param_ranges = Vec::new();
        for p in &f.params {
            let (pty, prange) = self.resolve_type_with_range(&p.ty, p.span, true);
            sig_params.push(pty);
            param_ranges.push(prange);
        }
        let (ret_ty, ret_range) = match &f.ret_ty {
            Some(t) => self.resolve_type_with_range(t, f.span, false),
            None => (IrType::Unit, None),
        };
        let id = self.program.functions.len() as u32;
        if param_ranges.iter().any(|r| r.is_some()) {
            self.fn_param_ranges.insert(id, param_ranges.clone());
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
                            self.program.reentrant_budgets.insert(
                                id,
                                ReentrantBudget {
                                    max_depth: n,
                                    enforced: false,
                                },
                            );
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
                    .or_else(|| {
                        arg.strip_prefix("prio(")
                            .and_then(|s| s.strip_suffix(')'))
                    })
                    .and_then(|s| s.parse::<u8>().ok())
            })
        };
        let interrupt_attr = f.attrs.iter().find(|a| a.name == "interrupt");
        let interrupt_source = interrupt_attr.and_then(|a| a.args.first().cloned());
        if let Some(attr) = interrupt_attr
            && let Some(prio) = parse_prio(&attr.args)
        {
            self.program.isr_priorities.insert(id, prio);
        }
        if let Some(isr_attr) = f.attrs.iter().find(|a| a.name == "isr_entry") {
            let prio = parse_prio(&isr_attr.args).unwrap_or(0);
            self.program.isr_entries.insert(id, prio);
        }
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
            if f.attrs.iter().any(|a| a.name == "overlay") {
                self.error(
                    format!("`#[entry]` function `{sig_name}` cannot be placed in an overlay"),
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
        let isr_using = interrupt_attr.and_then(|a| {
            a.args.iter().skip(1).find_map(|arg| {
                arg.strip_prefix("using(")
                    .and_then(|s| s.strip_suffix(')'))
                    .or_else(|| arg.strip_prefix("using="))
                    .and_then(|s| s.parse::<u8>().ok())
            })
        });
        if let Some(ref src_name) = interrupt_source {
            if !sig_params.is_empty() || ret_ty != IrType::Unit {
                self.error(
                    format!("`#[interrupt({src_name})]` handler `{sig_name}` must have signature `fn()`"),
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
            .zip(sig_params.into_iter())
            .enumerate()
            .map(|(i, (p, ty))| LocalSlot {
                id: i as SlotId,
                name: p.name.clone(),
                ty: if matches!(ty, IrType::Bcd { .. }) { IrType::Ref { mutable: false, inner: Box::new(ty) } } else { ty },
                mutable: false,
            })
            .collect();

        let mir_ret_ty = if ret_ty.is_aggregate() {
            let sret_slot = locals.len() as SlotId;
            locals.push(LocalSlot {
                id: sret_slot,
                name: "__sret".to_string(),
                ty: IrType::Ref {
                    mutable: true,
                    inner: Box::new(ret_ty.clone()),
                },
                mutable: false,
            });
            self.fn_sret.insert(id, (sret_slot, ret_ty));
            IrType::Unit
        } else {
            ret_ty
        };

        let owner_state = f
            .attrs
            .iter()
            .find(|a| a.name == "overlay")
            .and_then(|a| a.args.first())
            .and_then(|arg| self.resolve_overlay_owner_state(arg, f.span));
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

        let requires_di = f
            .attrs
            .iter()
            .any(|a| a.name == "requires" && a.args.iter().any(|x| x == "di"));
        let export_name = self.parse_export_name(&f.attrs, "function");

        let mut seen_inline_always = false;
        let mut seen_inline_never = false;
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
                    seen_inline_never = true;
                }
                _ => {}
            }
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
            param_count: locals.len(),
            locals,
            ret_ty: mir_ret_ty,
            is_test,
            expected_panic,
            is_reentrant,
            interrupt_source,
            isr_using,
            requires_banks: Vec::new(),
            requires_di,
            overlay_state: None,
            owner_state,
            mock_target,
            export_name,
            cycle_budget,
            loop_bounds: HashMap::new(),
            blocks: vec![BasicBlock::default()],
            next_val: 0,
        });
        if f.span.file_id != u16::MAX {
            self.program.fn_source_files.insert(id, f.span.file_id);
        }
        id
    }

    pub(super) fn const_scalar_type(&mut self, expr: &Expr, expected: &IrType) -> Option<IrType> {
        match &expr.kind {
            ExprKind::Path(path) if path.as_slice() == ["Handle", "NONE"] => {
                matches!(expected, IrType::Handle(_)).then(|| expected.clone())
            }
            ExprKind::Path(path) if path.len() == 2 => self.enums.get(&path[0])
                .filter(|(_, variants)| variants.contains_key(&path[1]))
                .map(|(repr, _)| IrType::Enum { name: path[0].clone(), repr: *repr }),
            ExprKind::Ident(name) => self.consts.get(name).map(|(ty, _)| ty.clone())
                .or_else(|| self.const_decl_types.get(name).cloned()),
            ExprKind::Cast { ty, .. } => Some(self.resolve_type(ty, expr.span, false)),
            ExprKind::IntLit { suffix, .. } => Some(if let Some(suffix) = suffix {
                self.resolve_type(&TypeExpr::Named(suffix.clone()), expr.span, false)
            } else if matches!(expected, IrType::Int(_)) { expected.clone() }
            else { IrType::Int(IntType::U8) }),
            ExprKind::BoolLit(_) => Some(IrType::Bool),
            ExprKind::ByteLit(_) => Some(IrType::Int(IntType::U8)),
            ExprKind::FixedLit { .. } => Some(if matches!(expected, IrType::Fixed { .. }) {
                expected.clone()
            } else { IrType::Fixed { base: IntType::I16, frac_bits: 8 } }),
            ExprKind::Unary { expr, .. } => self.const_scalar_type(expr, expected),
            _ => None,
        }
    }

    pub(super) fn eval_const_expr(&mut self, expr: &Expr, expected_ty: &IrType) -> Option<i64> {
        let actual = self.const_scalar_type(expr, expected_ty);
        if let Some(actual) = &actual
            && (matches!(actual, IrType::Enum { .. } | IrType::Handle(_)) || matches!(expected_ty, IrType::Enum { .. } | IrType::Handle(_)))
            && actual != expected_ty
        {
            self.error(format!("enum initializer type mismatch: `{actual:?}` vs `{expected_ty:?}` (use explicit `as` cast)"), expr.span);
            return None;
        }
        if actual.is_none() && matches!(expected_ty, IrType::Enum { .. })
        {
            self.error("enum initializer requires a variant or explicit integer cast", expr.span);
            return None;
        }
        match &expr.kind {
            ExprKind::Path(path) if path.as_slice() == ["Handle", "NONE"] => {
                if matches!(expected_ty, IrType::Handle(_)) { Some(255) }
                else { self.error("`Handle::NONE` requires a `Handle<T>` type context", expr.span); None }
            }
            ExprKind::Path(path) if path.len() == 2 => self.enums.get(&path[0])
                .and_then(|(_, variants)| variants.get(&path[1])).copied(),
            ExprKind::Cast { expr: inner, ty, .. } => {
                let target = self.resolve_type(ty, expr.span, false);
                let source = self.const_scalar_type(inner, &target)?;
                if (matches!(source, IrType::Enum { .. }) || matches!(target, IrType::Enum { .. }))
                    && (!matches!(source, IrType::Int(_) | IrType::Enum { .. })
                        || !matches!(target, IrType::Int(_) | IrType::Enum { .. }))
                {
                    self.error("enum casts require integer or enum types", expr.span);
                    return None;
                }
                let value = if let IrType::Bcd { digits } = source {
                    if !matches!(target, IrType::Int(_)) {return None;}
                    let bytes=self.eval_const_bytes(inner,&source)?;
                    aun_ir::bcd::unpack(&bytes,digits)? as i64
                } else {self.eval_const_expr(inner, &source)?};
                match target {
                    IrType::Int(it) | IrType::Enum { repr: it, .. } => Some(if it.is_signed() { (value << (64 - it.bit_width())) >> (64 - it.bit_width()) }
                        else { value & ((1i64 << it.bit_width()) - 1) }),
                    _ => None,
                }
            }

            ExprKind::IntLit { value, .. } => {
                if matches!(expected_ty, IrType::Enum { .. }) {
                    self.error("integer literals require an explicit `as Enum` cast", expr.span);
                    None
                } else { Some(*value as i64) }
            },
            ExprKind::BoolLit(b) => Some(if *b { 1 } else { 0 }),
            ExprKind::ByteLit(b) => Some(*b as i64),
            ExprKind::FixedLit { text, .. } => {
                if let IrType::Fixed { base, frac_bits } = expected_ty {
                    self.parse_fixed_scaled(text, *base, *frac_bits, expr.span)
                } else {
                    None
                }
            }
            ExprKind::Ident(name) => self.consts.get(name).map(|(_, v)| *v),
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => self.eval_const_expr(inner, expected_ty).map(|v| -v),
            ExprKind::Binary { op, lhs, rhs, .. } => {
                let l = self.eval_const_expr(lhs, expected_ty)?;
                let r = self.eval_const_expr(rhs, expected_ty)?;
                match op {
                    BinOp::Add => l.checked_add(r),
                    BinOp::Sub => l.checked_sub(r),
                    BinOp::Mul => l.checked_mul(r),
                    BinOp::Div => (r != 0).then(|| l / r),
                    BinOp::Rem => (r != 0).then(|| l % r),
                    BinOp::BitAnd => Some(l & r),
                    BinOp::BitOr => Some(l | r),
                    BinOp::BitXor => Some(l ^ r),
                    BinOp::Shl => u32::try_from(r).ok().and_then(|s| l.checked_shl(s)),
                    BinOp::Shr => u32::try_from(r).ok().and_then(|s| l.checked_shr(s)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn eval_fixed_addr(&mut self, expr: &Expr, what: &str) -> Option<u16> {
        let u16t = IrType::Int(IntType::U16);
        let Some(v) = self.eval_const_expr(expr, &u16t) else {
            self.error(
                format!("expected compile-time constant integer address after `@` for {what}"),
                expr.span,
            );
            return None;
        };
        if let Ok(addr) = u16::try_from(v) {
            Some(addr)
        } else {
            self.error(
                format!("fixed {what} address `{v}` out of 16-bit range (0..=0xFFFF)"),
                expr.span,
            );
            None
        }
    }

    pub(super) fn eval_const_bytes(&mut self, expr: &Expr, expected_ty: &IrType) -> Option<Vec<u8>> {
        let total_size = self.program.type_size(expected_ty) as usize;
        // A struct / array constant used by name contributes the bytes of its own initializer.
        if matches!(expected_ty, IrType::Array { .. } | IrType::Struct(_) | IrType::Bcd { .. })
            && let ExprKind::Ident(name) = &expr.kind
        {
            let (ty, value) = self.aggregate_consts.get(name)?.clone();
            if ty != *expected_ty || self.aggregate_const_stack.contains(name) {
                return None;
            }
            self.aggregate_const_stack.push(name.clone());
            let bytes = self.eval_const_bytes(&value, &ty);
            self.aggregate_const_stack.pop();
            return bytes;
        }
        match expected_ty {
            IrType::Bcd { digits } => self.bcd_constant(expr, *digits),
            IrType::Int(_) | IrType::Enum { .. } | IrType::Handle(_) | IrType::Fixed { .. } | IrType::Bool => {
                let val = self.eval_const_expr(expr, expected_ty)?;
                let mut out = vec![0u8; total_size];
                let le = val.to_le_bytes();
                for (d, s) in out.iter_mut().zip(le.iter()) {
                    *d = *s;
                }
                Some(out)
            }
            IrType::Array { elem, len } => {
                let elem_sz = self.program.type_size(elem) as usize;
                let mut out = vec![0u8; total_size];
                match &expr.kind {
                    ExprKind::ArrayLit(elems) => {
                        if elems.len() != *len as usize {
                            return None;
                        }
                        for (i, e) in elems.iter().enumerate() {
                            let eb = self.eval_const_bytes(e, elem)?;
                            let off = i * elem_sz;
                            out[off..off + elem_sz].copy_from_slice(&eb[..elem_sz]);
                        }
                        Some(out)
                    }
                    ExprKind::ArrayRepeat { val, len: rlen } => {
                        if *rlen != *len {
                            return None;
                        }
                        let eb = self.eval_const_bytes(val, elem)?;
                        for i in 0..(*len as usize) {
                            let off = i * elem_sz;
                            out[off..off + elem_sz].copy_from_slice(&eb[..elem_sz]);
                        }
                        Some(out)
                    }
                    ExprKind::StrLit(s)
                        if **elem == IrType::Int(IntType::U8) && s.len() == *len as usize =>
                    {
                        Some(s.as_bytes().to_vec())
                    }
                    ExprKind::ByteStrLit(b)
                        if **elem == IrType::Int(IntType::U8) && b.len() == *len as usize =>
                    {
                        Some(b.clone())
                    }
                    _ => None,
                }
            }
            IrType::Struct(sid) => {
                let ExprKind::StructLit { fields, rest, .. } = &expr.kind else {
                    return None;
                };
                if let Some(bfields) = self.bit_structs.get(sid).cloned() {
                    let mut out = match rest {
                        StructLitRest::None => vec![0u8; total_size],
                        StructLitRest::Default => self.default_bytes_for_type(expected_ty, None)?,
                        StructLitRest::Base(base) => self.eval_const_bytes(base, expected_ty)?,
                    };
                    for (fname, fexpr) in fields {
                        let bf = bfields.iter().find(|f| &f.name == fname)?;
                        let fb = self.eval_const_bytes(fexpr, &bf.ty)?;
                        let mask = ((1u16 << bf.bit_width) - 1) as u8;
                        let clear = !(mask << bf.bit_offset);
                        let val = (fb[0] & mask) << bf.bit_offset;
                        out[bf.byte_offset as usize] = (out[bf.byte_offset as usize] & clear) | val;
                    }
                    return Some(out);
                }
                let sdef = self.program.structs[*sid as usize].clone();
                let mut out = match rest {
                    StructLitRest::None => vec![0u8; total_size],
                    StructLitRest::Default => self.default_bytes_for_type(expected_ty, None)?,
                    StructLitRest::Base(base) => self.eval_const_bytes(base, expected_ty)?,
                };
                for (fname, fexpr) in fields {
                    let fdef = sdef.fields.iter().find(|f| &f.0 == fname)?;
                    let fb = self.eval_const_bytes(fexpr, &fdef.1)?;
                    let off = fdef.2 as usize;
                    let fsz = self.program.type_size(&fdef.1) as usize;
                    out[off..off + fsz].copy_from_slice(&fb[..fsz]);
                }
                Some(out)
            }
            _ => None,
        }
    }

    /// Computes the universal compile-time default byte representation for `ty` (#131):
    /// - integers / fixed-point: `0` (or `range.min` if a declared range excludes `0`)
    /// - `bool`: `false` (`0`)
    /// - `bcd<N>`: all-zero packed bytes (`0`)
    /// - `enum`: first declared variant's discriminant value
    /// - `[T; N]`: element-wise default repeated `N` times
    /// - `struct` / `#[bits]`: declared field default if present, else field type's default
    /// - `Pool` / `Queue`: empty (all-zero) representation
    pub(super) fn default_bytes_for_type(
        &self,
        ty: &IrType,
        range: Option<IntRange>,
    ) -> Option<Vec<u8>> {
        let total_size = self.program.type_size(ty) as usize;
        match ty {
            IrType::Unit => Some(Vec::new()),
            IrType::Bool => Some(vec![0u8]),
            IrType::Int(it) | IrType::Fixed { base: it, .. } => {
                let v = match range {
                    Some(r) if 0 < r.min || 0 > r.max => r.min,
                    _ => 0,
                };
                Some(encode_int_le(v, *it))
            }
            IrType::Bcd { .. } | IrType::Pool { .. } | IrType::Queue { .. } => {
                Some(vec![0u8; total_size])
            }
            IrType::Enum { name, repr } => {
                let first_val = self
                    .program
                    .enums
                    .iter()
                    .find(|e| &e.name == name)
                    .and_then(|e| e.variants.first())
                    .map(|&(_, v)| v)
                    .unwrap_or(0);
                Some(encode_int_le(first_val, *repr))
            }
            IrType::Array { elem, len } => {
                let eb = self.default_bytes_for_type(elem, None)?;
                let mut out = Vec::with_capacity(eb.len() * (*len as usize));
                for _ in 0..*len {
                    out.extend_from_slice(&eb);
                }
                Some(out)
            }
            IrType::Struct(sid) => {
                if let Some(bfields) = self.bit_structs.get(sid) {
                    let mut out = vec![0u8; total_size];
                    for bf in bfields {
                        let fb = if let Some(decl) =
                            self.struct_field_default_bytes.get(&(*sid, bf.name.clone()))
                        {
                            decl.clone()
                        } else {
                            self.default_bytes_for_type(&bf.ty, bf.declared_range)?
                        };
                        let mask = ((1u16 << bf.bit_width) - 1) as u8;
                        let val = (fb.first().copied().unwrap_or(0) & mask) << bf.bit_offset;
                        out[bf.byte_offset as usize] |= val;
                    }
                    return Some(out);
                }
                let sdef = &self.program.structs[*sid as usize];
                let mut out = vec![0u8; total_size];
                for (fname, fty, offset) in &sdef.fields {
                    let fb = if let Some(decl) =
                        self.struct_field_default_bytes.get(&(*sid, fname.clone()))
                    {
                        decl.clone()
                    } else {
                        let frange = self
                            .struct_field_ranges
                            .get(&(*sid, fname.clone()))
                            .copied();
                        self.default_bytes_for_type(fty, frange)?
                    };
                    let off = *offset as usize;
                    let fsz = self.program.type_size(fty) as usize;
                    out[off..off + fsz].copy_from_slice(&fb[..fsz]);
                }
                Some(out)
            }
            _ => None,
        }
    }

    pub(super) fn parse_fixed_scaled(
        &mut self,
        text: &str,
        base: IntType,
        frac_bits: u8,
        span: Span,
    ) -> Option<i64> {
        let val: f64 = text.parse().ok()?;
        let scaled = (val * ((1u64 << frac_bits) as f64)).round() as i64;
        if scaled < base.min_i64() || scaled > base.max_i64() {
            self.error(
                format!("fixed-point literal `{text}` out of range for `fixed<{base}, {frac_bits}>`"),
                span,
            );
            return None;
        }
        Some(scaled)
    }

    pub(super) fn lower_functions(&mut self, file: &File) {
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
                    for method in &m.methods {
                        let mangled = format!("{}::{}", m.name, method.name);
                        if let Some(sig) = self.fn_sigs.get(&mangled).cloned() {
                            let mut lowerer = FnLowerer::new(
                                self,
                                sig.id as usize,
                                Some((mid, None, false)),
                            );
                            lowerer.lower_fn(method);
                        }
                    }
                    for ob in &m.on_blocks {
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
                                self.lower_naked_fn_body(&mangled, method, Some((mid, sid)));
                                continue;
                            }
                            let is_hook = method.name == "on_enter" || method.name == "on_exit";
                            if let Some(sig) = self.fn_sigs.get(&mangled).cloned() {
                                let mut lowerer = FnLowerer::new(
                                    self,
                                    sig.id as usize,
                                    Some((mid, Some(sid), is_hook)),
                                );
                                lowerer.lower_fn(method);
                            }
                        }
                    }
                    self.current_self_machine = None;
                }
                Item::Impl(imp) => {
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

    pub(super) fn intern_rom_bytes(&mut self, bytes: &[u8]) -> u32 {
        if let Some(&id) = self.str_globals.get(bytes) {
            return id;
        }
        let id = self.program.globals.len() as u32;
        let len = bytes.len() as u16;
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

    fn parse_export_name(&mut self, attrs: &[Attr], item_kind: &str) -> Option<String> {
        let attr = attrs.iter().find(|a| a.name == "export_name")?;
        if attr.args.len() != 1 || attr.args[0].is_empty() {
            self.error(
                format!("`#[export_name]` on {item_kind} expects a non-empty symbol name string"),
                attr.span,
            );
            return None;
        }
        let name = &attr.args[0];
        if name.contains(char::is_whitespace) || name.starts_with(|c: char| c.is_ascii_digit()) {
            self.error(
                format!("invalid `#[export_name = \"{name}\"]` symbol identifier"),
                attr.span,
            );
            return None;
        }
        Some(name.clone())
    }

    fn parse_export_asm_layout(&mut self, attrs: &[Attr]) -> Option<String> {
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
            || !prefix.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            self.error(
                format!("invalid `#[export_asm_layout(\"{prefix}\")]` identifier prefix"),
                attr.span,
            );
            return None;
        }
        Some(prefix)
    }

    /// Returns `(soa, align)` requested by `#[layout(...)]`, rejecting any unknown argument.
    fn parse_layout_attr(&mut self, attr: &Attr) -> (bool, Option<u16>) {
        let mut soa = false;
        let mut align = None;
        for arg in &attr.args {
            if arg == "soa" {
                soa = true;
            } else if let Some(n) = arg
                .strip_prefix("align(")
                .and_then(|s| s.strip_suffix(')'))
                .and_then(|s| s.parse::<u16>().ok())
            {
                align = Some(n);
            } else {
                self.error(format!("unknown `#[layout]` argument `{arg}`"), attr.span);
            }
        }
        (soa, align)
    }

    #[allow(clippy::too_many_arguments)]
    fn register_soa_pool_fields(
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
        let IrType::Pool { elem, capacity } = ty else {
            self.error(
                "`#[layout(soa)]` requires a `Pool<Struct, N>` with a struct element type",
                span,
            );
            return None;
        };
        let IrType::Struct(sid) = elem.as_ref() else {
            self.error(
                "`#[layout(soa)]` requires a `Pool<Struct, N>` with a struct element type",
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
        // Note: `pool_gid` will be pushed by caller right after this function returns, so
        // field globals start at `pool_gid + 1`! Wait: we must push field globals AFTER
        // the caller pushes the pool global so `pool_gid` matches its index in `program.globals`!
        let mut fields = Vec::with_capacity(sdef.fields.len());
        let mut next_gid = pool_gid + 1;
        for (fname, fty, foff) in &sdef.fields {
            fields.push((fname.clone(), next_gid, fty.clone(), *foff));
            next_gid += 1;
        }
        self.soa_pools.insert(
            pool_gid,
            SoaPoolInfo {
                struct_id: *sid,
                capacity: *capacity,
                fields,
            },
        );
        let _ = (pool_name, is_mut, align, space, owner_state, owned_by_irq, zero_on_enter);
        let bm_bytes = usize::from(capacity.div_ceil(8));
        Some((
            IrType::Pool {
                elem: Box::new(IrType::Unit),
                capacity: *capacity,
            },
            vec![0u8; bm_bytes],
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn push_soa_pool_field_globals(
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
        let Some(info) = self.soa_pools.get(&pool_gid).cloned() else {
            return;
        };
        for (fname, expected_gid, fty, _) in &info.fields {
            debug_assert_eq!(self.program.globals.len() as u32, *expected_gid);
            let arr_ty = IrType::Array {
                elem: Box::new(fty.clone()),
                len: info.capacity,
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

    fn parse_zero_on_enter(&mut self, attrs: &[Attr], is_mut: bool, in_state: bool) -> bool {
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

    fn parse_owned_by_irq(&mut self, attrs: &[Attr], is_mut: bool, span: Span) -> Option<String> {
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

    pub(super) fn check_queue_spsc_safety(&mut self) {
        if self.queue_spsc_accesses.is_empty() {
            return;
        }
        let n = self.program.functions.len();
        let mut callees: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut has_non_isr_caller = vec![false; n];
        let mut has_isr_caller = vec![false; n];
        let mut is_machine_or_addr_taken = vec![false; n];

        for m in &self.program.machines {
            for st in &m.states {
                if let Some(fid) = st.on_enter {
                    is_machine_or_addr_taken[fid as usize] = true;
                }
                if let Some(fid) = st.on_exit {
                    is_machine_or_addr_taken[fid as usize] = true;
                }
                for &fid in st.methods.values() {
                    is_machine_or_addr_taken[fid as usize] = true;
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
                        IrInst::AddrFn {
                            target: IrFnTarget::Fn(cid),
                            ..
                        } if (*cid as usize) < n => {
                            is_machine_or_addr_taken[*cid as usize] = true;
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
            } else if self.program.isr_entries.contains_key(&f.id) {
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
                || is_machine_or_addr_taken[i]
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

fn encode_int_le(val: i64, it: IntType) -> Vec<u8> {
    match it.byte_size() {
        1 => vec![(val & 0xFF) as u8],
        2 => (val as u16).to_le_bytes().to_vec(),
        4 => (val as u32).to_le_bytes().to_vec(),
        _ => Vec::new(),
    }
}
