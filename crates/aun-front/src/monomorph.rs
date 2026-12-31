//! Traitless AST monomorphization pass for Aun generics (`struct`, `impl`, `fn`, `type`).
//!
//! Runs immediately after module resolution (`resolve::resolve_file`) and before
//! `Checker::check_and_lower`, substituting concrete `TypeExpr` and `const` arguments
//! directly at the AST level so range annotations (`u8 in 0..=N`), `#[bits]`,
//! `machine` exit hooks, `if const`, `const_assert!`, and all 11 ISA backends work
//! without downstream IR changes.

use crate::ast::*;
use crate::diag::Diagnostic;
use aun_ir::Span;
use std::collections::HashMap;

const MAX_INSTANTIATION_DEPTH: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
enum ConcreteArg {
    Type(TypeExpr),
    Const(i64),
}

struct Monomorphizer {
    struct_templates: HashMap<String, StructDecl>,
    impl_templates: HashMap<String, Vec<ImplDecl>>,
    fn_templates: HashMap<String, FnDecl>,
    type_alias_templates: HashMap<String, TypeAliasDecl>,
    scalar_consts: HashMap<String, i64>,
    enum_counts: HashMap<String, i64>,
    global_tys: HashMap<String, TypeExpr>,
    /// Mangled struct name -> (template_name, concrete_args) for reverse unification in fn inference.
    mangled_struct_origin: HashMap<String, (String, Vec<ConcreteArg>)>,
    /// Tracks already-emitted concrete struct mangled names.
    instantiated_structs: HashMap<String, ()>,
    /// Tracks already-emitted concrete fn mangled names.
    instantiated_fns: HashMap<String, ()>,
    /// Monomorphized items appended in deterministic discovery order.
    generated_items: Vec<Item>,
    /// Active instantiation trace `(display_name, call_site_span)` for diagnostics & cycle guard.
    instantiation_stack: Vec<(String, Span)>,
    diagnostics: Vec<Diagnostic>,
}

/// Monomorphizes all generic `struct`, `impl`, `fn`, and `type` items in a resolved `File`.
pub fn monomorphize_file(mut file: File) -> Result<File, Vec<Diagnostic>> {
    crate::stdlib::inject_needed_stdlib(&mut file);
    let has_generics = file.items.iter().any(|item| match item {
        Item::Struct(s) => !s.generics.is_empty(),
        Item::Impl(imp) => !imp.generics.is_empty(),
        Item::Fn(f) => !f.generics.is_empty(),
        Item::TypeAlias(t) => !t.generics.is_empty(),
        _ => false,
    });
    if !has_generics {
        // Still resolve any constant array-length expressions if present.
        let mut m = Monomorphizer::new();
        m.collect_scalar_consts(&file.items);
        let mut items = file.items;
        for item in &mut items {
            m.rewrite_item_in_place(item);
        }
        return if m.diagnostics.is_empty() {
            Ok(File { items })
        } else {
            Err(m.diagnostics)
        };
    }

    let mut m = Monomorphizer::new();
    m.collect_scalar_consts(&file.items);

    let mut concrete_items = Vec::new();
    for item in file.items {
        match item {
            Item::Struct(s) if !s.generics.is_empty() => {
                if s.attrs.iter().any(|a| a.name == "export_asm_layout") {
                    m.error(
                        format!(
                            "`#[export_asm_layout]` cannot be applied to generic struct `{}`",
                            s.name
                        ),
                        s.span,
                    );
                }
                m.struct_templates.insert(s.name.clone(), s);
            }
            Item::Impl(imp) if !imp.generics.is_empty() => {
                m.impl_templates
                    .entry(imp.target.clone())
                    .or_default()
                    .push(imp);
            }
            Item::Fn(f) if !f.generics.is_empty() => {
                if f.is_pub {
                    m.error(
                        format!(
                            "generic function `{}` cannot be a public C-ABI export (use `pub(crate) fn` or a non-generic wrapper)",
                            f.name
                        ),
                        f.span,
                    );
                }
                if f.attrs.iter().any(|a| {
                    matches!(
                        a.name.as_str(),
                        "export" | "naked" | "interrupt" | "isr_entry" | "entry" | "pre_init"
                    )
                }) {
                    m.error(
                        format!(
                            "generic function `{}` cannot carry hardware/export ABI attributes",
                            f.name
                        ),
                        f.span,
                    );
                }
                m.fn_templates.insert(f.name.clone(), f);
            }
            Item::TypeAlias(t) if !t.generics.is_empty() => {
                m.type_alias_templates.insert(t.name.clone(), t);
            }
            other => {
                if let Item::Static(st) = &other {
                    m.global_tys.insert(st.name.clone(), st.ty.clone());
                }
                concrete_items.push(other);
            }
        }
    }

    for item in &mut concrete_items {
        m.rewrite_item_in_place(item);
    }

    // Also update recorded global types after type rewriting.
    let mut final_items = Vec::with_capacity(concrete_items.len() + m.generated_items.len());
    // Emit generated concrete structs/impls/fns alongside concrete items in deterministic order.
    final_items.extend(concrete_items);
    final_items.extend(m.generated_items);

    if m.diagnostics.is_empty() {
        Ok(File { items: final_items })
    } else {
        Err(m.diagnostics)
    }
}

impl Monomorphizer {
    fn new() -> Self {
        Self {
            struct_templates: HashMap::new(),
            impl_templates: HashMap::new(),
            fn_templates: HashMap::new(),
            type_alias_templates: HashMap::new(),
            scalar_consts: HashMap::new(),
            enum_counts: HashMap::new(),
            global_tys: HashMap::new(),
            mangled_struct_origin: HashMap::new(),
            instantiated_structs: HashMap::new(),
            instantiated_fns: HashMap::new(),
            generated_items: Vec::new(),
            instantiation_stack: Vec::new(),
            diagnostics: Vec::new(),
        }
    }

    fn error(&mut self, msg: impl Into<String>, span: Span) {
        let mut full = msg.into();
        if !self.instantiation_stack.is_empty() {
            let trace = self
                .instantiation_stack
                .iter()
                .rev()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>()
                .join(" <- ");
            full.push_str(&format!(" (while instantiating `{trace}`)"));
        }
        self.diagnostics.push(Diagnostic::error(full, span));
    }

    fn collect_scalar_consts(&mut self, items: &[Item]) {
        for item in items {
            match item {
                Item::Const(c) => {
                    if let Some(v) = self.eval_simple_expr(&c.value) {
                        self.scalar_consts.insert(c.name.clone(), v);
                    }
                }
                Item::Enum(e) => {
                    self.enum_counts
                        .insert(e.name.clone(), e.variants.len() as i64);
                }
                _ => {}
            }
        }
    }

    fn eval_simple_expr(&self, expr: &Expr) -> Option<i64> {
        match &expr.kind {
            ExprKind::IntLit { value, .. } => i64::try_from(*value).ok(),
            ExprKind::BoolLit(b) => Some(i64::from(*b)),
            ExprKind::Ident(name) => self.scalar_consts.get(name).copied(),
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => self.eval_simple_expr(inner).and_then(i64::checked_neg),
            ExprKind::Binary { op, lhs, rhs, .. } => {
                let l = self.eval_simple_expr(lhs)?;
                let r = self.eval_simple_expr(rhs)?;
                eval_binop(*op, l, r)
            }
            _ => None,
        }
    }

    fn eval_const_ast(
        &self,
        expr: &ConstAstExpr,
        type_subst: &HashMap<String, TypeExpr>,
        const_subst: &HashMap<String, i64>,
    ) -> Option<i64> {
        match expr {
            ConstAstExpr::Int(v) => Some(*v),
            ConstAstExpr::Name(n) => const_subst
                .get(n)
                .copied()
                .or_else(|| self.scalar_consts.get(n).copied()),
            ConstAstExpr::EnumCount(ty) => {
                let resolved = match ty.as_ref() {
                    TypeExpr::Named(n) => type_subst.get(n).unwrap_or(ty.as_ref()),
                    other => other,
                };
                match resolved {
                    TypeExpr::Named(ename) => self.enum_counts.get(ename).copied(),
                    _ => None,
                }
            }
            ConstAstExpr::Neg(inner) => self
                .eval_const_ast(inner, type_subst, const_subst)
                .and_then(i64::checked_neg),
            ConstAstExpr::BinOp { op, lhs, rhs } => {
                let l = self.eval_const_ast(lhs, type_subst, const_subst)?;
                let r = self.eval_const_ast(rhs, type_subst, const_subst)?;
                eval_binop(*op, l, r)
            }
        }
    }

    fn rewrite_item_in_place(&mut self, item: &mut Item) {
        let empty_t = HashMap::new();
        let empty_c = HashMap::new();
        match item {
            Item::Struct(s) => {
                for (_, fty, default, fspan) in &mut s.fields {
                    self.rewrite_type(fty, &empty_t, &empty_c, *fspan);
                    if let Some(d) = default {
                        self.rewrite_expr(d, &empty_t, &empty_c, &HashMap::new());
                    }
                }
            }
            Item::TypeAlias(t) => {
                let sp = t.span;
                self.rewrite_type(&mut t.ty, &empty_t, &empty_c, sp);
            }
            Item::Static(st) => {
                let sp = st.span;
                self.rewrite_type(&mut st.ty, &empty_t, &empty_c, sp);
                self.global_tys.insert(st.name.clone(), st.ty.clone());
                if let Some(init) = &mut st.init {
                    self.rewrite_expr(init, &empty_t, &empty_c, &HashMap::new());
                }
            }
            Item::Const(c) => {
                let sp = c.span;
                self.rewrite_type(&mut c.ty, &empty_t, &empty_c, sp);
                self.rewrite_expr(&mut c.value, &empty_t, &empty_c, &HashMap::new());
            }
            Item::Fn(f) => {
                self.rewrite_fn(f, &empty_t, &empty_c);
            }
            Item::Impl(imp) => {
                for m in &mut imp.methods {
                    self.rewrite_fn(m, &empty_t, &empty_c);
                }
                for ob in &mut imp.on_blocks {
                    for m in &mut ob.methods {
                        self.rewrite_fn(m, &empty_t, &empty_c);
                    }
                }
            }
            Item::Machine(m) => {
                for (_, fty, fspan) in &mut m.shared_fields {
                    self.rewrite_type(fty, &empty_t, &empty_c, *fspan);
                }
                for st in &mut m.states {
                    self.rewrite_state_decl(st, &empty_t, &empty_c);
                }
                for method in &mut m.methods {
                    self.rewrite_fn(method, &empty_t, &empty_c);
                }
                for ob in &mut m.on_blocks {
                    for method in &mut ob.methods {
                        self.rewrite_fn(method, &empty_t, &empty_c);
                    }
                }
            }
            _ => {}
        }
    }

    fn rewrite_state_decl(
        &mut self,
        st: &mut StateDecl,
        type_subst: &HashMap<String, TypeExpr>,
        const_subst: &HashMap<String, i64>,
    ) {
        for (_, fty, fspan) in &mut st.fields {
            self.rewrite_type(fty, type_subst, const_subst, *fspan);
        }
        for sd in &mut st.statics {
            let sp = sd.span;
            self.rewrite_type(&mut sd.ty, type_subst, const_subst, sp);
            self.global_tys.insert(sd.name.clone(), sd.ty.clone());
            if let Some(init) = &mut sd.init {
                self.rewrite_expr(init, type_subst, const_subst, &HashMap::new());
            }
        }
        for c in &mut st.consts {
            let sp = c.span;
            self.rewrite_type(&mut c.ty, type_subst, const_subst, sp);
            self.rewrite_expr(&mut c.value, type_subst, const_subst, &HashMap::new());
        }
        for f in &mut st.fns {
            self.rewrite_fn(f, type_subst, const_subst);
        }
        for ch in &mut st.children {
            self.rewrite_state_decl(ch, type_subst, const_subst);
        }
    }

    fn rewrite_fn(
        &mut self,
        f: &mut FnDecl,
        type_subst: &HashMap<String, TypeExpr>,
        const_subst: &HashMap<String, i64>,
    ) {
        let mut local_tys = HashMap::new();
        for p in &mut f.params {
            self.rewrite_type(&mut p.ty, type_subst, const_subst, p.span);
            local_tys.insert(p.name.clone(), p.ty.clone());
        }
        if let Some(rt) = &mut f.ret_ty {
            self.rewrite_type(rt, type_subst, const_subst, f.span);
        }
        self.rewrite_block(&mut f.body, type_subst, const_subst, &mut local_tys);
    }

    fn resolve_concrete_args(
        &mut self,
        params: &[GenericParam],
        args: &[GenericArg],
        type_subst: &HashMap<String, TypeExpr>,
        const_subst: &HashMap<String, i64>,
        owner_name: &str,
        span: Span,
    ) -> Option<Vec<ConcreteArg>> {
        if params.len() != args.len() {
            self.error(
                format!(
                    "`{owner_name}` expects {} generic argument(s), found {}",
                    params.len(),
                    args.len()
                ),
                span,
            );
            return None;
        }
        let mut out = Vec::with_capacity(params.len());
        for (p, a) in params.iter().zip(args.iter()) {
            match (p, a) {
                (GenericParam::Type { .. }, GenericArg::Type(t)) => {
                    let mut concrete = t.clone();
                    self.rewrite_type(&mut concrete, type_subst, const_subst, span);
                    out.push(ConcreteArg::Type(concrete));
                }
                (GenericParam::Type { name, .. }, GenericArg::Const(_)) => {
                    self.error(
                        format!(
                            "generic parameter `{name}` of `{owner_name}` expects a type, found a const expression"
                        ),
                        span,
                    );
                    return None;
                }
                (GenericParam::Const { name, .. }, GenericArg::Const(c)) => {
                    if let Some(v) = self.eval_const_ast(c, type_subst, const_subst) {
                        out.push(ConcreteArg::Const(v));
                    } else {
                        self.error(
                            format!(
                                "cannot evaluate const generic argument `{name}` for `{owner_name}` at compile time"
                            ),
                            span,
                        );
                        return None;
                    }
                }
                (GenericParam::Const { name, .. }, GenericArg::Type(TypeExpr::Named(ident))) => {
                    let c = ConstAstExpr::Name(ident.clone());
                    if let Some(v) = self.eval_const_ast(&c, type_subst, const_subst) {
                        out.push(ConcreteArg::Const(v));
                    } else {
                        self.error(
                            format!(
                                "cannot evaluate const generic argument `{ident}` for `{name}` in `{owner_name}`"
                            ),
                            span,
                        );
                        return None;
                    }
                }
                (GenericParam::Const { name, .. }, GenericArg::Type(other)) => {
                    self.error(
                        format!(
                            "const generic parameter `{name}` of `{owner_name}` expects an integer constant, found `{other:?}`"
                        ),
                        span,
                    );
                    return None;
                }
            }
        }
        Some(out)
    }

    fn build_subst_maps(
        params: &[GenericParam],
        args: &[ConcreteArg],
    ) -> (HashMap<String, TypeExpr>, HashMap<String, i64>) {
        let mut tmap = HashMap::new();
        let mut cmap = HashMap::new();
        for (p, a) in params.iter().zip(args.iter()) {
            match (p, a) {
                (GenericParam::Type { name, .. }, ConcreteArg::Type(t)) => {
                    tmap.insert(name.clone(), t.clone());
                }
                (GenericParam::Const { name, .. }, ConcreteArg::Const(v)) => {
                    cmap.insert(name.clone(), *v);
                }
                _ => {}
            }
        }
        (tmap, cmap)
    }

    fn instantiate_struct(
        &mut self,
        name: &str,
        concrete_args: &[ConcreteArg],
        span: Span,
    ) -> Option<String> {
        let mangled = mangle_generic(name, concrete_args);
        if self.instantiated_structs.contains_key(&mangled) {
            return Some(mangled);
        }
        if self.instantiation_stack.len() >= MAX_INSTANTIATION_DEPTH {
            self.error(
                format!("generic instantiation depth limit ({MAX_INSTANTIATION_DEPTH}) exceeded"),
                span,
            );
            return None;
        }
        let template = self.struct_templates.get(name)?.clone();
        self.instantiated_structs.insert(mangled.clone(), ());
        self.mangled_struct_origin
            .insert(mangled.clone(), (name.to_string(), concrete_args.to_vec()));

        let display = format_generic_display(name, concrete_args);
        self.instantiation_stack.push((display, span));

        let (tmap, cmap) = Self::build_subst_maps(&template.generics, concrete_args);
        let mut concrete_struct = StructDecl {
            attrs: template.attrs,
            is_pub: template.is_pub,
            name: mangled.clone(),
            generics: Vec::new(),
            fields: template.fields,
            field_aligns: template.field_aligns,
            span: template.span,
        };
        for (_, fty, default, fspan) in &mut concrete_struct.fields {
            self.rewrite_type(fty, &tmap, &cmap, *fspan);
            if let Some(d) = default {
                self.rewrite_expr(d, &tmap, &cmap, &HashMap::new());
            }
        }
        self.generated_items.push(Item::Struct(concrete_struct));

        // Instantiate all matching generic `impl` blocks for this struct.
        let matching_impls = self.impl_templates.get(name).cloned().unwrap_or_default();
        for imp in matching_impls {
            if let Some((imp_tmap, imp_cmap)) =
                self.match_impl_args(&imp.generics, &imp.target_args, concrete_args)
            {
                let mut concrete_impl = ImplDecl {
                    attrs: imp.attrs,
                    generics: Vec::new(),
                    target: mangled.clone(),
                    target_args: Vec::new(),
                    methods: imp.methods,
                    on_blocks: imp.on_blocks,
                    consts: imp.consts,
                    extern_asms: imp.extern_asms,
                    span: imp.span,
                };
                for m in &mut concrete_impl.methods {
                    self.rewrite_fn(m, &imp_tmap, &imp_cmap);
                }
                self.generated_items.push(Item::Impl(concrete_impl));
            }
        }

        self.instantiation_stack.pop();
        Some(mangled)
    }

    fn match_impl_args(
        &self,
        impl_generics: &[GenericParam],
        target_args: &[GenericArg],
        concrete_args: &[ConcreteArg],
    ) -> Option<(HashMap<String, TypeExpr>, HashMap<String, i64>)> {
        if target_args.len() != concrete_args.len() {
            return None;
        }
        let mut tmap = HashMap::new();
        let mut cmap = HashMap::new();
        let type_param_names: HashMap<&str, ()> = impl_generics
            .iter()
            .filter_map(|g| match g {
                GenericParam::Type { name, .. } => Some((name.as_str(), ())),
                _ => None,
            })
            .collect();
        let const_param_names: HashMap<&str, ()> = impl_generics
            .iter()
            .filter_map(|g| match g {
                GenericParam::Const { name, .. } => Some((name.as_str(), ())),
                _ => None,
            })
            .collect();

        for (pat, conc) in target_args.iter().zip(concrete_args.iter()) {
            match (pat, conc) {
                (GenericArg::Type(TypeExpr::Named(n)), ConcreteArg::Type(ct))
                    if type_param_names.contains_key(n.as_str()) =>
                {
                    if let Some(prev) = tmap.get(n)
                        && prev != ct
                    {
                        return None;
                    }
                    tmap.insert(n.clone(), ct.clone());
                }
                (GenericArg::Type(TypeExpr::Named(n)), ConcreteArg::Const(cv))
                    if const_param_names.contains_key(n.as_str()) =>
                {
                    if let Some(&prev) = cmap.get(n)
                        && prev != *cv
                    {
                        return None;
                    }
                    cmap.insert(n.clone(), *cv);
                }
                (GenericArg::Const(ConstAstExpr::Name(n)), ConcreteArg::Const(cv))
                    if const_param_names.contains_key(n.as_str()) =>
                {
                    if let Some(&prev) = cmap.get(n)
                        && prev != *cv
                    {
                        return None;
                    }
                    cmap.insert(n.clone(), *cv);
                }
                (GenericArg::Const(ConstAstExpr::Int(v)), ConcreteArg::Const(cv)) if v == cv => {}
                (GenericArg::Type(pt), ConcreteArg::Type(ct)) if pt == ct => {}
                _ => return None,
            }
        }
        Some((tmap, cmap))
    }

    fn instantiate_fn(
        &mut self,
        name: &str,
        concrete_args: &[ConcreteArg],
        span: Span,
    ) -> Option<String> {
        let mangled = mangle_generic(name, concrete_args);
        if self.instantiated_fns.contains_key(&mangled) {
            return Some(mangled);
        }
        if self.instantiation_stack.len() >= MAX_INSTANTIATION_DEPTH {
            self.error(
                format!("generic instantiation depth limit ({MAX_INSTANTIATION_DEPTH}) exceeded"),
                span,
            );
            return None;
        }
        let template = self.fn_templates.get(name)?.clone();
        self.instantiated_fns.insert(mangled.clone(), ());

        let display = format_generic_display(name, concrete_args);
        self.instantiation_stack.push((display, span));

        let (tmap, cmap) = Self::build_subst_maps(&template.generics, concrete_args);
        let mut concrete_fn = FnDecl {
            attrs: template.attrs,
            is_pub: false,
            is_exported: false,
            is_unsafe: template.is_unsafe,
            name: mangled.clone(),
            generics: Vec::new(),
            params: template.params,
            ret_ty: template.ret_ty,
            ret_reg: template.ret_reg,
            clobbers: template.clobbers,
            body: template.body,
            span: template.span,
        };
        self.rewrite_fn(&mut concrete_fn, &tmap, &cmap);
        self.generated_items.push(Item::Fn(concrete_fn));

        self.instantiation_stack.pop();
        Some(mangled)
    }

    fn rewrite_type(
        &mut self,
        ty: &mut TypeExpr,
        type_subst: &HashMap<String, TypeExpr>,
        const_subst: &HashMap<String, i64>,
        span: Span,
    ) {
        match ty {
            TypeExpr::Unit | TypeExpr::Never | TypeExpr::Infer | TypeExpr::Bcd { .. } => {}
            TypeExpr::Named(name) => {
                if let Some(repl) = type_subst.get(name) {
                    *ty = repl.clone();
                }
            }
            TypeExpr::Fixed { base, .. } => self.rewrite_type(base, type_subst, const_subst, span),
            TypeExpr::Ranged { base, min, max, .. } => {
                self.rewrite_type(base, type_subst, const_subst, span);
                for bound in [min, max] {
                    if let RangeBound::Const { neg, name } = bound
                        && let Some(&v) = const_subst.get(name)
                    {
                        let final_v = if *neg { -v } else { v };
                        *bound = RangeBound::Int(final_v);
                    }
                }
            }
            TypeExpr::Ref { inner, .. }
            | TypeExpr::VolatileRef { inner, .. }
            | TypeExpr::ConstSlice(inner)
            | TypeExpr::Slice { inner, .. }
            | TypeExpr::Handle(inner)
            | TypeExpr::Pool { elem: inner, .. }
            | TypeExpr::Queue { elem: inner, .. }
            | TypeExpr::Array { elem: inner, .. } => {
                self.rewrite_type(inner, type_subst, const_subst, span);
            }
            TypeExpr::ArrayConst { elem, len } => {
                self.rewrite_type(elem, type_subst, const_subst, span);
                if let Some(v) = self.eval_const_ast(len, type_subst, const_subst) {
                    if v < 0 || v > i64::from(u32::MAX) {
                        self.error(format!("array length `{v}` out of valid range"), span);
                    } else {
                        let resolved_elem = elem.clone();
                        *ty = TypeExpr::Array {
                            elem: resolved_elem,
                            len: v as u32,
                        };
                    }
                } else {
                    self.error(
                        "cannot evaluate const expression for array length at compile time",
                        span,
                    );
                }
            }
            TypeExpr::FnPtr { params, ret, .. } => {
                for (pty, _) in params {
                    self.rewrite_type(pty, type_subst, const_subst, span);
                }
                if let Some((rty, _)) = ret {
                    self.rewrite_type(rty, type_subst, const_subst, span);
                }
            }
            TypeExpr::Generic { name, args } => {
                let gname = name.clone();
                let gargs = args.clone();
                if let Some(alias) = self.type_alias_templates.get(&gname).cloned() {
                    if let Some(cargs) = self.resolve_concrete_args(
                        &alias.generics,
                        &gargs,
                        type_subst,
                        const_subst,
                        &gname,
                        span,
                    ) {
                        let (atmap, acmap) = Self::build_subst_maps(&alias.generics, &cargs);
                        let mut expanded = alias.ty;
                        self.rewrite_type(&mut expanded, &atmap, &acmap, span);
                        *ty = expanded;
                    }
                } else if let Some(st) = self.struct_templates.get(&gname).cloned() {
                    if let Some(cargs) = self.resolve_concrete_args(
                        &st.generics,
                        &gargs,
                        type_subst,
                        const_subst,
                        &gname,
                        span,
                    ) && let Some(mangled) = self.instantiate_struct(&gname, &cargs, span)
                    {
                        *ty = TypeExpr::Named(mangled);
                    }
                } else {
                    self.error(format!("unknown generic type `{gname}`"), span);
                }
            }
        }
    }

    fn rewrite_block(
        &mut self,
        blk: &mut Block,
        type_subst: &HashMap<String, TypeExpr>,
        const_subst: &HashMap<String, i64>,
        local_tys: &mut HashMap<String, TypeExpr>,
    ) {
        let mut inner_locals = local_tys.clone();
        for stmt in &mut blk.stmts {
            self.rewrite_stmt(stmt, type_subst, const_subst, &mut inner_locals);
        }
        if let Some(tail) = &mut blk.tail {
            self.rewrite_expr(tail, type_subst, const_subst, &inner_locals);
        }
    }

    fn rewrite_stmt(
        &mut self,
        stmt: &mut Stmt,
        type_subst: &HashMap<String, TypeExpr>,
        const_subst: &HashMap<String, i64>,
        local_tys: &mut HashMap<String, TypeExpr>,
    ) {
        match stmt {
            Stmt::LetConcat { bindings, init, .. } => {
                self.rewrite_expr(init, type_subst, const_subst, local_tys);
                for b in bindings {
                    self.rewrite_type(&mut b.ty, type_subst, const_subst, b.span);
                    local_tys.insert(b.name.clone(), b.ty.clone());
                }
            }
            Stmt::Let {
                name,
                ty,
                init,
                span,
                ..
            } => {
                if let Some(t) = ty {
                    self.rewrite_type(t, type_subst, const_subst, *span);
                }
                self.rewrite_expr(init, type_subst, const_subst, local_tys);
                if let Some(t) = ty.clone().or_else(|| self.infer_expr_type(init, local_tys)) {
                    local_tys.insert(name.clone(), t);
                }
            }
            Stmt::Assign { target, value, .. } => {
                self.rewrite_expr(target, type_subst, const_subst, local_tys);
                self.rewrite_expr(value, type_subst, const_subst, local_tys);
            }
            Stmt::Expr(e) => self.rewrite_expr(e, type_subst, const_subst, local_tys),
            Stmt::Return(Some(e), _) => self.rewrite_expr(e, type_subst, const_subst, local_tys),
            Stmt::Return(None, _) | Stmt::Break(_) | Stmt::Continue(_) => {}
            Stmt::While { cond, body, .. } => {
                self.rewrite_expr(cond, type_subst, const_subst, local_tys);
                self.rewrite_block(body, type_subst, const_subst, local_tys);
            }
            Stmt::Loop { body, .. } | Stmt::ForBank { body, .. } => {
                self.rewrite_block(body, type_subst, const_subst, local_tys);
            }
            Stmt::For {
                start, end, body, ..
            } => {
                self.rewrite_expr(start, type_subst, const_subst, local_tys);
                self.rewrite_expr(end, type_subst, const_subst, local_tys);
                self.rewrite_block(body, type_subst, const_subst, local_tys);
            }
            Stmt::ForBcd { value, body, .. } => {
                self.rewrite_expr(value, type_subst, const_subst, local_tys);
                self.rewrite_block(body, type_subst, const_subst, local_tys);
            }
            Stmt::ForPool { pool, body, .. } => {
                self.rewrite_expr(pool, type_subst, const_subst, local_tys);
                self.rewrite_block(body, type_subst, const_subst, local_tys);
            }
            Stmt::ForIterable { iterable, body, .. } => {
                self.rewrite_expr(iterable, type_subst, const_subst, local_tys);
                self.rewrite_block(body, type_subst, const_subst, local_tys);
            }
        }
    }

    fn rewrite_expr(
        &mut self,
        expr: &mut Expr,
        type_subst: &HashMap<String, TypeExpr>,
        const_subst: &HashMap<String, i64>,
        local_tys: &HashMap<String, TypeExpr>,
    ) {
        let span = expr.span;
        match &mut expr.kind {
            ExprKind::Ident(name) => {
                if let Some(&v) = const_subst.get(name) {
                    if v >= 0 {
                        expr.kind = ExprKind::IntLit {
                            value: v as u64,
                            suffix: None,
                        };
                    } else {
                        expr.kind = ExprKind::Unary {
                            op: UnaryOp::Neg,
                            expr: Box::new(Expr {
                                kind: ExprKind::IntLit {
                                    value: v.unsigned_abs(),
                                    suffix: None,
                                },
                                span,
                            }),
                        };
                    }
                }
            }
            ExprKind::GenericPath { base, args, tail } => {
                let gname = base.join("::");
                let gargs = args.clone();
                let gtail = tail.clone();
                if let Some(st) = self.struct_templates.get(&gname).cloned() {
                    if let Some(cargs) = self.resolve_concrete_args(
                        &st.generics,
                        &gargs,
                        type_subst,
                        const_subst,
                        &gname,
                        span,
                    ) && let Some(mangled) = self.instantiate_struct(&gname, &cargs, span)
                    {
                        if gtail.is_empty() {
                            expr.kind = ExprKind::Ident(mangled);
                        } else {
                            let mut segs = vec![mangled];
                            segs.extend(gtail);
                            expr.kind = ExprKind::Path(segs);
                        }
                    }
                } else if let Some(ft) = self.fn_templates.get(&gname).cloned() {
                    if let Some(cargs) = self.resolve_concrete_args(
                        &ft.generics,
                        &gargs,
                        type_subst,
                        const_subst,
                        &gname,
                        span,
                    ) && let Some(mangled) = self.instantiate_fn(&gname, &cargs, span)
                    {
                        expr.kind = ExprKind::Ident(mangled);
                    }
                } else {
                    self.error(format!("unknown generic item `{gname}`"), span);
                }
            }
            ExprKind::Call { callee, args } => {
                for a in args.iter_mut() {
                    self.rewrite_expr(a, type_subst, const_subst, local_tys);
                }
                // Check for inferred generic function call (without turbofish).
                if let ExprKind::Ident(fname) = &callee.kind
                    && let Some(ft) = self.fn_templates.get(fname).cloned()
                {
                    if let Some(cargs) = self.infer_fn_generic_args(&ft, args, local_tys, span)
                        && let Some(mangled) = self.instantiate_fn(&ft.name, &cargs, span)
                    {
                        callee.kind = ExprKind::Ident(mangled);
                    }
                    return;
                }
                self.rewrite_expr(callee, type_subst, const_subst, local_tys);
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                self.rewrite_expr(receiver, type_subst, const_subst, local_tys);
                for a in args {
                    self.rewrite_expr(a, type_subst, const_subst, local_tys);
                }
            }
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Ref { expr: inner, .. }
            | ExprKind::Deref(inner)
            | ExprKind::Field { base: inner, .. }
            | ExprKind::IsState { expr: inner, .. }
            | ExprKind::Assert { cond: inner }
            | ExprKind::ConstAssert { cond: inner, .. }
            | ExprKind::BcdFrom { bytes: inner, .. } => {
                self.rewrite_expr(inner, type_subst, const_subst, local_tys);
            }
            ExprKind::Cast {
                expr: inner, ty, ..
            } => {
                self.rewrite_expr(inner, type_subst, const_subst, local_tys);
                self.rewrite_type(ty, type_subst, const_subst, span);
            }
            ExprKind::TypeIntrinsic { ty, .. } => {
                self.rewrite_type(ty, type_subst, const_subst, span);
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                self.rewrite_expr(lhs, type_subst, const_subst, local_tys);
                self.rewrite_expr(rhs, type_subst, const_subst, local_tys);
            }
            ExprKind::Index { base, index } => {
                self.rewrite_expr(base, type_subst, const_subst, local_tys);
                self.rewrite_expr(index, type_subst, const_subst, local_tys);
            }
            ExprKind::SliceIndex {
                base, start, end, ..
            } => {
                self.rewrite_expr(base, type_subst, const_subst, local_tys);
                if let Some(s) = start {
                    self.rewrite_expr(s, type_subst, const_subst, local_tys);
                }
                if let Some(e) = end {
                    self.rewrite_expr(e, type_subst, const_subst, local_tys);
                }
            }
            ExprKind::StructLit { fields, rest, .. } => {
                for (_, e) in fields {
                    self.rewrite_expr(e, type_subst, const_subst, local_tys);
                }
                if let StructLitRest::Base(b) = rest {
                    self.rewrite_expr(b, type_subst, const_subst, local_tys);
                }
            }
            ExprKind::ArrayLit(es) | ExprKind::Concat(es) => {
                for e in es {
                    self.rewrite_expr(e, type_subst, const_subst, local_tys);
                }
            }
            ExprKind::ArrayRepeat { val, .. } => {
                self.rewrite_expr(val, type_subst, const_subst, local_tys);
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            }
            | ExprKind::IfConst {
                cond,
                then_block,
                else_branch,
            } => {
                self.rewrite_expr(cond, type_subst, const_subst, local_tys);
                let mut locals_copy = local_tys.clone();
                self.rewrite_block(then_block, type_subst, const_subst, &mut locals_copy);
                if let Some(eb) = else_branch {
                    self.rewrite_expr(eb, type_subst, const_subst, local_tys);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.rewrite_expr(scrutinee, type_subst, const_subst, local_tys);
                for (_, body) in arms {
                    self.rewrite_expr(body, type_subst, const_subst, local_tys);
                }
            }
            ExprKind::Block(b)
            | ExprKind::WithBank { body: b, .. }
            | ExprKind::Critical { body: b }
            | ExprKind::Unsafe { body: b } => {
                let mut locals_copy = local_tys.clone();
                self.rewrite_block(b, type_subst, const_subst, &mut locals_copy);
            }
            ExprKind::Transit { fields, .. } => {
                for (_, e) in fields {
                    self.rewrite_expr(e, type_subst, const_subst, local_tys);
                }
            }
            ExprKind::InlineAsm {
                inputs, outputs, ..
            } => {
                for op in inputs {
                    self.rewrite_expr(&mut op.expr, type_subst, const_subst, local_tys);
                }
                for op in outputs {
                    self.rewrite_expr(&mut op.expr, type_subst, const_subst, local_tys);
                }
            }
            _ => {}
        }
    }

    fn infer_expr_type(
        &self,
        expr: &Expr,
        local_tys: &HashMap<String, TypeExpr>,
    ) -> Option<TypeExpr> {
        match &expr.kind {
            ExprKind::Ident(n) => local_tys
                .get(n)
                .cloned()
                .or_else(|| self.global_tys.get(n).cloned()),
            ExprKind::IntLit {
                suffix: Some(s), ..
            } => Some(TypeExpr::Named(s.clone())),
            ExprKind::FixedLit {
                suffix: Some(s), ..
            } => Some(TypeExpr::Named(s.clone())),
            ExprKind::BoolLit(_) => Some(TypeExpr::Named("bool".into())),
            ExprKind::ByteLit(_) => Some(TypeExpr::Named("u8".into())),
            ExprKind::Ref { mutable, expr } => {
                let inner = self.infer_expr_type(expr, local_tys)?;
                Some(TypeExpr::Ref {
                    mutable: *mutable,
                    inner: Box::new(inner),
                })
            }
            ExprKind::Deref(inner) => match self.infer_expr_type(inner, local_tys)? {
                TypeExpr::Ref { inner, .. } | TypeExpr::VolatileRef { inner, .. } => Some(*inner),
                _ => None,
            },
            ExprKind::Cast { ty, .. } => Some(ty.clone()),
            ExprKind::StructLit { name, .. } => Some(TypeExpr::Named(name.clone())),
            ExprKind::TypeIntrinsic { name, ty } => match name.as_str() {
                "default" => Some(ty.clone()),
                "sizeof" | "enum_count" => Some(TypeExpr::Named("u16".into())),
                "enum_is_dense_zero" => Some(TypeExpr::Named("bool".into())),
                _ => None,
            },
            _ => None,
        }
    }

    fn infer_fn_generic_args(
        &mut self,
        ft: &FnDecl,
        args: &[Expr],
        local_tys: &HashMap<String, TypeExpr>,
        span: Span,
    ) -> Option<Vec<ConcreteArg>> {
        if ft.params.len() != args.len() {
            self.error(
                format!(
                    "generic function `{}` expects {} argument(s), found {}",
                    ft.name,
                    ft.params.len(),
                    args.len()
                ),
                span,
            );
            return None;
        }
        let mut tmap: HashMap<String, TypeExpr> = HashMap::new();
        let mut cmap: HashMap<String, i64> = HashMap::new();
        let tparams: HashMap<&str, ()> = ft
            .generics
            .iter()
            .filter_map(|g| match g {
                GenericParam::Type { name, .. } => Some((name.as_str(), ())),
                _ => None,
            })
            .collect();
        let cparams: HashMap<&str, ()> = ft
            .generics
            .iter()
            .filter_map(|g| match g {
                GenericParam::Const { name, .. } => Some((name.as_str(), ())),
                _ => None,
            })
            .collect();

        for (param, arg) in ft.params.iter().zip(args.iter()) {
            if let Some(arg_ty) = self.infer_expr_type(arg, local_tys) {
                self.unify_type(
                    &param.ty, &arg_ty, &tparams, &cparams, &mut tmap, &mut cmap, &ft.name,
                    arg.span,
                );
            }
        }

        let mut out = Vec::with_capacity(ft.generics.len());
        for g in &ft.generics {
            match g {
                GenericParam::Type { name, .. } => {
                    if let Some(t) = tmap.get(name) {
                        out.push(ConcreteArg::Type(t.clone()));
                    } else {
                        self.error(
                            format!(
                                "cannot infer generic type parameter `{name}` for `{}` (specify explicitly with `{}::<...>`)",
                                ft.name, ft.name
                            ),
                            span,
                        );
                        return None;
                    }
                }
                GenericParam::Const { name, .. } => {
                    if let Some(&v) = cmap.get(name) {
                        out.push(ConcreteArg::Const(v));
                    } else {
                        self.error(
                            format!(
                                "cannot infer const generic parameter `{name}` for `{}` (specify explicitly with `{}::<...>`)",
                                ft.name, ft.name
                            ),
                            span,
                        );
                        return None;
                    }
                }
            }
        }
        Some(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn unify_type(
        &mut self,
        pat: &TypeExpr,
        actual: &TypeExpr,
        tparams: &HashMap<&str, ()>,
        cparams: &HashMap<&str, ()>,
        tmap: &mut HashMap<String, TypeExpr>,
        cmap: &mut HashMap<String, i64>,
        fn_name: &str,
        span: Span,
    ) {
        match (pat, actual) {
            (TypeExpr::Named(p), act) if tparams.contains_key(p.as_str()) => {
                if let Some(prev) = tmap.get(p) {
                    if prev != act {
                        self.error(
                            format!(
                                "conflicting inferred types for `{p}` in `{fn_name}`: `{prev:?}` vs `{act:?}`"
                            ),
                            span,
                        );
                    }
                } else {
                    tmap.insert(p.clone(), act.clone());
                }
            }
            (TypeExpr::Ref { inner: pi, .. }, TypeExpr::Ref { inner: ai, .. })
            | (TypeExpr::Slice { inner: pi, .. }, TypeExpr::Slice { inner: ai, .. })
            | (TypeExpr::ConstSlice(pi), TypeExpr::ConstSlice(ai))
            | (TypeExpr::Handle(pi), TypeExpr::Handle(ai)) => {
                self.unify_type(pi, ai, tparams, cparams, tmap, cmap, fn_name, span);
            }
            (TypeExpr::Array { elem: pi, .. }, TypeExpr::Array { elem: ai, .. }) => {
                self.unify_type(pi, ai, tparams, cparams, tmap, cmap, fn_name, span);
            }
            (
                TypeExpr::ArrayConst {
                    elem: pi,
                    len: ConstAstExpr::Name(cn),
                },
                TypeExpr::Array { elem: ai, len },
            ) => {
                self.unify_type(pi, ai, tparams, cparams, tmap, cmap, fn_name, span);
                if cparams.contains_key(cn.as_str()) {
                    let v = i64::from(*len);
                    if let Some(&prev) = cmap.get(cn) {
                        if prev != v {
                            self.error(
                                format!(
                                    "conflicting inferred const values for `{cn}` in `{fn_name}`: {prev} vs {v}"
                                ),
                                span,
                            );
                        }
                    } else {
                        cmap.insert(cn.clone(), v);
                    }
                }
            }
            (TypeExpr::Generic { name, args }, TypeExpr::Named(mangled)) => {
                if let Some((orig_name, orig_args)) =
                    self.mangled_struct_origin.get(mangled).cloned()
                    && orig_name == *name
                    && orig_args.len() == args.len()
                {
                    for (pa, ca) in args.iter().zip(orig_args.iter()) {
                        match (pa, ca) {
                            (GenericArg::Type(pt), ConcreteArg::Type(ct)) => {
                                self.unify_type(
                                    pt, ct, tparams, cparams, tmap, cmap, fn_name, span,
                                );
                            }
                            (GenericArg::Type(TypeExpr::Named(cn)), ConcreteArg::Const(cv))
                            | (GenericArg::Const(ConstAstExpr::Name(cn)), ConcreteArg::Const(cv))
                                if cparams.contains_key(cn.as_str()) =>
                            {
                                if let Some(&prev) = cmap.get(cn) {
                                    if prev != *cv {
                                        self.error(
                                            format!(
                                                "conflicting inferred const values for `{cn}` in `{fn_name}`: {prev} vs {cv}"
                                            ),
                                            span,
                                        );
                                    }
                                } else {
                                    cmap.insert(cn.clone(), *cv);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn eval_binop(op: BinOp, l: i64, r: i64) -> Option<i64> {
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

fn mangle_type(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::Unit => "unit".to_string(),
        TypeExpr::Never => "never".to_string(),
        TypeExpr::Infer => "infer".to_string(),
        TypeExpr::Named(n) => n.replace("::", "_"),
        TypeExpr::Fixed { base, frac_bits } => format!("fixed_{}_{}", mangle_type(base), frac_bits),
        TypeExpr::Bcd { digits } => format!("bcd_{digits}"),
        TypeExpr::Ref { mutable, inner } => format!(
            "{}_{}",
            if *mutable { "rmut" } else { "ref" },
            mangle_type(inner)
        ),
        TypeExpr::VolatileRef { mutable, inner } => format!(
            "{}_{}",
            if *mutable { "vrmut" } else { "vref" },
            mangle_type(inner)
        ),
        TypeExpr::ConstSlice(inner) => format!("cslice_{}", mangle_type(inner)),
        TypeExpr::Slice { mutable, inner } => format!(
            "{}_{}",
            if *mutable { "smut" } else { "slice" },
            mangle_type(inner)
        ),
        TypeExpr::Array { elem, len } => format!("arr_{}_{}", mangle_type(elem), len),
        TypeExpr::ArrayConst { elem, .. } => format!("arrc_{}", mangle_type(elem)),
        TypeExpr::Pool { elem, capacity } => format!("pool_{}_{}", mangle_type(elem), capacity),
        TypeExpr::Queue { elem, capacity } => format!("queue_{}_{}", mangle_type(elem), capacity),
        TypeExpr::Handle(inner) => format!("handle_{}", mangle_type(inner)),
        TypeExpr::Ranged {
            base,
            min,
            max,
            inclusive,
        } => {
            let b = |rb: &RangeBound| match rb {
                RangeBound::Int(v) => {
                    if *v < 0 {
                        format!("n{}", v.unsigned_abs())
                    } else {
                        v.to_string()
                    }
                }
                RangeBound::Fixed { neg, text } => {
                    format!("{}{}", if *neg { "n" } else { "" }, text.replace('.', "_"))
                }
                RangeBound::Const { neg, name } => {
                    format!("{}{}", if *neg { "n" } else { "" }, name)
                }
            };
            format!(
                "rng_{}_{}_{}_{}",
                mangle_type(base),
                b(min),
                if *inclusive { "to" } else { "lt" },
                b(max)
            )
        }
        TypeExpr::Generic { name, .. } => name.replace("::", "_"),
        TypeExpr::FnPtr { .. } => "fnptr".to_string(),
    }
}

fn mangle_generic(base: &str, args: &[ConcreteArg]) -> String {
    let suffix = args
        .iter()
        .map(|a| match a {
            ConcreteArg::Type(t) => mangle_type(t),
            ConcreteArg::Const(v) => {
                if *v < 0 {
                    format!("n{}", v.unsigned_abs())
                } else {
                    v.to_string()
                }
            }
        })
        .collect::<Vec<_>>()
        .join("__");
    format!("{base}__{suffix}")
}

fn format_generic_display(base: &str, args: &[ConcreteArg]) -> String {
    let list = args
        .iter()
        .map(|a| match a {
            ConcreteArg::Type(t) => mangle_type(t),
            ConcreteArg::Const(v) => v.to_string(),
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("{base}<{list}>")
}
