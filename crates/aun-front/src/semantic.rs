//! Semantic model produced by `aun-front`'s type checker and lowerer.
//!
//! Captures scope-aware definitions, exact resolved references, compiler-inferred
//! expression and `let` binding types, lexical local scopes, and struct/machine/enum
//! member tables. Returned by [`crate::Checker::check_and_lower_with_semantic`]
//! even when diagnostics contain errors so IDE/LSP features always have accurate,
//! compiler-checked semantics rather than ad-hoc lexical heuristics.

use crate::ast::{File, FnDecl, Item, StateDecl};
use crate::check::Checker;
use crate::diag::SourceMap;
use crate::lexer::{Lexer, Token, TokenKind};
use aun_ir::{IrProgram, IrType, Span};
use std::collections::{HashMap, HashSet};

/// Unique identifier for a symbol definition within a [`SemanticModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DefId(pub u32);

/// Semantic classification of a definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DefKind {
    Function,
    Method,
    ExternFn,
    Struct,
    Field,
    Enum,
    EnumVariant,
    TypeAlias,
    Machine,
    MachineState,
    Static,
    Const,
    Param,
    Local { mutable: bool },
}

impl DefKind {
    fn tag(self) -> u8 {
        match self {
            Self::Function => 1,
            Self::Method => 2,
            Self::ExternFn => 3,
            Self::Struct => 4,
            Self::Field => 5,
            Self::Enum => 6,
            Self::EnumVariant => 7,
            Self::TypeAlias => 8,
            Self::Machine => 9,
            Self::MachineState => 10,
            Self::Static => 11,
            Self::Const => 12,
            Self::Param => 13,
            Self::Local { .. } => 14,
        }
    }

    /// Human-readable label shown in hover cards.
    pub fn label(self) -> &'static str {
        match self {
            Self::Function => "function",
            Self::Method => "method",
            Self::ExternFn => "extern \"asm\" function",
            Self::Struct => "struct",
            Self::Field => "field",
            Self::Enum => "enum",
            Self::EnumVariant => "enum variant",
            Self::TypeAlias => "type alias",
            Self::Machine => "machine",
            Self::MachineState => "state",
            Self::Static => "static",
            Self::Const => "const",
            Self::Param => "parameter",
            Self::Local { mutable: true } => "mutable local variable",
            Self::Local { mutable: false } => "local variable",
        }
    }

    pub fn is_local(self) -> bool {
        matches!(self, Self::Param | Self::Local { .. })
    }
}

/// Metadata for a single resolved symbol definition.
#[derive(Debug, Clone)]
pub struct DefInfo {
    pub id: DefId,
    /// Unmangled source identifier name (refined from source tokens when available).
    pub name: String,
    pub qualified_name: String,
    pub kind: DefKind,
    /// Formatted compiler-checked type string (e.g. `u8`, `&mut Actor`).
    pub ty: String,
    /// Formatted declaration signature suitable for hover cards.
    pub signature: String,
    pub detail: Option<String>,
    /// Full AST span of the declaration item/statement/parameter.
    pub decl_span: Span,
    /// Exact byte span of the declared identifier token (refined from `SourceMap`).
    pub name_span: Span,
    /// True if this definition came from a monomorphized generic instantiation
    /// (so callers may prefer the uninstantiated generic signature from the raw AST).
    pub is_monomorphized: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RefSpanKind {
    /// Span already covers the exact identifier token.
    Exact,
    /// Declaration site: resolves to `defs[target].name_span`.
    Decl,
    /// Member access (`base.field` / `recv.method(...)`): span covers `base.end..expr.end`.
    MemberTail,
    /// Struct literal type name (`Point { ... }`): span covers the whole `StructLit`.
    StructLitName,
    /// Struct literal field name (`Point { x: 1 }`): span covers `struct_lit.start..val.start`.
    StructLitField,
    /// Qualified path head (`Mode::Idle`): span covers the `Path` expression.
    PathHead,
    /// Qualified path tail (`Mode::Idle`): span covers the `Path` expression.
    PathTail,
}

/// A resolved reference to a [`DefId`] at a source [`Span`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedRef {
    pub span: Span,
    pub target: DefId,
    pub is_decl: bool,
    pub(crate) span_kind: RefSpanKind,
}

/// A lexical local/parameter binding visible within `scope_span` starting at `decl_offset`.
#[derive(Debug, Clone)]
pub struct LocalScopeEntry {
    pub scope_span: Span,
    pub decl_offset: u32,
    pub def_id: DefId,
    pub name: String,
    pub ty: String,
    pub mutable: bool,
}

/// Classification of a type member in [`SemanticModel::members_of`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemberKind {
    Field,
    Method,
    Variant,
}

/// A field, method, or variant belonging to a struct, machine, or enum.
#[derive(Debug, Clone)]
pub struct MemberInfo {
    pub name: String,
    pub kind: MemberKind,
    pub detail: String,
    pub doc: Option<String>,
    pub def_id: Option<DefId>,
}

/// Compiler-checked semantic information attached to an [`crate::AnalyzedProject`].
#[derive(Debug, Default, Clone)]
pub struct SemanticModel {
    pub defs: Vec<DefInfo>,
    pub refs: Vec<ResolvedRef>,
    pub expr_types: Vec<(Span, String)>,
    pub let_inferred_types: HashMap<Span, String>,
    pub local_scopes: Vec<LocalScopeEntry>,
    pub members_by_type: HashMap<String, Vec<MemberInfo>>,

    // Internal lookup indices used during checking/lowering.
    pub(crate) fn_defs: HashMap<u32, DefId>,
    pub(crate) extern_defs: HashMap<u32, DefId>,
    pub(crate) struct_defs: HashMap<u32, DefId>,
    pub(crate) struct_field_defs: HashMap<(u32, String), DefId>,
    pub(crate) machine_defs: HashMap<u32, DefId>,
    pub(crate) machine_field_defs: HashMap<(u32, String), DefId>,
    pub(crate) machine_state_defs: HashMap<(u32, u8), DefId>,
    pub(crate) machine_state_field_defs: HashMap<(u32, u8, String), DefId>,
    pub(crate) enum_defs: HashMap<String, DefId>,
    pub(crate) enum_variant_defs: HashMap<(String, String), DefId>,
    pub(crate) global_defs: HashMap<u32, DefId>,
    pub(crate) const_defs: HashMap<String, DefId>,
    pub(crate) type_alias_defs: HashMap<String, DefId>,
    def_by_decl_span: HashMap<(Span, u8), DefId>,
}

fn is_valid_span(span: Span) -> bool {
    span.file_id != u16::MAX && !(span.start == 0 && span.end == 0)
}

/// Format an `IrType` into human-readable Aun source syntax.
pub fn format_ir_type(program: &IrProgram, ty: &IrType) -> String {
    match ty {
        IrType::Unit => "()".to_string(),
        IrType::Never => "!".to_string(),
        IrType::Bool => "bool".to_string(),
        IrType::U1 => "u1".to_string(),
        IrType::Int(it) => it.to_string(),
        IrType::Fixed { base, frac_bits } => {
            if *base == aun_ir::IntType::I16 && *frac_bits == 8 {
                "q8_8".to_string()
            } else if *base == aun_ir::IntType::I16 && *frac_bits == 6 {
                "q10_6".to_string()
            } else {
                format!("fixed<{base}, {frac_bits}>")
            }
        }
        IrType::Bcd { digits } => format!("bcd<{digits}>"),
        IrType::Ref { mutable, inner } => {
            if *mutable {
                format!("&mut {}", format_ir_type(program, inner))
            } else {
                format!("&{}", format_ir_type(program, inner))
            }
        }
        IrType::VolatileRef { mutable, inner } => {
            if *mutable {
                format!("&mut volatile {}", format_ir_type(program, inner))
            } else {
                format!("&volatile {}", format_ir_type(program, inner))
            }
        }
        IrType::Slice { mutable, elem } => {
            if *mutable {
                format!("&mut [{}]", format_ir_type(program, elem))
            } else {
                format!("&[{}]", format_ir_type(program, elem))
            }
        }
        IrType::ConstSlice(elem) => format!("&const [{}]", format_ir_type(program, elem)),
        IrType::Array { elem, len } => format!("[{}; {len}]", format_ir_type(program, elem)),
        IrType::Struct(sid) => program
            .structs
            .get(*sid as usize)
            .map(|s| s.name.clone())
            .unwrap_or_else(|| format!("struct#{sid}")),
        IrType::Machine(mid) => program
            .machines
            .get(*mid as usize)
            .map(|m| m.name.clone())
            .unwrap_or_else(|| format!("machine#{mid}")),
        IrType::Enum { name, .. } => name.clone(),
        IrType::Pool { elem, capacity } => {
            format!("Pool<{}, {capacity}>", format_ir_type(program, elem))
        }
        IrType::Queue { elem, capacity } => {
            format!("Queue<{}, {capacity}>", format_ir_type(program, elem))
        }
        IrType::Handle(elem) => format!("Handle<{}>", format_ir_type(program, elem)),
        IrType::FnPtr(sig_id) => {
            if let Some(sig) = program.fn_ptr_sigs.get(*sig_id as usize) {
                let params = sig
                    .params
                    .iter()
                    .map(|(t, _)| format_ir_type(program, t))
                    .collect::<Vec<_>>()
                    .join(", ");
                let ret = sig
                    .ret
                    .as_ref()
                    .map(|(t, _)| format!(" -> {}", format_ir_type(program, t)))
                    .unwrap_or_default();
                format!("fn({params}){ret}")
            } else {
                "fn()".to_string()
            }
        }
    }
}

/// Strip leading `&`, `&mut`, `&volatile`, and `&mut volatile` wrappers to get the base type name.
pub fn peel_ref_type_name(ty: &str) -> &str {
    let mut s = ty.trim();
    loop {
        if let Some(rest) = s.strip_prefix("&mut volatile ") {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("&volatile ") {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("&mut ") {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix('&') {
            s = rest.trim_start();
        } else {
            break;
        }
    }
    s
}

impl SemanticModel {
    pub fn is_empty(&self) -> bool {
        self.defs.is_empty() && self.refs.is_empty() && self.expr_types.is_empty()
    }

    pub fn def(&self, id: DefId) -> Option<&DefInfo> {
        self.defs.get(id.0 as usize)
    }

    /// Return the narrowest resolved reference (including declarations) covering `(file_id, byte_offset)`.
    pub fn ref_at(&self, file_id: u16, byte_offset: usize) -> Option<&ResolvedRef> {
        let mut best: Option<&ResolvedRef> = None;
        for r in &self.refs {
            if r.span.file_id != file_id {
                continue;
            }
            let start = r.span.start as usize;
            let end = r.span.end as usize;
            if start <= byte_offset && byte_offset <= end {
                let len = end.saturating_sub(start);
                let better = match best {
                    None => true,
                    Some(prev) => {
                        let prev_len =
                            (prev.span.end as usize).saturating_sub(prev.span.start as usize);
                        len < prev_len || (len == prev_len && !r.is_decl && prev.is_decl)
                    }
                };
                if better {
                    best = Some(r);
                }
            }
        }
        best
    }

    /// Return the definition resolved at `(file_id, byte_offset)` (either a reference or a declaration).
    pub fn def_at(&self, file_id: u16, byte_offset: usize) -> Option<&DefInfo> {
        if let Some(r) = self.ref_at(file_id, byte_offset) {
            return self.def(r.target);
        }
        // Fallback: check declaration `name_span` directly.
        let mut best: Option<&DefInfo> = None;
        for d in &self.defs {
            if d.name_span.file_id != file_id {
                continue;
            }
            let start = d.name_span.start as usize;
            let end = d.name_span.end as usize;
            if start <= byte_offset && byte_offset <= end {
                let len = end.saturating_sub(start);
                let better = match best {
                    None => true,
                    Some(prev) => {
                        let prev_len = (prev.name_span.end as usize)
                            .saturating_sub(prev.name_span.start as usize);
                        len < prev_len
                    }
                };
                if better {
                    best = Some(d);
                }
            }
        }
        best
    }

    /// Return all unique source spans referencing `id` (optionally including its declaration).
    pub fn references_of(&self, id: DefId, include_decl: bool) -> Vec<Span> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for r in &self.refs {
            if r.target != id {
                continue;
            }
            if !include_decl && r.is_decl {
                continue;
            }
            if seen.insert(r.span) {
                out.push(r.span);
            }
        }
        out.sort_by_key(|s| (s.file_id, s.start, s.end));
        out
    }

    /// Return the narrowest compiler-checked expression type covering `(file_id, byte_offset)`.
    pub fn type_at(&self, file_id: u16, byte_offset: usize) -> Option<&str> {
        let mut best: Option<(usize, &str)> = None;
        for (sp, ty) in &self.expr_types {
            if sp.file_id != file_id {
                continue;
            }
            let start = sp.start as usize;
            let end = sp.end as usize;
            if start <= byte_offset && byte_offset <= end {
                let len = end.saturating_sub(start);
                if best.is_none_or(|(bl, _)| len <= bl) {
                    best = Some((len, ty.as_str()));
                }
            }
        }
        best.map(|(_, ty)| ty)
    }

    /// Return the widest compiler-checked expression type whose span ends at (or just before)
    /// `byte_offset` — ideal for resolving the receiver of `expr.`.
    pub fn expr_type_ending_at(&self, file_id: u16, byte_offset: usize) -> Option<&str> {
        let mut best: Option<(usize, usize, &str)> = None;
        for (sp, ty) in &self.expr_types {
            if sp.file_id != file_id {
                continue;
            }
            let start = sp.start as usize;
            let end = sp.end as usize;
            if end <= byte_offset && byte_offset.saturating_sub(end) <= 2 {
                let dist = byte_offset.saturating_sub(end);
                let len = end.saturating_sub(start);
                let better = match best {
                    None => true,
                    Some((bdist, blen, _)) => dist < bdist || (dist == bdist && len > blen),
                };
                if better {
                    best = Some((dist, len, ty.as_str()));
                }
            }
        }
        best.map(|(_, _, ty)| ty)
    }

    /// Return the compiler-inferred type string for a `let` statement with no explicit `: Type`.
    pub fn let_inferred_type(&self, stmt_span: Span) -> Option<&str> {
        self.let_inferred_types.get(&stmt_span).map(String::as_str)
    }

    /// Return all local variables and parameters in scope at `(file_id, byte_offset)`,
    /// resolving shadowing so only the innermost/most-recent visible binding per name is returned.
    pub fn locals_in_scope(&self, file_id: u16, byte_offset: usize) -> Vec<&LocalScopeEntry> {
        let mut visible: Vec<&LocalScopeEntry> = self
            .local_scopes
            .iter()
            .filter(|e| {
                e.scope_span.file_id == file_id
                    && (e.scope_span.start as usize) <= byte_offset
                    && byte_offset <= (e.scope_span.end as usize)
                    && (e.decl_offset as usize) <= byte_offset
            })
            .collect();
        // Sort so narrowest enclosing scope and latest declaration win when shadowing.
        visible.sort_by_key(|e| {
            let scope_len = e.scope_span.end.saturating_sub(e.scope_span.start);
            (scope_len, std::cmp::Reverse(e.decl_offset))
        });
        let mut seen = HashSet::new();
        let mut deduped = Vec::new();
        for entry in visible {
            if seen.insert(entry.name.as_str()) {
                deduped.push(entry);
            }
        }
        deduped
    }

    /// Look up the checked type of a local variable or parameter in scope at `(file_id, byte_offset)`.
    pub fn local_type_in_scope(
        &self,
        file_id: u16,
        byte_offset: usize,
        name: &str,
    ) -> Option<&str> {
        self.locals_in_scope(file_id, byte_offset)
            .into_iter()
            .find(|e| e.name == name)
            .map(|e| e.ty.as_str())
    }

    /// Return all known fields, methods, or variants for a type name (automatically peeling `&`/`&mut`).
    pub fn members_of(&self, type_name: &str) -> &[MemberInfo] {
        let base = peel_ref_type_name(type_name);
        self.members_by_type
            .get(base)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    // -------------------------------------------------------------------------
    // Recording helpers (called by `Checker` and `FnLowerer`)
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_def(
        &mut self,
        name: String,
        qualified_name: String,
        kind: DefKind,
        ty: String,
        signature: String,
        detail: Option<String>,
        decl_span: Span,
    ) -> Option<DefId> {
        if !is_valid_span(decl_span) {
            return None;
        }
        if let Some(&existing) = self.def_by_decl_span.get(&(decl_span, kind.tag())) {
            // Same source declaration instantiated multiple times by monomorphization.
            if let Some(d) = self.defs.get_mut(existing.0 as usize) {
                d.is_monomorphized = true;
            }
            return Some(existing);
        }
        let id = DefId(self.defs.len() as u32);
        self.defs.push(DefInfo {
            id,
            name,
            qualified_name,
            kind,
            ty,
            signature,
            detail,
            decl_span,
            name_span: decl_span,
            is_monomorphized: false,
        });
        self.def_by_decl_span.insert((decl_span, kind.tag()), id);
        self.refs.push(ResolvedRef {
            span: decl_span,
            target: id,
            is_decl: true,
            span_kind: RefSpanKind::Decl,
        });
        Some(id)
    }

    pub(crate) fn record_ref(&mut self, span: Span, target: DefId, span_kind: RefSpanKind) {
        if !is_valid_span(span) {
            return;
        }
        self.refs.push(ResolvedRef {
            span,
            target,
            is_decl: false,
            span_kind,
        });
    }

    pub(crate) fn record_expr_type(&mut self, span: Span, ty: &IrType, program: &IrProgram) {
        if !is_valid_span(span) || matches!(ty, IrType::Unit | IrType::Never) {
            return;
        }
        self.expr_types.push((span, format_ir_type(program, ty)));
    }

    pub(crate) fn record_let_inferred_type(
        &mut self,
        stmt_span: Span,
        ty: &IrType,
        program: &IrProgram,
    ) {
        if !is_valid_span(stmt_span) {
            return;
        }
        self.let_inferred_types
            .insert(stmt_span, format_ir_type(program, ty));
    }

    pub(crate) fn record_local_scope(
        &mut self,
        scope_span: Span,
        decl_offset: u32,
        def_id: DefId,
        name: String,
        ty: String,
        mutable: bool,
    ) {
        if !is_valid_span(scope_span) {
            return;
        }
        self.local_scopes.push(LocalScopeEntry {
            scope_span,
            decl_offset,
            def_id,
            name,
            ty,
            mutable,
        });
    }

    fn push_member(&mut self, type_name: &str, member: MemberInfo) {
        let list = self
            .members_by_type
            .entry(type_name.to_string())
            .or_default();
        if !list
            .iter()
            .any(|m| m.name == member.name && m.kind == member.kind)
        {
            list.push(member);
        }
    }

    /// Populate all item-level definitions and type member tables from the AST and
    /// checked item maps right after `Checker::collect_items` completes.
    pub(crate) fn collect_item_defs(&mut self, file: &File, checker: &Checker) {
        for item in &file.items {
            match item {
                Item::Struct(s) => {
                    let Some(&sid) = checker.struct_ids.get(&s.name) else {
                        continue;
                    };
                    let fields_list: Vec<(String, String, Span)> = if let Some(bfields) =
                        checker.bit_structs.get(&sid)
                    {
                        s.fields
                            .iter()
                            .filter_map(|(fname, _, _, fspan)| {
                                let bf = bfields.iter().find(|b| &b.name == fname)?;
                                Some((
                                    fname.clone(),
                                    format_ir_type(&checker.program, &bf.ty),
                                    *fspan,
                                ))
                            })
                            .collect()
                    } else if let Some(sdef) = checker.program.structs.get(sid as usize) {
                        s.fields
                            .iter()
                            .filter_map(|(fname, _, _, fspan)| {
                                let (_, fty, _) =
                                    sdef.fields.iter().find(|(n, _, _)| n == fname)?;
                                Some((fname.clone(), format_ir_type(&checker.program, fty), *fspan))
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let fields_sig = fields_list
                        .iter()
                        .map(|(n, t, _)| format!("    {n}: {t},"))
                        .collect::<Vec<_>>()
                        .join("\n");
                    let sig = if fields_sig.is_empty() {
                        format!("struct {} {{}}", s.name)
                    } else {
                        format!("struct {} {{\n{fields_sig}\n}}", s.name)
                    };
                    if let Some(def_id) = self.add_def(
                        s.name.clone(),
                        s.name.clone(),
                        DefKind::Struct,
                        s.name.clone(),
                        sig,
                        None,
                        s.span,
                    ) {
                        self.struct_defs.insert(sid, def_id);
                    }
                    for (fname, fty_str, fspan) in fields_list {
                        let fdef = self.add_def(
                            fname.clone(),
                            format!("{}.{fname}", s.name),
                            DefKind::Field,
                            fty_str.clone(),
                            format!("{fname}: {fty_str}"),
                            Some(format!("Field of `struct {}`", s.name)),
                            fspan,
                        );
                        if let Some(fid) = fdef {
                            self.struct_field_defs.insert((sid, fname.clone()), fid);
                        }
                        self.push_member(
                            &s.name,
                            MemberInfo {
                                name: fname,
                                kind: MemberKind::Field,
                                detail: fty_str,
                                doc: Some(format!("Field of `struct {}`", s.name)),
                                def_id: fdef,
                            },
                        );
                    }
                }
                Item::Enum(e) => {
                    let Some(&(repr, ref variants_map)) = checker.enums.get(&e.name) else {
                        continue;
                    };
                    let vlines = e
                        .variants
                        .iter()
                        .map(|(v, _, _)| {
                            let val = variants_map.get(v).copied().unwrap_or(0);
                            format!("    {v} = {val},")
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    let sig = format!("enum {} : {repr} {{\n{vlines}\n}}", e.name);
                    if let Some(def_id) = self.add_def(
                        e.name.clone(),
                        e.name.clone(),
                        DefKind::Enum,
                        e.name.clone(),
                        sig,
                        None,
                        e.span,
                    ) {
                        self.enum_defs.insert(e.name.clone(), def_id);
                    }
                    for (vname, _, vspan) in &e.variants {
                        let val = variants_map.get(vname).copied().unwrap_or(0);
                        let vdef = self.add_def(
                            vname.clone(),
                            format!("{}::{vname}", e.name),
                            DefKind::EnumVariant,
                            e.name.clone(),
                            format!("{}::{vname} = {val}", e.name),
                            Some(format!("Variant of `enum {}`", e.name)),
                            *vspan,
                        );
                        if let Some(vid) = vdef {
                            self.enum_variant_defs
                                .insert((e.name.clone(), vname.clone()), vid);
                        }
                        self.push_member(
                            &e.name,
                            MemberInfo {
                                name: vname.clone(),
                                kind: MemberKind::Variant,
                                detail: format!("{val}"),
                                doc: Some(format!("Variant of `enum {}`", e.name)),
                                def_id: vdef,
                            },
                        );
                    }
                }
                Item::TypeAlias(ta) => {
                    if let Some((ir_ty, _)) = checker.type_aliases.get(&ta.name) {
                        let ty_str = format_ir_type(&checker.program, ir_ty);
                        if let Some(def_id) = self.add_def(
                            ta.name.clone(),
                            ta.name.clone(),
                            DefKind::TypeAlias,
                            ty_str.clone(),
                            format!("type {} = {ty_str};", ta.name),
                            None,
                            ta.span,
                        ) {
                            self.type_alias_defs.insert(ta.name.clone(), def_id);
                        }
                    }
                }
                Item::Machine(m) => {
                    let Some(&mid) = checker.machine_ids.get(&m.name) else {
                        continue;
                    };
                    let Some(mdef) = checker.program.machines.get(mid as usize) else {
                        continue;
                    };
                    let state_names = mdef
                        .states
                        .iter()
                        .map(|s| s.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ");
                    if let Some(def_id) = self.add_def(
                        m.name.clone(),
                        m.name.clone(),
                        DefKind::Machine,
                        m.name.clone(),
                        format!("machine {}", m.name),
                        Some(format!("States: {state_names}")),
                        m.span,
                    ) {
                        self.machine_defs.insert(mid, def_id);
                    }
                    for (fname, _, fspan) in &m.shared_fields {
                        if let Some((_, fty, _)) =
                            mdef.shared_fields.iter().find(|(n, _, _)| n == fname)
                        {
                            let fty_str = format_ir_type(&checker.program, fty);
                            let fdef = self.add_def(
                                fname.clone(),
                                format!("{}.{fname}", m.name),
                                DefKind::Field,
                                fty_str.clone(),
                                format!("{fname}: {fty_str}"),
                                Some(format!("Shared field of `machine {}`", m.name)),
                                *fspan,
                            );
                            if let Some(fid) = fdef {
                                self.machine_field_defs.insert((mid, fname.clone()), fid);
                            }
                            self.push_member(
                                &m.name,
                                MemberInfo {
                                    name: fname.clone(),
                                    kind: MemberKind::Field,
                                    detail: format!("{fty_str} (shared)"),
                                    doc: Some(format!("Shared field of `machine {}`", m.name)),
                                    def_id: fdef,
                                },
                            );
                        }
                    }
                    for st in &m.states {
                        self.collect_machine_state_defs(mid, &m.name, st, checker);
                    }
                    for method in &m.methods {
                        let mangled = format!("{}::{}", m.name, method.name);
                        self.register_method_def(&m.name, &mangled, method, checker);
                    }
                    for ob in &m.on_blocks {
                        for method in &ob.methods {
                            let mangled = format!("{}::{}::{}", m.name, ob.state_name, method.name);
                            self.register_method_def(&m.name, &mangled, method, checker);
                        }
                    }
                }
                Item::Impl(imp) => {
                    for method in &imp.methods {
                        let mangled = format!("{}::{}", imp.target, method.name);
                        self.register_method_def(&imp.target, &mangled, method, checker);
                    }
                    for ob in &imp.on_blocks {
                        for method in &ob.methods {
                            let mangled =
                                format!("{}::{}::{}", imp.target, ob.state_name, method.name);
                            self.register_method_def(&imp.target, &mangled, method, checker);
                        }
                    }
                }
                Item::Static(st) => {
                    if let Some(&(gid, ref gty, is_mut)) = checker.global_ids.get(&st.name) {
                        let ty_str = format_ir_type(&checker.program, gty);
                        let vol_kw = if st.is_volatile { "volatile " } else { "" };
                        let mut_kw = if is_mut { "mut " } else { "" };
                        if let Some(def_id) = self.add_def(
                            st.name.clone(),
                            st.name.clone(),
                            DefKind::Static,
                            ty_str.clone(),
                            format!("static {vol_kw}{mut_kw}{}: {ty_str}", st.name),
                            None,
                            st.span,
                        ) {
                            self.global_defs.insert(gid, def_id);
                        }
                    }
                }
                Item::Const(c) => {
                    if let Some(cty) = checker.const_decl_types.get(&c.name) {
                        let ty_str = format_ir_type(&checker.program, cty);
                        let val_detail = checker.consts.get(&c.name).map(|(_, v)| format!("= {v}"));
                        if let Some(def_id) = self.add_def(
                            c.name.clone(),
                            c.name.clone(),
                            DefKind::Const,
                            ty_str.clone(),
                            format!("const {}: {ty_str}", c.name),
                            val_detail,
                            c.span,
                        ) {
                            self.const_defs.insert(c.name.clone(), def_id);
                        }
                    }
                }
                Item::Fn(f) => {
                    self.register_fn_def(&f.name, &f.name, DefKind::Function, None, f, checker);
                }
                Item::ExternAsm(blk) => {
                    for ef in &blk.fns {
                        if let Some(sig) = checker.fn_sigs.get(&ef.name) {
                            let params = ef
                                .params
                                .iter()
                                .zip(sig.params.iter())
                                .map(|(p, t)| {
                                    format!(
                                        "{}: {} in {}",
                                        p.name,
                                        format_ir_type(&checker.program, t),
                                        p.reg
                                    )
                                })
                                .collect::<Vec<_>>()
                                .join(", ");
                            let ret = ef
                                .ret
                                .as_ref()
                                .map(|(_, reg)| {
                                    format!(
                                        " -> {} in {reg}",
                                        format_ir_type(&checker.program, &sig.ret_ty)
                                    )
                                })
                                .unwrap_or_default();
                            let sig_str = format!("extern \"asm\" fn {}({params}){ret}", ef.name);
                            if let Some(def_id) = self.add_def(
                                ef.name.clone(),
                                ef.name.clone(),
                                DefKind::ExternFn,
                                format_ir_type(&checker.program, &sig.ret_ty),
                                sig_str,
                                None,
                                ef.span,
                            ) {
                                self.extern_defs.insert(sig.id, def_id);
                            }
                        }
                    }
                    for es in &blk.statics {
                        if let Some(&(gid, ref gty, _)) = checker.global_ids.get(&es.name) {
                            let ty_str = format_ir_type(&checker.program, gty);
                            if let Some(def_id) = self.add_def(
                                es.name.clone(),
                                es.name.clone(),
                                DefKind::Static,
                                ty_str.clone(),
                                format!("extern \"asm\" static {}: {ty_str}", es.name),
                                None,
                                es.span,
                            ) {
                                self.global_defs.insert(gid, def_id);
                            }
                        }
                    }
                }
                Item::Target(_) | Item::Include { .. } | Item::Mod { .. } | Item::Use(_) => {}
            }
        }
    }

    fn collect_machine_state_defs(
        &mut self,
        mid: u32,
        mname: &str,
        st: &StateDecl,
        checker: &Checker,
    ) {
        let Some(mdef) = checker.program.machines.get(mid as usize) else {
            return;
        };
        let state_info = mdef.states.iter().find(|s| s.name == st.name);
        if let Some(sinfo) = state_info {
            let sid = sinfo.id;
            if let Some(def_id) = self.add_def(
                st.name.clone(),
                format!("{mname}::{}", st.name),
                DefKind::MachineState,
                mname.to_string(),
                format!("state {} (in machine {mname})", st.name),
                None,
                st.span,
            ) {
                self.machine_state_defs.insert((mid, sid), def_id);
            }
            for (fname, _, fspan) in &st.fields {
                if let Some((_, fty, _)) = sinfo.fields.iter().find(|(n, _, _)| n == fname) {
                    let fty_str = format_ir_type(&checker.program, fty);
                    let fdef = self.add_def(
                        fname.clone(),
                        format!("{mname}::{}::{fname}", st.name),
                        DefKind::Field,
                        fty_str.clone(),
                        format!("{fname}: {fty_str}"),
                        Some(format!("State field of `{}::{}`", mname, st.name)),
                        *fspan,
                    );
                    if let Some(fid) = fdef {
                        self.machine_state_field_defs
                            .insert((mid, sid, fname.clone()), fid);
                    }
                    self.push_member(
                        mname,
                        MemberInfo {
                            name: fname.clone(),
                            kind: MemberKind::Field,
                            detail: format!("{fty_str} (state {})", st.name),
                            doc: Some(format!("State field of `{}::{}`", mname, st.name)),
                            def_id: fdef,
                        },
                    );
                }
            }
            for sf in &st.fns {
                let mangled = format!("{mname}::{}::{}", st.name, sf.name);
                self.register_fn_def(&sf.name, &mangled, DefKind::Function, None, sf, checker);
            }
            for sstat in &st.statics {
                if let Some(&(gid, ref gty, is_mut)) =
                    checker.state_globals.get(&(mid, sid, sstat.name.clone()))
                {
                    let ty_str = format_ir_type(&checker.program, gty);
                    let mut_kw = if is_mut { "mut " } else { "" };
                    if let Some(def_id) = self.add_def(
                        sstat.name.clone(),
                        format!("{mname}::{}::{}", st.name, sstat.name),
                        DefKind::Static,
                        ty_str.clone(),
                        format!("static {mut_kw}{}: {ty_str}", sstat.name),
                        Some(format!("State static of `{}::{}`", mname, st.name)),
                        sstat.span,
                    ) {
                        self.global_defs.insert(gid, def_id);
                    }
                }
            }
        }
        for child in &st.children {
            self.collect_machine_state_defs(mid, mname, child, checker);
        }
    }

    fn register_method_def(
        &mut self,
        owner: &str,
        mangled: &str,
        method: &FnDecl,
        checker: &Checker,
    ) {
        let def_id = self.register_fn_def(
            &method.name,
            mangled,
            DefKind::Method,
            Some(format!("Method on `{owner}`")),
            method,
            checker,
        );
        if let Some(did) = def_id
            && let Some(info) = self.def(did).cloned()
        {
            self.push_member(
                owner,
                MemberInfo {
                    name: method.name.clone(),
                    kind: MemberKind::Method,
                    detail: info.signature,
                    doc: info.detail,
                    def_id: Some(did),
                },
            );
        }
    }

    fn register_fn_def(
        &mut self,
        short_name: &str,
        sig_key: &str,
        kind: DefKind,
        detail: Option<String>,
        f: &FnDecl,
        checker: &Checker,
    ) -> Option<DefId> {
        let sig = checker.fn_sigs.get(sig_key)?;
        let params = f
            .params
            .iter()
            .zip(sig.params.iter())
            .map(|(p, t)| format!("{}: {}", p.name, format_ir_type(&checker.program, t)))
            .collect::<Vec<_>>()
            .join(", ");
        let ret = if sig.ret_ty == IrType::Unit {
            String::new()
        } else {
            format!(" -> {}", format_ir_type(&checker.program, &sig.ret_ty))
        };
        let pub_kw = if f.is_pub { "pub " } else { "" };
        let unsafe_kw = if f.is_unsafe { "unsafe " } else { "" };
        let sig_str = format!("{pub_kw}{unsafe_kw}fn {short_name}({params}){ret}");
        let def_id = self.add_def(
            short_name.to_string(),
            sig_key.to_string(),
            kind,
            format_ir_type(&checker.program, &sig.ret_ty),
            sig_str,
            detail,
            f.span,
        )?;
        if sig.is_extern {
            self.extern_defs.insert(sig.id, def_id);
        } else {
            self.fn_defs.insert(sig.id, def_id);
        }
        Some(def_id)
    }

    /// Refine declaration `name_span`s and member/path reference spans to exact identifier token
    /// spans using `source_map`'s raw source texts, and deduplicate references.
    pub fn refine_spans(&mut self, source_map: &SourceMap) {
        // 1. Refine each definition's `name_span` and recover exact unmangled source names.
        for def in &mut self.defs {
            let Some(sf) = source_map.get(def.decl_span.file_id) else {
                continue;
            };
            if let Some((exact_span, src_name)) =
                find_decl_ident_span(&sf.src, def.decl_span, def.kind)
            {
                def.name_span = exact_span;
                if def.name != src_name {
                    if def.name.starts_with(&format!("{src_name}__")) {
                        def.is_monomorphized = true;
                    }
                    def.name = src_name;
                }
            }
        }

        // 2. Refine every reference span according to its `RefSpanKind`.
        // Drop any non-exact reference whose target token could not be isolated (e.g.
        // struct-literal shorthand `Point { x }` has no separate `x:` field label token).
        let defs = &self.defs;
        self.refs.retain_mut(|r| {
            let Some(def) = defs.get(r.target.0 as usize) else {
                return false;
            };
            match r.span_kind {
                RefSpanKind::Exact => true,
                RefSpanKind::Decl => {
                    r.span = def.name_span;
                    true
                }
                RefSpanKind::MemberTail => {
                    let Some(sf) = source_map.get(r.span.file_id) else {
                        return false;
                    };
                    let Some(tok_span) = find_member_tail_ident(&sf.src, r.span, &def.name) else {
                        return false;
                    };
                    r.span = tok_span;
                    true
                }
                RefSpanKind::StructLitName => {
                    let Some(sf) = source_map.get(r.span.file_id) else {
                        return false;
                    };
                    let Some(tok_span) = find_struct_lit_name_ident(&sf.src, r.span, &def.name)
                    else {
                        return false;
                    };
                    r.span = tok_span;
                    true
                }
                RefSpanKind::StructLitField => {
                    let Some(sf) = source_map.get(r.span.file_id) else {
                        return false;
                    };
                    let Some(tok_span) = find_struct_lit_field_ident(&sf.src, r.span, &def.name)
                    else {
                        return false;
                    };
                    r.span = tok_span;
                    true
                }
                RefSpanKind::PathHead => {
                    let Some(sf) = source_map.get(r.span.file_id) else {
                        return false;
                    };
                    let Some(tok_span) = find_path_ident(&sf.src, r.span, true) else {
                        return false;
                    };
                    r.span = tok_span;
                    true
                }
                RefSpanKind::PathTail => {
                    let Some(sf) = source_map.get(r.span.file_id) else {
                        return false;
                    };
                    let Some(tok_span) = find_path_ident(&sf.src, r.span, false) else {
                        return false;
                    };
                    r.span = tok_span;
                    true
                }
            }
        });

        // 3. Deduplicate refs by `(span, target)`, keeping `is_decl = true` if both exist.
        let mut seen: HashMap<(Span, DefId), usize> = HashMap::new();
        let mut deduped: Vec<ResolvedRef> = Vec::with_capacity(self.refs.len());
        for r in self.refs.drain(..) {
            if let Some(&idx) = seen.get(&(r.span, r.target)) {
                if r.is_decl {
                    deduped[idx].is_decl = true;
                }
            } else {
                seen.insert((r.span, r.target), deduped.len());
                deduped.push(r);
            }
        }
        self.refs = deduped;
    }
}

// -----------------------------------------------------------------------------
// Exact identifier token extraction helpers (lexer-driven, comment/string safe)
// -----------------------------------------------------------------------------

fn lex_slice(src: &str, span: Span) -> Option<(u32, Vec<Token>)> {
    let start = (span.start as usize).min(src.len());
    let end = (span.end as usize).min(src.len());
    if start >= end || !src.is_char_boundary(start) || !src.is_char_boundary(end) {
        return None;
    }
    let slice = &src[start..end];
    let toks = Lexer::new(span.file_id, slice).tokenize().ok()?;
    Some((start as u32, toks))
}

fn shift_span(base: u32, sp: Span) -> Span {
    Span::new(sp.file_id, base + sp.start, base + sp.end)
}

fn skip_leading_attrs(toks: &[Token], mut idx: usize) -> usize {
    while idx < toks.len() && toks[idx].kind == TokenKind::Hash {
        idx += 1;
        if idx < toks.len() && toks[idx].kind == TokenKind::LBracket {
            let mut depth = 0usize;
            while idx < toks.len() {
                match toks[idx].kind {
                    TokenKind::LBracket => depth += 1,
                    TokenKind::RBracket => {
                        depth = depth.saturating_sub(1);
                        idx += 1;
                        if depth == 0 {
                            break;
                        }
                        continue;
                    }
                    _ => {}
                }
                idx += 1;
            }
        }
    }
    idx
}

fn find_decl_ident_span(src: &str, decl_span: Span, kind: DefKind) -> Option<(Span, String)> {
    let (base, toks) = lex_slice(src, decl_span)?;
    let start_idx = skip_leading_attrs(&toks, 0);

    let after_kw = |kw: TokenKind| -> Option<(Span, String)> {
        let mut i = start_idx;
        while i < toks.len() {
            if toks[i].kind == kw {
                let mut j = i + 1;
                while j < toks.len() {
                    match &toks[j].kind {
                        TokenKind::Mut => j += 1,
                        TokenKind::Ident(s) if kw == TokenKind::Static && s == "volatile" => j += 1,
                        TokenKind::Ident(s) => {
                            return Some((shift_span(base, toks[j].span), s.clone()));
                        }
                        _ => return None,
                    }
                }
                return None;
            }
            i += 1;
        }
        None
    };

    match kind {
        DefKind::Function | DefKind::Method | DefKind::ExternFn => after_kw(TokenKind::Fn),
        DefKind::Struct => after_kw(TokenKind::Struct),
        DefKind::Enum => after_kw(TokenKind::Enum),
        DefKind::TypeAlias => after_kw(TokenKind::Type),
        DefKind::Machine => after_kw(TokenKind::Machine),
        DefKind::MachineState => after_kw(TokenKind::State),
        DefKind::Static => after_kw(TokenKind::Static),
        DefKind::Const => after_kw(TokenKind::Const),
        DefKind::Local { .. } => after_kw(TokenKind::Let).or_else(|| after_kw(TokenKind::For)),
        DefKind::Param | DefKind::Field | DefKind::EnumVariant => {
            for tok in &toks[start_idx..] {
                match &tok.kind {
                    TokenKind::Pub | TokenKind::Mut | TokenKind::Amp => continue,
                    TokenKind::Ident(s) => {
                        return Some((shift_span(base, tok.span), s.clone()));
                    }
                    TokenKind::SelfLower => {
                        return Some((shift_span(base, tok.span), "self".to_string()));
                    }
                    _ => break,
                }
            }
            None
        }
    }
}

fn find_member_tail_ident(src: &str, tail_span: Span, expected: &str) -> Option<Span> {
    let (base, toks) = lex_slice(src, tail_span)?;
    for w in toks.windows(2) {
        if w[0].kind == TokenKind::Dot
            && let TokenKind::Ident(ref name) = w[1].kind
            && (name == expected || expected.is_empty())
        {
            return Some(shift_span(base, w[1].span));
        }
    }
    // Fallback: first ident right after `.`
    for w in toks.windows(2) {
        if w[0].kind == TokenKind::Dot
            && let TokenKind::Ident(_) = w[1].kind
        {
            return Some(shift_span(base, w[1].span));
        }
    }
    None
}

fn find_struct_lit_name_ident(src: &str, lit_span: Span, expected: &str) -> Option<Span> {
    let (base, toks) = lex_slice(src, lit_span)?;
    let mut last_ident: Option<Span> = None;
    for tok in &toks {
        match &tok.kind {
            TokenKind::LBrace => break,
            TokenKind::Ident(name) => {
                if name == expected {
                    return Some(shift_span(base, tok.span));
                }
                last_ident = Some(shift_span(base, tok.span));
            }
            _ => {}
        }
    }
    last_ident
}

fn find_struct_lit_field_ident(src: &str, prefix_span: Span, expected: &str) -> Option<Span> {
    let (base, toks) = lex_slice(src, prefix_span)?;
    // Walk backwards to locate the `Ident(expected) Colon` pair immediately preceding the field value.
    for w in toks.windows(2).rev() {
        if let TokenKind::Ident(ref name) = w[0].kind
            && w[1].kind == TokenKind::Colon
            && name == expected
        {
            return Some(shift_span(base, w[0].span));
        }
    }
    None
}

fn find_path_ident(src: &str, path_span: Span, head: bool) -> Option<Span> {
    let (base, toks) = lex_slice(src, path_span)?;
    for (i, tok) in toks.iter().enumerate() {
        if tok.kind == TokenKind::ColonColon {
            if head && i > 0 {
                if let TokenKind::Ident(_) | TokenKind::SelfUpper = toks[i - 1].kind {
                    return Some(shift_span(base, toks[i - 1].span));
                }
            } else if !head && i + 1 < toks.len() && matches!(toks[i + 1].kind, TokenKind::Ident(_))
            {
                return Some(shift_span(base, toks[i + 1].span));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze_files_with_overrides;
    use std::path::{Path, PathBuf};

    fn analyze_single(src: &str) -> crate::AnalyzedProject {
        let path = PathBuf::from("/tmp/aun_semantic_unit_test.aun");
        let mut overrides = HashMap::new();
        overrides.insert(path.clone(), src.to_string());
        analyze_files_with_overrides(&[Path::new(&path)], &overrides, true)
    }

    #[test]
    fn semantic_model_separates_local_from_struct_field_and_shadowing() {
        let src = "\
struct Point {
    x: u8,
    y: u8,
}

fn demo(x: u8) -> u8 {
    let mut s = Point { x: x, y: 2u8 };
    let a = s.x +% x;
    let x = a +% 1u8;
    s.x = x;
    x
}
";
        let proj = analyze_single(src);
        assert!(
            proj.diagnostics.is_empty(),
            "unexpected diagnostics: {:?}",
            proj.diagnostics
        );
        let sem = &proj.semantic;

        // 1. Parameter `x` in `fn demo(x: u8)`
        let param_x_off = src.find("demo(x").unwrap() + 5;
        let param_def = sem.def_at(0, param_x_off).expect("param x def");
        assert_eq!(param_def.kind, DefKind::Param);
        assert_eq!(param_def.name, "x");
        assert_eq!(param_def.ty, "u8");

        // Parameter `x` references: decl `x: u8`, value `x` in `Point { x: x }`, and `+ % x`.
        // Must NOT include field `x` in `struct Point`, field label `x:`, `s.x`, or shadowed `let x`.
        let param_refs = sem.references_of(param_def.id, true);
        let param_texts: Vec<&str> = param_refs
            .iter()
            .map(|sp| &src[sp.start as usize..sp.end as usize])
            .collect();
        assert_eq!(param_texts, vec!["x", "x", "x"]);
        assert_eq!(param_refs.len(), 3, "param_refs: {param_refs:?}");

        // 2. Shadowed local `let x = a +% 1u8;`
        let shadow_x_off = src.find("let x = a").unwrap() + 4;
        let shadow_def = sem.def_at(0, shadow_x_off).expect("shadowed local x def");
        assert_eq!(shadow_def.kind, DefKind::Local { mutable: false });
        assert_ne!(shadow_def.id, param_def.id);
        let shadow_refs = sem.references_of(shadow_def.id, true);
        // Decl `let x`, RHS `= x`, and tail return `x`.
        assert_eq!(shadow_refs.len(), 3, "shadow_refs: {shadow_refs:?}");

        // 3. Field `Point.x`
        let field_x_off = src.find("x: u8").unwrap();
        let field_def = sem.def_at(0, field_x_off).expect("field x def");
        assert_eq!(field_def.kind, DefKind::Field);
        assert_ne!(field_def.id, param_def.id);
        assert_ne!(field_def.id, shadow_def.id);
        let field_refs = sem.references_of(field_def.id, true);
        // Decl `x: u8`, struct literal `x: x`, read `s.x`, write `s.x = x`.
        assert_eq!(field_refs.len(), 4, "field_refs: {field_refs:?}");
        for sp in &field_refs {
            assert_eq!(&src[sp.start as usize..sp.end as usize], "x");
        }

        // 4. Compiler-inferred `let` types (no explicit `: Type` in source).
        let let_a_off = src.find("let a =").unwrap();
        let has_a_inferred = sem
            .let_inferred_types
            .iter()
            .any(|(sp, ty)| sp.file_id == 0 && (sp.start as usize) == let_a_off && ty == "u8");
        assert!(
            has_a_inferred,
            "expected inferred `u8` for `let a`, got: {:?}",
            sem.let_inferred_types
        );
        let let_s_off = src.find("let mut s =").unwrap();
        let has_s_inferred = sem
            .let_inferred_types
            .iter()
            .any(|(sp, ty)| sp.file_id == 0 && (sp.start as usize) == let_s_off && ty == "Point");
        assert!(
            has_s_inferred,
            "expected inferred `Point` for `let mut s`, got: {:?}",
            sem.let_inferred_types
        );

        // 5. Type member table for `Point` (peeling `&mut Point` too).
        let members = sem.members_of("&mut Point");
        let member_names: Vec<&str> = members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(member_names, vec!["x", "y"]);
    }

    #[test]
    fn semantic_model_is_returned_on_sibling_type_error_and_recovered_parse_error() {
        // Case A: sibling function has a type error, good function still gets full semantics.
        let src_type_err = "\
struct Item {
    val: u16,
}

fn broken() {
    let bad: u8 = 1u16;
}

fn good(it: &Item) -> u16 {
    let v = it.val;
    v
}
";
        let proj = analyze_single(src_type_err);
        assert!(proj.program.is_none());
        assert!(!proj.diagnostics.is_empty());
        let it_val_off = src_type_err.find("it.val").unwrap() + 3;
        let fdef = proj
            .semantic
            .def_at(0, it_val_off)
            .expect("field ref resolved despite sibling type error");
        assert_eq!(fdef.kind, DefKind::Field);
        assert_eq!(fdef.ty, "u16");

        // Case B: mid-edit syntax error (`p.`) recovers AST and still populates `SemanticModel`.
        let src_parse_err = "\
struct Point {
    x: u8,
    y: u8,
}

pub fn main() -> u8 {
    let p = Point { x: 1u8, y: 2u8 };
    p.
}
";
        let proj2 = analyze_single(src_parse_err);
        assert!(proj2.program.is_none());
        assert!(!proj2.diagnostics.is_empty());
        assert!(
            !proj2.semantic.is_empty(),
            "expected recovered SemanticModel despite syntax error"
        );
        let p_dot_off = src_parse_err.find("p.").unwrap();
        assert_eq!(
            proj2.semantic.local_type_in_scope(0, p_dot_off, "p"),
            Some("Point")
        );
        let members = proj2.semantic.members_of("Point");
        assert_eq!(members.len(), 2);
    }
}
