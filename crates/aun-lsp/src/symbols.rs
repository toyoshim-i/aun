//! AST-based symbol indexing for Document Symbols (Outline), Go to Definition,
//! and Hover documentation (both user-defined items and built-in types/intrinsics).

use crate::position::{path_to_uri, span_to_range};
use aun_front::{SourceMap, ast};
use aun_ir::Span;
use lsp_types::{
    DocumentSymbol, Hover, HoverContents, Location, MarkupContent, MarkupKind, Range, SymbolKind,
    Uri,
};
use std::collections::HashMap;
use std::path::Path;

/// A single indexed declaration in the workspace.
#[derive(Debug, Clone)]
pub struct SymbolEntry {
    pub name: String,
    pub qualified_name: String,
    pub kind: SymbolKind,
    pub signature: String,
    pub detail: Option<String>,
    pub span: Span,
}

/// Workspace-wide symbol table built from parsed AST files.
#[derive(Debug, Default, Clone)]
pub struct SymbolIndex {
    pub entries: Vec<SymbolEntry>,
    by_name: HashMap<String, Vec<usize>>,
}

impl SymbolIndex {
    pub fn build(files: &[ast::File]) -> Self {
        let mut idx = Self::default();
        for file in files {
            idx.collect_items(&file.items, "");
        }
        idx
    }

    fn push(&mut self, entry: SymbolEntry) {
        let pos = self.entries.len();
        self.by_name
            .entry(entry.name.clone())
            .or_default()
            .push(pos);
        if entry.qualified_name != entry.name {
            self.by_name
                .entry(entry.qualified_name.clone())
                .or_default()
                .push(pos);
        }
        self.entries.push(entry);
    }

    fn collect_items(&mut self, items: &[ast::Item], prefix: &str) {
        for item in items {
            match item {
                ast::Item::Fn(f) => {
                    let q = qualify(prefix, &f.name);
                    self.push(SymbolEntry {
                        name: f.name.clone(),
                        qualified_name: q,
                        kind: SymbolKind::FUNCTION,
                        signature: format_fn_sig(f),
                        detail: format_attrs(&f.attrs),
                        span: f.span,
                    });
                }
                ast::Item::Struct(s) => {
                    let q = qualify(prefix, &s.name);
                    let fields_md = s
                        .fields
                        .iter()
                        .map(|(n, ty, _, _)| format!("    {n}: {},", format_type(ty)))
                        .collect::<Vec<_>>()
                        .join("\n");
                    let g = format_generics(&s.generics);
                    let sig = if fields_md.is_empty() {
                        format!("struct {}{g} {{}}", s.name)
                    } else {
                        format!("struct {}{g} {{\n{}\n}}", s.name, fields_md)
                    };
                    self.push(SymbolEntry {
                        name: s.name.clone(),
                        qualified_name: q.clone(),
                        kind: SymbolKind::STRUCT,
                        signature: sig,
                        detail: format_attrs(&s.attrs),
                        span: s.span,
                    });
                    for (fname, fty, _, fspan) in &s.fields {
                        self.push(SymbolEntry {
                            name: fname.clone(),
                            qualified_name: format!("{q}.{fname}"),
                            kind: SymbolKind::FIELD,
                            signature: format!("{fname}: {}", format_type(fty)),
                            detail: Some(format!("Field of `struct {}`", s.name)),
                            span: *fspan,
                        });
                    }
                }
                ast::Item::Enum(e) => {
                    let q = qualify(prefix, &e.name);
                    let variants = e
                        .variants
                        .iter()
                        .map(|(v, disc, _)| match disc {
                            Some(d) => format!("    {v} = {d},"),
                            None => format!("    {v},"),
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    let sig = format!("enum {} {{\n{}\n}}", e.name, variants);
                    self.push(SymbolEntry {
                        name: e.name.clone(),
                        qualified_name: q.clone(),
                        kind: SymbolKind::ENUM,
                        signature: sig,
                        detail: format_attrs(&e.attrs),
                        span: e.span,
                    });
                    for (vname, disc, vspan) in &e.variants {
                        let vsig = match disc {
                            Some(d) => format!("{}::{vname} = {d}", e.name),
                            None => format!("{}::{vname}", e.name),
                        };
                        self.push(SymbolEntry {
                            name: vname.clone(),
                            qualified_name: format!("{q}::{vname}"),
                            kind: SymbolKind::ENUM_MEMBER,
                            signature: vsig,
                            detail: Some(format!("Variant of `enum {}`", e.name)),
                            span: *vspan,
                        });
                    }
                }
                ast::Item::TypeAlias(t) => {
                    let q = qualify(prefix, &t.name);
                    let g = format_generics(&t.generics);
                    self.push(SymbolEntry {
                        name: t.name.clone(),
                        qualified_name: q,
                        kind: SymbolKind::TYPE_PARAMETER,
                        signature: format!("type {}{g} = {};", t.name, format_type(&t.ty)),
                        detail: format_attrs(&t.attrs),
                        span: t.span,
                    });
                }
                ast::Item::Impl(im) => {
                    let impl_prefix = qualify(prefix, &im.target);
                    for m in &im.methods {
                        self.push(SymbolEntry {
                            name: m.name.clone(),
                            qualified_name: format!("{impl_prefix}::{}", m.name),
                            kind: SymbolKind::METHOD,
                            signature: format_fn_sig(m),
                            detail: Some(format!("Method on `{}`", im.target)),
                            span: m.span,
                        });
                    }
                }
                ast::Item::Machine(m) => {
                    let q = qualify(prefix, &m.name);
                    let state_names: Vec<&str> = m.states.iter().map(|s| s.name.as_str()).collect();
                    let detail = Some(format!("States: {}", state_names.join(", ")));
                    self.push(SymbolEntry {
                        name: m.name.clone(),
                        qualified_name: q.clone(),
                        kind: SymbolKind::CLASS,
                        signature: format!("machine {}", m.name),
                        detail,
                        span: m.span,
                    });
                    for st in &m.states {
                        self.collect_state(st, &q);
                    }
                    for meth in &m.methods {
                        self.push(SymbolEntry {
                            name: meth.name.clone(),
                            qualified_name: format!("{q}::{}", meth.name),
                            kind: SymbolKind::METHOD,
                            signature: format_fn_sig(meth),
                            detail: Some(format!("Method of `machine {}`", m.name)),
                            span: meth.span,
                        });
                    }
                    for on_blk in &m.on_blocks {
                        for meth in &on_blk.methods {
                            self.push(SymbolEntry {
                                name: meth.name.clone(),
                                qualified_name: format!(
                                    "{q}::{}::{}",
                                    on_blk.state_name, meth.name
                                ),
                                kind: SymbolKind::METHOD,
                                signature: format_fn_sig(meth),
                                detail: Some(format!(
                                    "State handler on `{}::{}`",
                                    m.name, on_blk.state_name
                                )),
                                span: meth.span,
                            });
                        }
                    }
                }
                ast::Item::Target(t) => {
                    let arch = match &t.variant {
                        Some(v) => format!("{}({v})", t.arch),
                        None => t.arch.clone(),
                    };
                    self.push(SymbolEntry {
                        name: t.name.clone(),
                        qualified_name: t.name.clone(),
                        kind: SymbolKind::MODULE,
                        signature: format!("target {} : {arch}", t.name),
                        detail: Some(format!(
                            "{} memory space(s), {} bank group(s)",
                            t.spaces.len(),
                            t.bank_groups.len()
                        )),
                        span: t.span,
                    });
                    for (sname, kind, start, end, sspan) in &t.spaces {
                        let k = kind.as_deref().unwrap_or("space");
                        self.push(SymbolEntry {
                            name: sname.clone(),
                            qualified_name: format!("{}::{sname}", t.name),
                            kind: SymbolKind::NAMESPACE,
                            signature: format!("space {sname}: {k} = 0x{start:04X}..=0x{end:04X}"),
                            detail: Some(format!("Memory space of target `{}`", t.name)),
                            span: *sspan,
                        });
                    }
                }
                ast::Item::Static(s) => {
                    let q = qualify(prefix, &s.name);
                    let mut_kw = if s.is_mut { "mut " } else { "" };
                    let vol_kw = if s.is_volatile { "volatile " } else { "" };
                    let space = s
                        .attrs
                        .iter()
                        .find(|a| a.name == "space")
                        .and_then(|a| a.args.first())
                        .map(|sp| format!(" #[space({sp})]"))
                        .unwrap_or_default();
                    self.push(SymbolEntry {
                        name: s.name.clone(),
                        qualified_name: q,
                        kind: SymbolKind::VARIABLE,
                        signature: format!(
                            "static {vol_kw}{mut_kw}{}: {}{space}",
                            s.name,
                            format_type(&s.ty)
                        ),
                        detail: format_attrs(&s.attrs),
                        span: s.span,
                    });
                }
                ast::Item::Const(c) => {
                    let q = qualify(prefix, &c.name);
                    self.push(SymbolEntry {
                        name: c.name.clone(),
                        qualified_name: q,
                        kind: SymbolKind::CONSTANT,
                        signature: format!("const {}: {}", c.name, format_type(&c.ty)),
                        detail: format_attrs(&c.attrs),
                        span: c.span,
                    });
                }
                ast::Item::ExternAsm(blk) => {
                    for ef in &blk.fns {
                        let params = ef
                            .params
                            .iter()
                            .map(|p| format!("{}: {} in {}", p.name, format_type(&p.ty), p.reg))
                            .collect::<Vec<_>>()
                            .join(", ");
                        let ret = ef
                            .ret
                            .as_ref()
                            .map(|(ty, reg)| format!(" -> {} in {reg}", format_type(ty)))
                            .unwrap_or_default();
                        self.push(SymbolEntry {
                            name: ef.name.clone(),
                            qualified_name: qualify(prefix, &ef.name),
                            kind: SymbolKind::FUNCTION,
                            signature: format!("extern \"asm\" fn {}({params}){ret}", ef.name),
                            detail: format_attrs(&ef.attrs),
                            span: ef.span,
                        });
                    }
                    for es in &blk.statics {
                        self.push(SymbolEntry {
                            name: es.name.clone(),
                            qualified_name: qualify(prefix, &es.name),
                            kind: SymbolKind::VARIABLE,
                            signature: format!(
                                "extern \"asm\" static {}: {}",
                                es.name,
                                format_type(&es.ty)
                            ),
                            detail: None,
                            span: es.span,
                        });
                    }
                }
                ast::Item::Mod {
                    name,
                    items: Some(inner),
                    span,
                    ..
                } => {
                    let q = qualify(prefix, name);
                    self.push(SymbolEntry {
                        name: name.clone(),
                        qualified_name: q.clone(),
                        kind: SymbolKind::MODULE,
                        signature: format!("mod {name}"),
                        detail: None,
                        span: *span,
                    });
                    self.collect_items(inner, &q);
                }
                ast::Item::Mod {
                    name,
                    items: None,
                    span,
                    ..
                } => {
                    let q = qualify(prefix, name);
                    self.push(SymbolEntry {
                        name: name.clone(),
                        qualified_name: q,
                        kind: SymbolKind::MODULE,
                        signature: format!("mod {name};"),
                        detail: None,
                        span: *span,
                    });
                }
                ast::Item::Include { .. } | ast::Item::Use(_) => {}
            }
        }
    }

    fn collect_state(&mut self, st: &ast::StateDecl, machine_prefix: &str) {
        let q = format!("{machine_prefix}::{}", st.name);
        self.push(SymbolEntry {
            name: st.name.clone(),
            qualified_name: q.clone(),
            kind: SymbolKind::ENUM_MEMBER,
            signature: format!("state {}", st.name),
            detail: Some(format!("State in `{machine_prefix}`")),
            span: st.span,
        });
        for child in &st.children {
            self.collect_state(child, &q);
        }
    }

    /// Look up matching definition locations for an identifier.
    pub fn definitions(
        &self,
        ident: &str,
        source_map: &SourceMap,
        fallback_uri: &Uri,
    ) -> Vec<Location> {
        let Some(indices) = self.by_name.get(ident) else {
            return Vec::new();
        };
        let mut locs = Vec::new();
        for &i in indices {
            let entry = &self.entries[i];
            if let Some(sf) = source_map.get(entry.span.file_id) {
                let uri = path_to_uri(Path::new(&sf.path)).unwrap_or_else(|| fallback_uri.clone());
                let range = span_to_range(&sf.src, entry.span);
                locs.push(Location::new(uri, range));
            }
        }
        locs
    }

    /// Build a Hover card for an identifier (user symbol or built-in type/intrinsic).
    pub fn hover(&self, ident: &str) -> Option<Hover> {
        if let Some(indices) = self.by_name.get(ident)
            && let Some(&first) = indices.first()
        {
            let entry = &self.entries[first];
            let mut md = format!("```aun\n{}\n```", entry.signature);
            if let Some(detail) = &entry.detail
                && !detail.is_empty()
            {
                md.push_str("\n\n");
                md.push_str(detail);
            }
            return Some(Hover {
                contents: HoverContents::Markup(MarkupContent {
                    kind: MarkupKind::Markdown,
                    value: md,
                }),
                range: None,
            });
        }

        if let Some(doc) = builtin_hover_doc(ident) {
            return Some(Hover {
                contents: HoverContents::Markup(MarkupContent {
                    kind: MarkupKind::Markdown,
                    value: doc.to_string(),
                }),
                range: None,
            });
        }

        None
    }
}

/// Build hierarchical `DocumentSymbol` outline for a single `file_id`.
pub fn document_symbols_for_file(
    files: &[ast::File],
    file_id: u16,
    src: &str,
) -> Vec<DocumentSymbol> {
    let mut out = Vec::new();
    for file in files {
        collect_doc_symbols(&file.items, file_id, src, &mut out);
    }
    out
}

#[allow(deprecated)] // DocumentSymbol::deprecated field is deprecated in lsp-types
fn make_symbol(
    name: String,
    detail: Option<String>,
    kind: SymbolKind,
    range: Range,
    children: Option<Vec<DocumentSymbol>>,
) -> DocumentSymbol {
    DocumentSymbol {
        name,
        detail,
        kind,
        tags: None,
        deprecated: None,
        range,
        selection_range: range,
        children,
    }
}

fn collect_doc_symbols(
    items: &[ast::Item],
    file_id: u16,
    src: &str,
    out: &mut Vec<DocumentSymbol>,
) {
    for item in items {
        match item {
            ast::Item::Fn(f) if f.span.file_id == file_id => {
                let r = span_to_range(src, f.span);
                out.push(make_symbol(
                    f.name.clone(),
                    Some(format_fn_sig(f)),
                    SymbolKind::FUNCTION,
                    r,
                    None,
                ));
            }
            ast::Item::Struct(s) if s.span.file_id == file_id => {
                let r = span_to_range(src, s.span);
                let children: Vec<DocumentSymbol> = s
                    .fields
                    .iter()
                    .filter(|(_, _, _, fsp)| fsp.file_id == file_id)
                    .map(|(n, ty, _, fsp)| {
                        make_symbol(
                            n.clone(),
                            Some(format_type(ty)),
                            SymbolKind::FIELD,
                            span_to_range(src, *fsp),
                            None,
                        )
                    })
                    .collect();
                out.push(make_symbol(
                    s.name.clone(),
                    None,
                    SymbolKind::STRUCT,
                    r,
                    (!children.is_empty()).then_some(children),
                ));
            }
            ast::Item::Enum(e) if e.span.file_id == file_id => {
                let r = span_to_range(src, e.span);
                let children: Vec<DocumentSymbol> = e
                    .variants
                    .iter()
                    .filter(|(_, _, vsp)| vsp.file_id == file_id)
                    .map(|(n, disc, vsp)| {
                        make_symbol(
                            n.clone(),
                            disc.map(|d| format!("= {d}")),
                            SymbolKind::ENUM_MEMBER,
                            span_to_range(src, *vsp),
                            None,
                        )
                    })
                    .collect();
                out.push(make_symbol(
                    e.name.clone(),
                    None,
                    SymbolKind::ENUM,
                    r,
                    (!children.is_empty()).then_some(children),
                ));
            }
            ast::Item::TypeAlias(t) if t.span.file_id == file_id => {
                out.push(make_symbol(
                    t.name.clone(),
                    Some(format_type(&t.ty)),
                    SymbolKind::TYPE_PARAMETER,
                    span_to_range(src, t.span),
                    None,
                ));
            }
            ast::Item::Impl(im) if im.span.file_id == file_id => {
                let r = span_to_range(src, im.span);
                let children: Vec<DocumentSymbol> = im
                    .methods
                    .iter()
                    .filter(|m| m.span.file_id == file_id)
                    .map(|m| {
                        make_symbol(
                            m.name.clone(),
                            Some(format_fn_sig(m)),
                            SymbolKind::METHOD,
                            span_to_range(src, m.span),
                            None,
                        )
                    })
                    .collect();
                out.push(make_symbol(
                    format!("impl {}", im.target),
                    None,
                    SymbolKind::CLASS,
                    r,
                    (!children.is_empty()).then_some(children),
                ));
            }
            ast::Item::Machine(m) if m.span.file_id == file_id => {
                let r = span_to_range(src, m.span);
                let mut children = Vec::new();
                for st in &m.states {
                    if st.span.file_id == file_id {
                        children.push(state_doc_symbol(st, file_id, src));
                    }
                }
                for meth in &m.methods {
                    if meth.span.file_id == file_id {
                        children.push(make_symbol(
                            meth.name.clone(),
                            Some(format_fn_sig(meth)),
                            SymbolKind::METHOD,
                            span_to_range(src, meth.span),
                            None,
                        ));
                    }
                }
                for on_blk in &m.on_blocks {
                    if on_blk.span.file_id == file_id {
                        let on_children: Vec<DocumentSymbol> = on_blk
                            .methods
                            .iter()
                            .filter(|meth| meth.span.file_id == file_id)
                            .map(|meth| {
                                make_symbol(
                                    meth.name.clone(),
                                    Some(format_fn_sig(meth)),
                                    SymbolKind::METHOD,
                                    span_to_range(src, meth.span),
                                    None,
                                )
                            })
                            .collect();
                        children.push(make_symbol(
                            format!("on {}", on_blk.state_name),
                            None,
                            SymbolKind::EVENT,
                            span_to_range(src, on_blk.span),
                            (!on_children.is_empty()).then_some(on_children),
                        ));
                    }
                }
                out.push(make_symbol(
                    m.name.clone(),
                    Some("machine".to_string()),
                    SymbolKind::CLASS,
                    r,
                    (!children.is_empty()).then_some(children),
                ));
            }
            ast::Item::Target(t) if t.span.file_id == file_id => {
                let r = span_to_range(src, t.span);
                let arch = match &t.variant {
                    Some(v) => format!("{}({v})", t.arch),
                    None => t.arch.clone(),
                };
                let children: Vec<DocumentSymbol> = t
                    .spaces
                    .iter()
                    .filter(|(_, _, _, _, sp)| sp.file_id == file_id)
                    .map(|(n, _, start, end, sp)| {
                        make_symbol(
                            n.clone(),
                            Some(format!("0x{start:04X}..=0x{end:04X}")),
                            SymbolKind::NAMESPACE,
                            span_to_range(src, *sp),
                            None,
                        )
                    })
                    .collect();
                out.push(make_symbol(
                    t.name.clone(),
                    Some(arch),
                    SymbolKind::MODULE,
                    r,
                    (!children.is_empty()).then_some(children),
                ));
            }
            ast::Item::Static(s) if s.span.file_id == file_id => {
                out.push(make_symbol(
                    s.name.clone(),
                    Some(format_type(&s.ty)),
                    SymbolKind::VARIABLE,
                    span_to_range(src, s.span),
                    None,
                ));
            }
            ast::Item::Const(c) if c.span.file_id == file_id => {
                out.push(make_symbol(
                    c.name.clone(),
                    Some(format_type(&c.ty)),
                    SymbolKind::CONSTANT,
                    span_to_range(src, c.span),
                    None,
                ));
            }
            ast::Item::ExternAsm(blk) if blk.span.file_id == file_id => {
                let mut children = Vec::new();
                for ef in &blk.fns {
                    if ef.span.file_id == file_id {
                        children.push(make_symbol(
                            ef.name.clone(),
                            Some("extern \"asm\"".to_string()),
                            SymbolKind::FUNCTION,
                            span_to_range(src, ef.span),
                            None,
                        ));
                    }
                }
                for es in &blk.statics {
                    if es.span.file_id == file_id {
                        children.push(make_symbol(
                            es.name.clone(),
                            Some(format_type(&es.ty)),
                            SymbolKind::VARIABLE,
                            span_to_range(src, es.span),
                            None,
                        ));
                    }
                }
                out.push(make_symbol(
                    "extern \"asm\"".to_string(),
                    None,
                    SymbolKind::INTERFACE,
                    span_to_range(src, blk.span),
                    (!children.is_empty()).then_some(children),
                ));
            }
            ast::Item::Mod {
                name,
                items: Some(inner),
                span,
                ..
            } => {
                if span.file_id == file_id {
                    let mut children = Vec::new();
                    collect_doc_symbols(inner, file_id, src, &mut children);
                    out.push(make_symbol(
                        name.clone(),
                        Some("mod".to_string()),
                        SymbolKind::MODULE,
                        span_to_range(src, *span),
                        (!children.is_empty()).then_some(children),
                    ));
                } else {
                    // External module file (`mod foo;` expanded into `inner`):
                    // recurse so symbols inside `foo.aun` are discovered.
                    collect_doc_symbols(inner, file_id, src, out);
                }
            }
            _ => {}
        }
    }
}

fn state_doc_symbol(st: &ast::StateDecl, file_id: u16, src: &str) -> DocumentSymbol {
    let children: Vec<DocumentSymbol> = st
        .children
        .iter()
        .filter(|c| c.span.file_id == file_id)
        .map(|c| state_doc_symbol(c, file_id, src))
        .collect();
    make_symbol(
        st.name.clone(),
        Some("state".to_string()),
        SymbolKind::ENUM_MEMBER,
        span_to_range(src, st.span),
        (!children.is_empty()).then_some(children),
    )
}

fn qualify(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}::{name}")
    }
}

fn format_attrs(attrs: &[ast::Attr]) -> Option<String> {
    if attrs.is_empty() {
        return None;
    }
    let rendered = attrs
        .iter()
        .map(|a| {
            if a.args.is_empty() {
                format!("`#[{}]`", a.name)
            } else {
                format!("`#[{}({})]`", a.name, a.args.join(", "))
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    Some(format!("Attributes: {rendered}"))
}

pub fn format_generics(generics: &[ast::GenericParam]) -> String {
    if generics.is_empty() {
        return String::new();
    }
    let inner = generics
        .iter()
        .map(|g| match g {
            ast::GenericParam::Type { name, .. } => name.clone(),
            ast::GenericParam::Const { name, ty, .. } => format!("const {name}: {ty}"),
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("<{inner}>")
}

pub fn format_fn_sig(f: &ast::FnDecl) -> String {
    let pub_kw = if f.is_pub { "pub " } else { "" };
    let unsafe_kw = if f.is_unsafe { "unsafe " } else { "" };
    let g = format_generics(&f.generics);
    let params = f
        .params
        .iter()
        .map(|p| match &p.reg {
            Some(r) => format!("{}: {} in {r}", p.name, format_type(&p.ty)),
            None => format!("{}: {}", p.name, format_type(&p.ty)),
        })
        .collect::<Vec<_>>()
        .join(", ");
    let ret = match (&f.ret_ty, &f.ret_reg) {
        (Some(ty), Some(r)) => format!(" -> {} in {r}", format_type(ty)),
        (Some(ty), None) => format!(" -> {}", format_type(ty)),
        _ => String::new(),
    };
    format!("{pub_kw}{unsafe_kw}fn {}{g}({params}){ret}", f.name)
}

pub fn format_type(ty: &ast::TypeExpr) -> String {
    match ty {
        ast::TypeExpr::Unit => "()".to_string(),
        ast::TypeExpr::Never => "!".to_string(),
        ast::TypeExpr::Named(n) => n.clone(),
        ast::TypeExpr::Fixed { base, frac_bits } => {
            format!("fixed<{}, {frac_bits}>", format_type(base))
        }
        ast::TypeExpr::Bcd { digits } => format!("bcd<{digits}>"),
        ast::TypeExpr::Ref {
            mutable: true,
            inner,
        } => format!("&mut {}", format_type(inner)),
        ast::TypeExpr::Ref {
            mutable: false,
            inner,
        } => format!("&{}", format_type(inner)),
        ast::TypeExpr::VolatileRef {
            mutable: true,
            inner,
        } => {
            format!("&volatile mut {}", format_type(inner))
        }
        ast::TypeExpr::VolatileRef {
            mutable: false,
            inner,
        } => {
            format!("&volatile {}", format_type(inner))
        }
        ast::TypeExpr::FnPtr {
            is_extern_asm,
            params,
            ret,
            ..
        } => {
            if *is_extern_asm {
                let ps = params
                    .iter()
                    .map(|(t, r)| format!("{} in {r}", format_type(t)))
                    .collect::<Vec<_>>()
                    .join(", ");
                let rs = ret
                    .as_ref()
                    .map(|(t, r)| format!(" -> {} in {r}", format_type(t)))
                    .unwrap_or_default();
                format!("extern \"asm\" fn({ps}){rs}")
            } else {
                let ps = params
                    .iter()
                    .map(|(t, _)| format_type(t))
                    .collect::<Vec<_>>()
                    .join(", ");
                let rs = ret
                    .as_ref()
                    .map(|(t, _)| format!(" -> {}", format_type(t)))
                    .unwrap_or_default();
                format!("fn({ps}){rs}")
            }
        }
        ast::TypeExpr::ConstSlice(inner) => format!("&const [{}]", format_type(inner)),
        ast::TypeExpr::Slice {
            mutable: true,
            inner,
        } => format!("&mut [{}]", format_type(inner)),
        ast::TypeExpr::Slice {
            mutable: false,
            inner,
        } => format!("&[{}]", format_type(inner)),
        ast::TypeExpr::Array { elem, len } => format!("[{}; {len}]", format_type(elem)),
        ast::TypeExpr::ArrayConst { elem, .. } => format!("[{}; _]", format_type(elem)),
        ast::TypeExpr::Generic { name, args } => {
            let formatted = args
                .iter()
                .map(|a| match a {
                    ast::GenericArg::Type(t) => format_type(t),
                    ast::GenericArg::Const(c) => format!("{c:?}"),
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("{name}<{formatted}>")
        }
        ast::TypeExpr::Pool { elem, capacity } => {
            format!("Pool<{}, {capacity}>", format_type(elem))
        }
        ast::TypeExpr::Queue { elem, capacity } => {
            format!("Queue<{}, {capacity}>", format_type(elem))
        }
        ast::TypeExpr::Handle(inner) => format!("Handle<{}>", format_type(inner)),
        ast::TypeExpr::Infer => "_".to_string(),
        ast::TypeExpr::Ranged {
            base,
            min,
            max,
            inclusive,
        } => {
            let fmt_b = |b: &ast::RangeBound| match b {
                ast::RangeBound::Int(v) => v.to_string(),
                ast::RangeBound::Fixed { neg, text } => {
                    if *neg {
                        format!("-{text}")
                    } else {
                        text.clone()
                    }
                }
                ast::RangeBound::Const { neg, name } => {
                    if *neg {
                        format!("-{name}")
                    } else {
                        name.clone()
                    }
                }
            };
            let sep = if *inclusive { "..=" } else { ".." };
            format!("{} in {}{sep}{}", format_type(base), fmt_b(min), fmt_b(max))
        }
    }
}

fn builtin_hover_doc(ident: &str) -> Option<&'static str> {
    Some(match ident {
        "u1" => {
            "```aun\nu1\n```\n1-bit unsigned integer (`0` or `1`), used for carries and flags in concatenations such as `{c, a} = a + b + c;`."
        }
        "u8" => {
            "```aun\nu8\n```\n8-bit unsigned integer (`0..=255`). Aun never implicitly promotes `u8` to `u16`."
        }
        "i8" => "```aun\ni8\n```\n8-bit signed two's-complement integer (`-128..=127`).",
        "u16" => "```aun\nu16\n```\n16-bit unsigned integer (`0..=65535`).",
        "i16" => "```aun\ni16\n```\n16-bit signed two's-complement integer (`-32768..=32767`).",
        "u32" => "```aun\nu32\n```\n32-bit unsigned integer.",
        "i32" => "```aun\ni32\n```\n32-bit signed integer.",
        "bool" => "```aun\nbool\n```\n1-byte boolean (`true` or `false`).",
        "q8_8" => {
            "```aun\nq8_8 // alias for fixed<i16, 8>\n```\nSigned 16-bit fixed-point number with 8 fractional bits."
        }
        "q10_6" => {
            "```aun\nq10_6 // alias for fixed<i16, 6>\n```\nSigned 16-bit fixed-point number with 6 fractional bits."
        }
        "fixed" => {
            "```aun\nfixed<Base, FracBits>\n```\nParameterized fixed-point numeric type backed by an integer `Base`."
        }
        "bcd" => {
            "```aun\nbcd<N>\n```\nPacked Binary-Coded Decimal with `N` decimal digits (2 digits per byte)."
        }
        "Pool" => {
            "```aun\nPool<T, N>\n```\nFixed-capacity static object pool addressed by 1-byte `Handle<T>` (no heap allocation)."
        }
        "Handle" => {
            "```aun\nHandle<T>\n```\n1-byte index handle into a `Pool<T, N>`. Use `Handle::NONE` for an empty handle."
        }
        "Queue" => "```aun\nQueue<T, N>\n```\nFixed-capacity static ring-buffer queue.",
        "Cursor" => {
            "```aun\nCursor\n```\nZero-overhead read-only byte-stream cursor over `&const [u8]` or `&[u8]`."
        }
        "CursorMut" => {
            "```aun\nCursorMut\n```\nZero-overhead mutable byte-stream cursor over `&mut [u8]`."
        }
        "machine" => {
            "```aun\nmachine Name { ... }\n```\nFirst-class state machine with statically verified `transitions` and state-scoped *Uchiguri* RAM overlay."
        }
        "target" => {
            "```aun\ntarget Name : arch(variant) { ... }\n```\nHardware target declaration defining memory spaces, stack, bank groups, interrupts, and overlay slots."
        }
        "asm!" => {
            "```aun\nunsafe { asm!(\"...\"); }\n```\nInline target assembly block. Requires an `unsafe` context."
        }
        "assert!" => {
            "```aun\nassert!(cond)\n```\nRuntime assertion in debug (or `--checks=assert`) and VRP optimization assumption in `--release`."
        }
        "include!" => {
            "```aun\ninclude!(\"path/to/file.aun\");\n```\nTextually includes another `.aun` file relative to the current file."
        }
        "io_in" => {
            "```aun\nunsafe fn io_in(port: u8) -> u8\n```\nRead a byte from a hardware I/O port."
        }
        "io_out" => {
            "```aun\nunsafe fn io_out(port: u8, val: u8)\n```\nWrite a byte to a hardware I/O port."
        }
        "mem_read_u8" | "mem_read_u8_volatile" => {
            "```aun\nunsafe fn mem_read_u8(addr: u16) -> u8\n```\nRead an 8-bit value from a raw memory address."
        }
        "mem_write_u8" | "mem_write_u8_volatile" => {
            "```aun\nunsafe fn mem_write_u8(addr: u16, val: u8)\n```\nWrite an 8-bit value to a raw memory address."
        }
        _ => return None,
    })
}

/// A local variable or function parameter visible at a given cursor offset.
#[derive(Debug, Clone)]
pub struct LocalBinding {
    pub name: String,
    pub kind_label: &'static str,
    pub signature: String,
    pub span: Span,
}

/// Find the innermost local variable or parameter matching `ident` visible at
/// `(file_id, byte_offset)`.
pub fn find_local_binding(
    files: &[ast::File],
    file_id: u16,
    byte_offset: usize,
    ident: &str,
) -> Option<LocalBinding> {
    for file in files {
        if let Some(b) = find_local_in_items(&file.items, file_id, byte_offset, ident) {
            return Some(b);
        }
    }
    None
}

fn find_local_in_items(
    items: &[ast::Item],
    file_id: u16,
    byte_offset: usize,
    ident: &str,
) -> Option<LocalBinding> {
    for item in items {
        match item {
            ast::Item::Fn(f) => {
                if let Some(b) = find_local_in_fn(f, file_id, byte_offset, ident) {
                    return Some(b);
                }
            }
            ast::Item::Impl(im) => {
                for m in &im.methods {
                    if let Some(b) = find_local_in_fn(m, file_id, byte_offset, ident) {
                        return Some(b);
                    }
                }
            }
            ast::Item::Machine(m) => {
                for meth in &m.methods {
                    if let Some(b) = find_local_in_fn(meth, file_id, byte_offset, ident) {
                        return Some(b);
                    }
                }
                for on_blk in &m.on_blocks {
                    for meth in &on_blk.methods {
                        if let Some(b) = find_local_in_fn(meth, file_id, byte_offset, ident) {
                            return Some(b);
                        }
                    }
                }
            }
            ast::Item::Mod {
                items: Some(inner), ..
            } => {
                if let Some(b) = find_local_in_items(inner, file_id, byte_offset, ident) {
                    return Some(b);
                }
            }
            _ => {}
        }
    }
    None
}

fn find_local_in_fn(
    f: &ast::FnDecl,
    file_id: u16,
    byte_offset: usize,
    ident: &str,
) -> Option<LocalBinding> {
    if f.span.file_id != file_id
        || (f.span.start as usize) > byte_offset
        || byte_offset > (f.span.end as usize)
    {
        return None;
    }

    // Prefer later `let`/loop bindings shadowing earlier parameters.
    let mut found: Option<LocalBinding> = None;
    for p in &f.params {
        if p.name == ident {
            found = Some(LocalBinding {
                name: p.name.clone(),
                kind_label: "parameter",
                signature: format!("{}: {}", p.name, format_type(&p.ty)),
                span: p.span,
            });
        }
    }
    search_block_local(&f.body, byte_offset, ident, &mut found);
    found
}

fn search_block_local(
    block: &ast::Block,
    byte_offset: usize,
    ident: &str,
    found: &mut Option<LocalBinding>,
) {
    for stmt in &block.stmts {
        match stmt {
            ast::Stmt::LetConcat { bindings, span, .. } if (span.end as usize) <= byte_offset => {
                if let Some(b) = bindings.iter().find(|b| b.name == ident) {
                    let m = if b.mutable { "mut " } else { "" };
                    *found = Some(LocalBinding {
                        name: b.name.clone(),
                        kind_label: "local variable",
                        signature: format!("let {m}{}: {}", b.name, format_type(&b.ty)),
                        span: b.span,
                    });
                }
            }
            ast::Stmt::Let {
                mutable,
                name,
                ty,
                span,
                ..
            } if (span.start as usize) <= byte_offset && name == ident => {
                let mut_kw = if *mutable { "mut " } else { "" };
                let ty_s = ty
                    .as_ref()
                    .map(|t| format!(": {}", format_type(t)))
                    .unwrap_or_default();
                *found = Some(LocalBinding {
                    name: name.clone(),
                    kind_label: "local variable",
                    signature: format!("let {mut_kw}{name}{ty_s}"),
                    span: *span,
                });
            }
            ast::Stmt::While { body, span, .. } | ast::Stmt::Loop { body, span, .. }
                if (span.start as usize) <= byte_offset && byte_offset <= (span.end as usize) =>
            {
                search_block_local(body, byte_offset, ident, found);
            }
            ast::Stmt::For {
                var, body, span, ..
            } if (span.start as usize) <= byte_offset && byte_offset <= (span.end as usize) => {
                if var == ident {
                    *found = Some(LocalBinding {
                        name: var.clone(),
                        kind_label: "loop variable",
                        signature: format!("for {var} in ..."),
                        span: *span,
                    });
                }
                search_block_local(body, byte_offset, ident, found);
            }
            _ => {}
        }
    }
}
