//! Context-aware completion (`textDocument/completion`) and function signature
//! help (`textDocument/signatureHelp`) for Aun.

use crate::symbols::{SymbolIndex, format_fn_sig, format_type};
use aun_front::semantic::peel_ref_type_name;
use aun_front::{MemberKind, SemanticModel, ast};
use lsp_types::{
    CompletionItem, CompletionItemKind, CompletionResponse, Documentation, MarkupContent,
    MarkupKind, ParameterInformation, ParameterLabel, SignatureHelp, SignatureInformation,
    SymbolKind,
};
use std::collections::{HashMap, HashSet};

/// Compute context-aware completion items at `byte_offset` in `src` (for `file_id`).
pub fn complete(
    files: &[ast::File],
    symbols: &SymbolIndex,
    semantic: &SemanticModel,
    file_id: u16,
    src: &str,
    byte_offset: usize,
) -> CompletionResponse {
    let clamped = clamp_char_boundary(src, byte_offset);
    let prefix_src = &src[..clamped];

    // 1. Attribute context: `#[...`
    if let Some(attr_prefix) = extract_attr_prefix(prefix_src) {
        return CompletionResponse::Array(attribute_completions(attr_prefix));
    }

    // 2. Member access context: `expr.prefix`
    if let Some((receiver, member_prefix, dot_offset)) = extract_dot_context(prefix_src) {
        let items = member_completions(
            files,
            semantic,
            file_id,
            byte_offset,
            dot_offset,
            receiver,
            member_prefix,
        );
        return CompletionResponse::Array(items);
    }

    // 3. Path access context: `Qualifier::prefix`
    if let Some((qualifier, item_prefix)) = extract_colon_context(prefix_src) {
        let items = path_completions(files, symbols, qualifier, item_prefix);
        return CompletionResponse::Array(items);
    }

    // 4. State transition context: `transit <prefix>` or inside `transitions` after `->`
    if let Some(state_prefix) = extract_state_transition_prefix(prefix_src) {
        let items = state_completions(files, file_id, byte_offset, state_prefix);
        if !items.is_empty() {
            return CompletionResponse::Array(items);
        }
    }

    // 5. General identifier completion: locals + workspace symbols + builtins + keywords.
    let typed_prefix = trailing_ident(prefix_src);
    let mut items = Vec::new();
    let mut seen = HashSet::new();

    // Compiler-checked locals in scope first (real inferred types + lexical shadowing).
    for entry in semantic.locals_in_scope(file_id, byte_offset) {
        if matches_prefix(&entry.name, typed_prefix) && seen.insert(entry.name.clone()) {
            items.push(CompletionItem {
                label: entry.name.clone(),
                kind: Some(CompletionItemKind::VARIABLE),
                detail: Some(entry.ty.clone()),
                ..Default::default()
            });
        }
    }

    // Fallback AST locals for unparsed/incomplete regions.
    for (name, ty_str) in collect_enclosing_locals(files, file_id, byte_offset) {
        if matches_prefix(&name, typed_prefix) && seen.insert(name.clone()) {
            items.push(CompletionItem {
                label: name,
                kind: Some(CompletionItemKind::VARIABLE),
                detail: Some(ty_str),
                ..Default::default()
            });
        }
    }

    // Workspace symbols (top-level functions, structs, enums, machines, statics, consts, etc.).
    for entry in &symbols.entries {
        if matches!(
            entry.kind,
            SymbolKind::FIELD | SymbolKind::METHOD | SymbolKind::ENUM_MEMBER
        ) {
            continue;
        }
        if matches_prefix(&entry.name, typed_prefix) && seen.insert(entry.name.clone()) {
            items.push(CompletionItem {
                label: entry.name.clone(),
                kind: Some(symbol_kind_to_completion_kind(entry.kind)),
                detail: Some(entry.signature.clone()),
                documentation: entry.detail.as_ref().map(|d| {
                    Documentation::MarkupContent(MarkupContent {
                        kind: MarkupKind::Markdown,
                        value: d.clone(),
                    })
                }),
                ..Default::default()
            });
        }
    }

    // Built-in types and intrinsics.
    for &(name, kind, detail) in BUILTIN_COMPLETIONS {
        if matches_prefix(name, typed_prefix) && seen.insert(name.to_string()) {
            items.push(CompletionItem {
                label: name.to_string(),
                kind: Some(kind),
                detail: Some(detail.to_string()),
                ..Default::default()
            });
        }
    }

    // Keywords.
    for &kw in KEYWORDS {
        if matches_prefix(kw, typed_prefix) && seen.insert(kw.to_string()) {
            items.push(CompletionItem {
                label: kw.to_string(),
                kind: Some(CompletionItemKind::KEYWORD),
                ..Default::default()
            });
        }
    }

    CompletionResponse::Array(items)
}

/// Compute `SignatureHelp` when the cursor is inside a function/method call's `(...)`.
pub fn signature_help(files: &[ast::File], src: &str, byte_offset: usize) -> Option<SignatureHelp> {
    let clamped = clamp_char_boundary(src, byte_offset);
    let (callee, active_param) = find_enclosing_call(&src[..clamped])?;

    let mut sigs = Vec::new();
    collect_callable_signatures(files, callee, &mut sigs);
    if sigs.is_empty()
        && let Some(builtin) = builtin_signature(callee)
    {
        sigs.push(builtin);
    }
    if sigs.is_empty() {
        return None;
    }

    Some(SignatureHelp {
        signatures: sigs,
        active_signature: Some(0),
        active_parameter: Some(active_param as u32),
    })
}

fn clamp_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn matches_prefix(candidate: &str, prefix: &str) -> bool {
    if prefix.is_empty() {
        return true;
    }
    candidate
        .to_ascii_lowercase()
        .starts_with(&prefix.to_ascii_lowercase())
}

fn trailing_ident(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut start = bytes.len();
    while start > 0 && is_ident_char(bytes[start - 1]) {
        start -= 1;
    }
    &s[start..]
}

fn extract_attr_prefix(prefix_src: &str) -> Option<&str> {
    let line_start = prefix_src.rfind('\n').map_or(0, |i| i + 1);
    let line = &prefix_src[line_start..];
    let hash_pos = line.rfind("#[")?;
    let after = &line[hash_pos + 2..];
    if after.contains(']') {
        return None;
    }
    Some(after.trim_start())
}

fn extract_dot_context(prefix_src: &str) -> Option<(&str, &str, usize)> {
    let member_prefix = trailing_ident(prefix_src);
    let before_member = &prefix_src[..prefix_src.len() - member_prefix.len()];
    let before_dot = before_member.strip_suffix('.')?;
    // Exclude range operators `..` and `..=`.
    if before_dot.ends_with('.') {
        return None;
    }
    let dot_offset = before_dot.trim_end().len();
    let receiver = trailing_ident(before_dot.trim_end());
    Some((receiver, member_prefix, dot_offset))
}

fn extract_colon_context(prefix_src: &str) -> Option<(&str, &str)> {
    let item_prefix = trailing_ident(prefix_src);
    let before_item = &prefix_src[..prefix_src.len() - item_prefix.len()];
    let before_colons = before_item.strip_suffix("::")?;
    let qualifier = trailing_ident(before_colons.trim_end());
    if qualifier.is_empty() {
        return None;
    }
    Some((qualifier, item_prefix))
}

fn extract_state_transition_prefix(prefix_src: &str) -> Option<&str> {
    let state_prefix = trailing_ident(prefix_src);
    let before = prefix_src[..prefix_src.len() - state_prefix.len()].trim_end();
    if before.ends_with("transit")
        && before
            .strip_suffix("transit")
            .is_none_or(|b| b.is_empty() || !is_ident_char(*b.as_bytes().last().unwrap()))
    {
        return Some(state_prefix);
    }
    if before.ends_with("->") {
        // Check if we're likely inside a `transitions` block rather than a function return type.
        if let Some(t_idx) = prefix_src.rfind("transitions") {
            let between = &prefix_src[t_idx..];
            let open_braces = between.bytes().filter(|&b| b == b'{').count();
            let close_braces = between.bytes().filter(|&b| b == b'}').count();
            if open_braces > close_braces {
                return Some(state_prefix);
            }
        }
    }
    None
}

fn member_completions(
    files: &[ast::File],
    semantic: &SemanticModel,
    file_id: u16,
    byte_offset: usize,
    dot_offset: usize,
    receiver: &str,
    member_prefix: &str,
) -> Vec<CompletionItem> {
    let mut items = Vec::new();
    let mut seen = HashSet::new();

    // Resolve receiver type via compiler-checked `SemanticModel` first (works on arbitrary
    // expressions and unannotated `let` bindings), falling back to AST heuristics.
    let resolved_ty = semantic
        .expr_type_ending_at(file_id, dot_offset)
        .map(str::to_string)
        .or_else(|| {
            (!receiver.is_empty())
                .then(|| {
                    semantic
                        .local_type_in_scope(file_id, byte_offset, receiver)
                        .map(str::to_string)
                })
                .flatten()
        })
        .or_else(|| {
            if receiver == "self" {
                enclosing_self_type(files, file_id, byte_offset)
            } else if !receiver.is_empty() {
                resolve_var_type_name(files, file_id, byte_offset, receiver)
            } else {
                None
            }
        });

    if let Some(raw_ty) = resolved_ty.as_deref() {
        let base_ty = peel_ref_type_name(raw_ty);
        for m in semantic.members_of(base_ty) {
            if matches_prefix(&m.name, member_prefix) && seen.insert(m.name.clone()) {
                let kind = match m.kind {
                    MemberKind::Field => CompletionItemKind::FIELD,
                    MemberKind::Method => CompletionItemKind::METHOD,
                    MemberKind::Variant => CompletionItemKind::ENUM_MEMBER,
                };
                items.push(CompletionItem {
                    label: m.name.clone(),
                    kind: Some(kind),
                    detail: Some(m.detail.clone()),
                    documentation: m.doc.as_ref().map(|d| {
                        Documentation::MarkupContent(MarkupContent {
                            kind: MarkupKind::Markdown,
                            value: d.clone(),
                        })
                    }),
                    ..Default::default()
                });
            }
        }
        let head_ty = base_ty.split('<').next().unwrap_or(base_ty).trim();
        collect_members_for_type(files, head_ty, member_prefix, &mut seen, &mut items);
        collect_builtin_type_methods(head_ty, member_prefix, &mut seen, &mut items);
        if !items.is_empty() {
            return items;
        }
    }

    // Fallback: offer all known fields and methods in the workspace.
    collect_all_members(files, member_prefix, &mut seen, &mut items);
    items
}

fn collect_members_for_type(
    files: &[ast::File],
    ty_name: &str,
    prefix: &str,
    seen: &mut HashSet<String>,
    out: &mut Vec<CompletionItem>,
) {
    for file in files {
        collect_members_in_items(&file.items, ty_name, prefix, seen, out);
    }
}

fn collect_members_in_items(
    items: &[ast::Item],
    ty_name: &str,
    prefix: &str,
    seen: &mut HashSet<String>,
    out: &mut Vec<CompletionItem>,
) {
    for item in items {
        match item {
            ast::Item::Struct(s) if s.name == ty_name => {
                for (fname, fty, _, _) in &s.fields {
                    if matches_prefix(fname, prefix) && seen.insert(fname.clone()) {
                        out.push(CompletionItem {
                            label: fname.clone(),
                            kind: Some(CompletionItemKind::FIELD),
                            detail: Some(format_type(fty)),
                            ..Default::default()
                        });
                    }
                }
            }
            ast::Item::Impl(im) if im.target == ty_name => {
                for m in &im.methods {
                    if matches_prefix(&m.name, prefix) && seen.insert(m.name.clone()) {
                        out.push(CompletionItem {
                            label: m.name.clone(),
                            kind: Some(CompletionItemKind::METHOD),
                            detail: Some(format_fn_sig(m)),
                            ..Default::default()
                        });
                    }
                }
            }
            ast::Item::Machine(m) if m.name == ty_name => {
                for (fname, fty, _) in &m.shared_fields {
                    if matches_prefix(fname, prefix) && seen.insert(fname.clone()) {
                        out.push(CompletionItem {
                            label: fname.clone(),
                            kind: Some(CompletionItemKind::FIELD),
                            detail: Some(format!("{} (shared)", format_type(fty))),
                            ..Default::default()
                        });
                    }
                }
                for st in &m.states {
                    collect_state_fields(st, prefix, seen, out);
                }
                for meth in &m.methods {
                    if matches_prefix(&meth.name, prefix) && seen.insert(meth.name.clone()) {
                        out.push(CompletionItem {
                            label: meth.name.clone(),
                            kind: Some(CompletionItemKind::METHOD),
                            detail: Some(format_fn_sig(meth)),
                            ..Default::default()
                        });
                    }
                }
            }
            ast::Item::Mod {
                items: Some(inner), ..
            } => {
                collect_members_in_items(inner, ty_name, prefix, seen, out);
            }
            _ => {}
        }
    }
}

fn collect_state_fields(
    st: &ast::StateDecl,
    prefix: &str,
    seen: &mut HashSet<String>,
    out: &mut Vec<CompletionItem>,
) {
    for (fname, fty, _) in &st.fields {
        if matches_prefix(fname, prefix) && seen.insert(fname.clone()) {
            out.push(CompletionItem {
                label: fname.clone(),
                kind: Some(CompletionItemKind::FIELD),
                detail: Some(format!("{} (state {})", format_type(fty), st.name)),
                ..Default::default()
            });
        }
    }
    for child in &st.children {
        collect_state_fields(child, prefix, seen, out);
    }
}

fn collect_all_members(
    files: &[ast::File],
    prefix: &str,
    seen: &mut HashSet<String>,
    out: &mut Vec<CompletionItem>,
) {
    for file in files {
        collect_all_members_in_items(&file.items, prefix, seen, out);
    }
}

fn collect_all_members_in_items(
    items: &[ast::Item],
    prefix: &str,
    seen: &mut HashSet<String>,
    out: &mut Vec<CompletionItem>,
) {
    for item in items {
        match item {
            ast::Item::Struct(s) => {
                for (fname, fty, _, _) in &s.fields {
                    if matches_prefix(fname, prefix) && seen.insert(fname.clone()) {
                        out.push(CompletionItem {
                            label: fname.clone(),
                            kind: Some(CompletionItemKind::FIELD),
                            detail: Some(format!("{}.{} : {}", s.name, fname, format_type(fty))),
                            ..Default::default()
                        });
                    }
                }
            }
            ast::Item::Impl(im) => {
                for m in &im.methods {
                    if matches_prefix(&m.name, prefix) && seen.insert(m.name.clone()) {
                        out.push(CompletionItem {
                            label: m.name.clone(),
                            kind: Some(CompletionItemKind::METHOD),
                            detail: Some(format_fn_sig(m)),
                            ..Default::default()
                        });
                    }
                }
            }
            ast::Item::Machine(m) => {
                for meth in &m.methods {
                    if matches_prefix(&meth.name, prefix) && seen.insert(meth.name.clone()) {
                        out.push(CompletionItem {
                            label: meth.name.clone(),
                            kind: Some(CompletionItemKind::METHOD),
                            detail: Some(format_fn_sig(meth)),
                            ..Default::default()
                        });
                    }
                }
            }
            ast::Item::Mod {
                items: Some(inner), ..
            } => collect_all_members_in_items(inner, prefix, seen, out),
            _ => {}
        }
    }
}

fn collect_builtin_type_methods(
    ty_name: &str,
    prefix: &str,
    seen: &mut HashSet<String>,
    out: &mut Vec<CompletionItem>,
) {
    let methods: &[(&str, &str)] = match ty_name {
        "Pool" => &[
            ("alloc", "fn(&mut self) -> Handle<T>"),
            ("alloc_or_panic", "fn(&mut self) -> Handle<T>"),
            ("free", "fn(&mut self, h: Handle<T>)"),
            ("get", "fn(&self, h: Handle<T>) -> &T"),
            ("get_mut", "fn(&mut self, h: Handle<T>) -> &mut T"),
            ("is_alive", "fn(&self, h: Handle<T>) -> bool"),
            ("len", "fn(&self) -> u8"),
            ("capacity", "fn(&self) -> u8"),
        ],
        "Queue" => &[
            ("push", "fn(&mut self, val: T) -> bool"),
            ("pop", "fn(&mut self) -> T"),
            ("len", "fn(&self) -> u8"),
            ("is_empty", "fn(&self) -> bool"),
            ("is_full", "fn(&self) -> bool"),
        ],
        "Cursor" => &[
            ("read_u8", "fn(&mut self) -> u8"),
            ("read_u16", "fn(&mut self) -> u16"),
            ("remaining", "fn(&self) -> u16"),
            ("is_empty", "fn(&self) -> bool"),
            ("skip", "fn(&mut self, n: u16)"),
        ],
        "CursorMut" => &[
            ("write_u8", "fn(&mut self, v: u8)"),
            ("write_u16", "fn(&mut self, v: u16)"),
            ("remaining", "fn(&self) -> u16"),
            ("is_empty", "fn(&self) -> bool"),
        ],
        "bcd" => &[
            ("digits_msd", "fn(&self) -> BcdDigitsMsd"),
            ("digits_lsd", "fn(&self) -> BcdDigitsLsd"),
            ("digits_lsd_padded", "fn(&self) -> BcdDigitsLsd"),
        ],
        _ => &[],
    };
    for &(name, detail) in methods {
        if matches_prefix(name, prefix) && seen.insert(name.to_string()) {
            out.push(CompletionItem {
                label: name.to_string(),
                kind: Some(CompletionItemKind::METHOD),
                detail: Some(detail.to_string()),
                ..Default::default()
            });
        }
    }
}

fn path_completions(
    files: &[ast::File],
    symbols: &SymbolIndex,
    qualifier: &str,
    prefix: &str,
) -> Vec<CompletionItem> {
    let mut items = Vec::new();
    let mut seen = HashSet::new();

    if qualifier == "Handle" && matches_prefix("NONE", prefix) {
        seen.insert("NONE".to_string());
        items.push(CompletionItem {
            label: "NONE".to_string(),
            kind: Some(CompletionItemKind::CONSTANT),
            detail: Some("Empty Pool handle sentinel (0xFF)".to_string()),
            ..Default::default()
        });
    }

    for file in files {
        collect_path_in_items(&file.items, qualifier, prefix, &mut seen, &mut items);
    }

    // Also match qualified entries (`qualifier::...`) in SymbolIndex.
    let q_prefix = format!("{qualifier}::");
    for entry in &symbols.entries {
        if let Some(rest) = entry.qualified_name.strip_prefix(&q_prefix)
            && !rest.contains("::")
            && matches_prefix(rest, prefix)
            && seen.insert(rest.to_string())
        {
            items.push(CompletionItem {
                label: rest.to_string(),
                kind: Some(symbol_kind_to_completion_kind(entry.kind)),
                detail: Some(entry.signature.clone()),
                ..Default::default()
            });
        }
    }

    items
}

fn collect_path_in_items(
    items: &[ast::Item],
    qualifier: &str,
    prefix: &str,
    seen: &mut HashSet<String>,
    out: &mut Vec<CompletionItem>,
) {
    for item in items {
        match item {
            ast::Item::Enum(e) if e.name == qualifier => {
                for (vname, disc, _) in &e.variants {
                    if matches_prefix(vname, prefix) && seen.insert(vname.clone()) {
                        let detail = match disc {
                            Some(d) => format!("{}::{vname} = {d}", e.name),
                            None => format!("{}::{vname}", e.name),
                        };
                        out.push(CompletionItem {
                            label: vname.clone(),
                            kind: Some(CompletionItemKind::ENUM_MEMBER),
                            detail: Some(detail),
                            ..Default::default()
                        });
                    }
                }
            }
            ast::Item::Machine(m) if m.name == qualifier => {
                for st in &m.states {
                    if matches_prefix(&st.name, prefix) && seen.insert(st.name.clone()) {
                        out.push(CompletionItem {
                            label: st.name.clone(),
                            kind: Some(CompletionItemKind::ENUM_MEMBER),
                            detail: Some(format!("state {}::{}", m.name, st.name)),
                            ..Default::default()
                        });
                    }
                }
            }
            ast::Item::Mod {
                items: Some(inner), ..
            } => collect_path_in_items(inner, qualifier, prefix, seen, out),
            _ => {}
        }
    }
}

fn state_completions(
    files: &[ast::File],
    file_id: u16,
    byte_offset: usize,
    prefix: &str,
) -> Vec<CompletionItem> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for file in files {
        collect_enclosing_machine_states(
            &file.items,
            file_id,
            byte_offset,
            prefix,
            &mut seen,
            &mut out,
        );
    }
    out
}

fn collect_enclosing_machine_states(
    items: &[ast::Item],
    file_id: u16,
    byte_offset: usize,
    prefix: &str,
    seen: &mut HashSet<String>,
    out: &mut Vec<CompletionItem>,
) {
    for item in items {
        match item {
            ast::Item::Machine(m)
                if m.span.file_id == file_id
                    && (m.span.start as usize) <= byte_offset
                    && byte_offset <= (m.span.end as usize) =>
            {
                for st in &m.states {
                    push_state_tree(st, &m.name, prefix, seen, out);
                }
            }
            ast::Item::Mod {
                items: Some(inner), ..
            } => collect_enclosing_machine_states(inner, file_id, byte_offset, prefix, seen, out),
            _ => {}
        }
    }
}

fn push_state_tree(
    st: &ast::StateDecl,
    machine_name: &str,
    prefix: &str,
    seen: &mut HashSet<String>,
    out: &mut Vec<CompletionItem>,
) {
    if matches_prefix(&st.name, prefix) && seen.insert(st.name.clone()) {
        out.push(CompletionItem {
            label: st.name.clone(),
            kind: Some(CompletionItemKind::ENUM_MEMBER),
            detail: Some(format!("state of `machine {machine_name}`")),
            ..Default::default()
        });
    }
    for child in &st.children {
        push_state_tree(child, machine_name, prefix, seen, out);
    }
}

fn enclosing_self_type(files: &[ast::File], file_id: u16, byte_offset: usize) -> Option<String> {
    for file in files {
        if let Some(t) = find_self_type_in_items(&file.items, file_id, byte_offset) {
            return Some(t);
        }
    }
    None
}

fn find_self_type_in_items(
    items: &[ast::Item],
    file_id: u16,
    byte_offset: usize,
) -> Option<String> {
    for item in items {
        match item {
            ast::Item::Impl(im)
                if im.span.file_id == file_id
                    && (im.span.start as usize) <= byte_offset
                    && byte_offset <= (im.span.end as usize) =>
            {
                return Some(im.target.clone());
            }
            ast::Item::Machine(m)
                if m.span.file_id == file_id
                    && (m.span.start as usize) <= byte_offset
                    && byte_offset <= (m.span.end as usize) =>
            {
                return Some(m.name.clone());
            }
            ast::Item::Mod {
                items: Some(inner), ..
            } => {
                if let Some(t) = find_self_type_in_items(inner, file_id, byte_offset) {
                    return Some(t);
                }
            }
            _ => {}
        }
    }
    None
}

fn resolve_var_type_name(
    files: &[ast::File],
    file_id: u16,
    byte_offset: usize,
    var_name: &str,
) -> Option<String> {
    for (name, ty_str) in collect_enclosing_locals(files, file_id, byte_offset) {
        if name == var_name {
            return Some(base_type_name(&ty_str).to_string());
        }
    }
    for file in files {
        if let Some(ty) = find_static_or_const_type(&file.items, var_name) {
            return Some(ty);
        }
    }
    None
}

fn find_static_or_const_type(items: &[ast::Item], name: &str) -> Option<String> {
    for item in items {
        match item {
            ast::Item::Static(s) if s.name == name => {
                return Some(base_type_name(&format_type(&s.ty)).to_string());
            }
            ast::Item::Const(c) if c.name == name => {
                return Some(base_type_name(&format_type(&c.ty)).to_string());
            }
            ast::Item::Mod {
                items: Some(inner), ..
            } => {
                if let Some(t) = find_static_or_const_type(inner, name) {
                    return Some(t);
                }
            }
            _ => {}
        }
    }
    None
}

fn base_type_name(ty_str: &str) -> &str {
    let trimmed = ty_str
        .trim()
        .trim_start_matches("&volatile mut ")
        .trim_start_matches("&volatile ")
        .trim_start_matches("&mut ")
        .trim_start_matches("&const ")
        .trim_start_matches('&')
        .trim();
    trimmed
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .next()
        .unwrap_or(trimmed)
}

/// Collect `(name, type_string)` for parameters and `let` bindings visible in
/// the function enclosing `(file_id, byte_offset)`.
pub fn collect_enclosing_locals(
    files: &[ast::File],
    file_id: u16,
    byte_offset: usize,
) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for file in files {
        if find_enclosing_fn_locals(&file.items, file_id, byte_offset, &mut out) {
            break;
        }
    }
    out
}

fn find_enclosing_fn_locals(
    items: &[ast::Item],
    file_id: u16,
    byte_offset: usize,
    out: &mut Vec<(String, String)>,
) -> bool {
    for item in items {
        match item {
            ast::Item::Fn(f) => {
                if collect_fn_locals(f, file_id, byte_offset, out) {
                    return true;
                }
            }
            ast::Item::Impl(im) => {
                for m in &im.methods {
                    if collect_fn_locals(m, file_id, byte_offset, out) {
                        return true;
                    }
                }
            }
            ast::Item::Machine(m) => {
                for meth in &m.methods {
                    if collect_fn_locals(meth, file_id, byte_offset, out) {
                        return true;
                    }
                }
                for on_blk in &m.on_blocks {
                    for meth in &on_blk.methods {
                        if collect_fn_locals(meth, file_id, byte_offset, out) {
                            return true;
                        }
                    }
                }
            }
            ast::Item::Mod {
                items: Some(inner), ..
            } => {
                if find_enclosing_fn_locals(inner, file_id, byte_offset, out) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn collect_fn_locals(
    f: &ast::FnDecl,
    file_id: u16,
    byte_offset: usize,
    out: &mut Vec<(String, String)>,
) -> bool {
    if f.span.file_id != file_id
        || (f.span.start as usize) > byte_offset
        || byte_offset > (f.span.end as usize)
    {
        return false;
    }
    for p in &f.params {
        out.push((p.name.clone(), format_type(&p.ty)));
    }
    collect_block_locals(&f.body, byte_offset, out);
    true
}

fn collect_block_locals(block: &ast::Block, byte_offset: usize, out: &mut Vec<(String, String)>) {
    for stmt in &block.stmts {
        match stmt {
            ast::Stmt::LetConcat { bindings, span, .. } if (span.end as usize) <= byte_offset => {
                out.extend(
                    bindings
                        .iter()
                        .map(|b| (b.name.clone(), format_type(&b.ty))),
                );
            }
            ast::Stmt::Let { name, ty, span, .. } if (span.start as usize) <= byte_offset => {
                let ty_s = ty
                    .as_ref()
                    .map(format_type)
                    .unwrap_or_else(|| "inferred".to_string());
                out.push((name.clone(), ty_s));
            }
            ast::Stmt::While { body, span, .. } | ast::Stmt::Loop { body, span, .. }
                if (span.start as usize) <= byte_offset && byte_offset <= (span.end as usize) =>
            {
                collect_block_locals(body, byte_offset, out);
            }
            ast::Stmt::For {
                var, body, span, ..
            } if (span.start as usize) <= byte_offset && byte_offset <= (span.end as usize) => {
                out.push((var.clone(), "loop var".to_string()));
                collect_block_locals(body, byte_offset, out);
            }
            _ => {}
        }
    }
}

fn find_enclosing_call(prefix_src: &str) -> Option<(&str, usize)> {
    let bytes = prefix_src.as_bytes();
    let mut depth = 0i32;
    let mut commas = 0usize;
    let mut in_str = false;
    let mut i = bytes.len();

    while i > 0 {
        i -= 1;
        let b = bytes[i];
        if b == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_str = !in_str;
            continue;
        }
        if in_str {
            continue;
        }
        match b {
            b')' => depth += 1,
            b'(' => {
                if depth == 0 {
                    let before = prefix_src[..i].trim_end();
                    let callee = trailing_ident_with_bang(before);
                    if !callee.is_empty() {
                        return Some((callee, commas));
                    }
                    return None;
                }
                depth -= 1;
            }
            b',' if depth == 0 => commas += 1,
            b';' | b'{' | b'}' if depth == 0 => return None,
            _ => {}
        }
    }
    None
}

fn trailing_ident_with_bang(s: &str) -> &str {
    let bytes = s.as_bytes();
    let end = bytes.len();
    let mut start = end;
    if start > 0 && bytes[start - 1] == b'!' {
        start -= 1;
    }
    while start > 0 && is_ident_char(bytes[start - 1]) {
        start -= 1;
    }
    &s[start..end]
}

fn collect_callable_signatures(
    files: &[ast::File],
    callee: &str,
    out: &mut Vec<SignatureInformation>,
) {
    let mut seen = HashMap::new();
    for file in files {
        collect_callable_in_items(&file.items, callee, &mut seen, out);
    }
}

fn collect_callable_in_items(
    items: &[ast::Item],
    callee: &str,
    seen: &mut HashMap<String, ()>,
    out: &mut Vec<SignatureInformation>,
) {
    for item in items {
        match item {
            ast::Item::Fn(f) if f.name == callee => push_fn_sig(f, seen, out),
            ast::Item::Impl(im) => {
                for m in &im.methods {
                    if m.name == callee {
                        push_fn_sig(m, seen, out);
                    }
                }
            }
            ast::Item::Machine(m) => {
                for meth in &m.methods {
                    if meth.name == callee {
                        push_fn_sig(meth, seen, out);
                    }
                }
            }
            ast::Item::ExternAsm(blk) => {
                for ef in &blk.fns {
                    if ef.name == callee {
                        let params_vec: Vec<String> = ef
                            .params
                            .iter()
                            .map(|p| format!("{}: {} in {}", p.name, format_type(&p.ty), p.reg))
                            .collect();
                        let ret = ef
                            .ret
                            .as_ref()
                            .map(|(ty, reg)| format!(" -> {} in {reg}", format_type(ty)))
                            .unwrap_or_default();
                        let label = format!(
                            "extern \"asm\" fn {}({}){ret}",
                            ef.name,
                            params_vec.join(", ")
                        );
                        if seen.insert(label.clone(), ()).is_none() {
                            let parameters = params_vec
                                .into_iter()
                                .map(|p| ParameterInformation {
                                    label: ParameterLabel::Simple(p),
                                    documentation: None,
                                })
                                .collect();
                            out.push(SignatureInformation {
                                label,
                                documentation: None,
                                parameters: Some(parameters),
                                active_parameter: None,
                            });
                        }
                    }
                }
            }
            ast::Item::Mod {
                items: Some(inner), ..
            } => collect_callable_in_items(inner, callee, seen, out),
            _ => {}
        }
    }
}

fn push_fn_sig(
    f: &ast::FnDecl,
    seen: &mut HashMap<String, ()>,
    out: &mut Vec<SignatureInformation>,
) {
    let label = format_fn_sig(f);
    if seen.insert(label.clone(), ()).is_some() {
        return;
    }
    let parameters: Vec<ParameterInformation> = f
        .params
        .iter()
        .map(|p| {
            let p_label = match &p.reg {
                Some(r) => format!("{}: {} in {r}", p.name, format_type(&p.ty)),
                None => format!("{}: {}", p.name, format_type(&p.ty)),
            };
            ParameterInformation {
                label: ParameterLabel::Simple(p_label),
                documentation: None,
            }
        })
        .collect();
    out.push(SignatureInformation {
        label,
        documentation: None,
        parameters: Some(parameters),
        active_parameter: None,
    });
}

fn builtin_signature(callee: &str) -> Option<SignatureInformation> {
    let (label, params): (&str, &[&str]) = match callee {
        "io_in" => ("unsafe fn io_in(port: u8) -> u8", &["port: u8"]),
        "io_out" => (
            "unsafe fn io_out(port: u8, val: u8)",
            &["port: u8", "val: u8"],
        ),
        "mem_read_u8" | "mem_read_u8_volatile" => {
            ("unsafe fn mem_read_u8(addr: u16) -> u8", &["addr: u16"])
        }
        "mem_write_u8" | "mem_write_u8_volatile" => (
            "unsafe fn mem_write_u8(addr: u16, val: u8)",
            &["addr: u16", "val: u8"],
        ),
        "mem_read_u16" | "mem_read_u16_volatile" => {
            ("unsafe fn mem_read_u16(addr: u16) -> u16", &["addr: u16"])
        }
        "mem_write_u16" | "mem_write_u16_volatile" => (
            "unsafe fn mem_write_u16(addr: u16, val: u16)",
            &["addr: u16", "val: u16"],
        ),
        "assert!" => ("assert!(cond: bool)", &["cond: bool"]),
        "likely" => ("fn likely(cond: bool) -> bool", &["cond: bool"]),
        "unlikely" => ("fn unlikely(cond: bool) -> bool", &["cond: bool"]),
        _ => return None,
    };
    Some(SignatureInformation {
        label: label.to_string(),
        documentation: None,
        parameters: Some(
            params
                .iter()
                .map(|p| ParameterInformation {
                    label: ParameterLabel::Simple((*p).to_string()),
                    documentation: None,
                })
                .collect(),
        ),
        active_parameter: None,
    })
}

fn attribute_completions(prefix: &str) -> Vec<CompletionItem> {
    ATTRIBUTE_COMPLETIONS
        .iter()
        .filter(|(name, _)| matches_prefix(name, prefix))
        .map(|(name, detail)| CompletionItem {
            label: (*name).to_string(),
            kind: Some(CompletionItemKind::PROPERTY),
            detail: Some((*detail).to_string()),
            ..Default::default()
        })
        .collect()
}

fn symbol_kind_to_completion_kind(kind: SymbolKind) -> CompletionItemKind {
    match kind {
        SymbolKind::FUNCTION => CompletionItemKind::FUNCTION,
        SymbolKind::METHOD => CompletionItemKind::METHOD,
        SymbolKind::STRUCT => CompletionItemKind::STRUCT,
        SymbolKind::ENUM => CompletionItemKind::ENUM,
        SymbolKind::ENUM_MEMBER => CompletionItemKind::ENUM_MEMBER,
        SymbolKind::FIELD => CompletionItemKind::FIELD,
        SymbolKind::CLASS => CompletionItemKind::CLASS,
        SymbolKind::CONSTANT => CompletionItemKind::CONSTANT,
        SymbolKind::VARIABLE => CompletionItemKind::VARIABLE,
        SymbolKind::MODULE | SymbolKind::NAMESPACE => CompletionItemKind::MODULE,
        SymbolKind::TYPE_PARAMETER => CompletionItemKind::TYPE_PARAMETER,
        _ => CompletionItemKind::TEXT,
    }
}

const ATTRIBUTE_COMPLETIONS: &[(&str, &str)] = &[
    ("test", "Mark function as host-interpreter unit test"),
    ("cfg(test)", "Compile item only under `aun test`"),
    ("entry", "Pin function as binary entry point"),
    ("inline", "Hint to inline function"),
    ("inline(always)", "Force inlining of function"),
    ("hot", "Optimize function/branch for speed"),
    ("cold", "Optimize function/branch for size"),
    (
        "naked",
        "Assembly-bodied function with explicit register ABI",
    ),
    ("bits", "Bit-packed struct layout"),
    (
        "space(...)",
        "Assign static/function to a target memory space",
    ),
    (
        "interrupt(...)",
        "Mark function as hardware interrupt service routine",
    ),
    (
        "swap_boundary(...)",
        "Declare code overlay swap boundary state",
    ),
    (
        "dispatch(patchable)",
        "Allow runtime-patched dispatch target",
    ),
    (
        "specialize(...)",
        "Specialize function on constant parameter(s)",
    ),
    (
        "reentrant(max_depth = N)",
        "Allow bounded recursion up to depth N",
    ),
    (
        "stack(N)",
        "Declare worst-case stack byte contract for extern asm",
    ),
    ("checks(off)", "Disable debug runtime checks in item"),
    (
        "export",
        "Export symbol under its own name across ABI boundary",
    ),
    (
        "export(\"...\")",
        "Export symbol under a custom alias across ABI boundary",
    ),
    ("panic_handler", "Define custom runtime panic handler"),
    (
        "fixed_mul(...)",
        "Attach custom extern asm hook for fixed-point multiply",
    ),
    (
        "fixed_rounding(trunc)",
        "Configure fixed-point rounding mode",
    ),
];

const BUILTIN_COMPLETIONS: &[(&str, CompletionItemKind, &str)] = &[
    ("u8", CompletionItemKind::KEYWORD, "8-bit unsigned integer"),
    ("i8", CompletionItemKind::KEYWORD, "8-bit signed integer"),
    (
        "u16",
        CompletionItemKind::KEYWORD,
        "16-bit unsigned integer",
    ),
    ("i16", CompletionItemKind::KEYWORD, "16-bit signed integer"),
    (
        "u32",
        CompletionItemKind::KEYWORD,
        "32-bit unsigned integer",
    ),
    ("i32", CompletionItemKind::KEYWORD, "32-bit signed integer"),
    ("bool", CompletionItemKind::KEYWORD, "Boolean type"),
    ("u1", CompletionItemKind::KEYWORD, "1-bit unsigned integer"),
    ("q8_8", CompletionItemKind::STRUCT, "fixed<i16, 8>"),
    ("q10_6", CompletionItemKind::STRUCT, "fixed<i16, 6>"),
    ("fixed", CompletionItemKind::STRUCT, "fixed<Base, FracBits>"),
    ("bcd", CompletionItemKind::STRUCT, "Packed BCD type bcd<N>"),
    (
        "Pool",
        CompletionItemKind::STRUCT,
        "Static object pool Pool<T, N>",
    ),
    (
        "Handle",
        CompletionItemKind::STRUCT,
        "1-byte pool handle Handle<T>",
    ),
    (
        "Queue",
        CompletionItemKind::STRUCT,
        "Static ring buffer Queue<T, N>",
    ),
    (
        "Cursor",
        CompletionItemKind::STRUCT,
        "Read-only byte-stream cursor",
    ),
    (
        "CursorMut",
        CompletionItemKind::STRUCT,
        "Mutable byte-stream cursor",
    ),
    (
        "asm!",
        CompletionItemKind::FUNCTION,
        "Inline assembly block (unsafe)",
    ),
    (
        "assert!",
        CompletionItemKind::FUNCTION,
        "Debug check / release VRP assumption",
    ),
    (
        "include!",
        CompletionItemKind::FUNCTION,
        "Textual file inclusion",
    ),
    (
        "io_in",
        CompletionItemKind::FUNCTION,
        "unsafe fn(port: u8) -> u8",
    ),
    (
        "io_out",
        CompletionItemKind::FUNCTION,
        "unsafe fn(port: u8, val: u8)",
    ),
    (
        "mem_read_u8",
        CompletionItemKind::FUNCTION,
        "unsafe fn(addr: u16) -> u8",
    ),
    (
        "mem_write_u8",
        CompletionItemKind::FUNCTION,
        "unsafe fn(addr: u16, val: u8)",
    ),
    (
        "likely",
        CompletionItemKind::FUNCTION,
        "fn(cond: bool) -> bool",
    ),
    (
        "unlikely",
        CompletionItemKind::FUNCTION,
        "fn(cond: bool) -> bool",
    ),
];

const KEYWORDS: &[&str] = &[
    "as",
    "bank",
    "bank_group",
    "break",
    "clobbers",
    "const",
    "continue",
    "default",
    "di",
    "ei",
    "else",
    "enum",
    "extern",
    "false",
    "fn",
    "for",
    "transit",
    "if",
    "impl",
    "in",
    "interrupt_controller",
    "let",
    "loop",
    "machine",
    "match",
    "mod",
    "mut",
    "on",
    "pub",
    "requires",
    "return",
    "self",
    "Self",
    "space",
    "stack",
    "state",
    "static",
    "struct",
    "switch",
    "target",
    "transitions",
    "true",
    "type",
    "unsafe",
    "use",
    "volatile",
    "while",
    "with",
];
