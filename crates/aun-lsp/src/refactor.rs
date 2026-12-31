//! Workspace/local reference search (`textDocument/references`), symbol rename
//! (`textDocument/rename`), and Inlay Hints (`textDocument/inlayHint`).

use crate::position::{byte_offset_to_position, path_to_uri, span_to_range};
use crate::symbols::{find_local_binding, format_type};
use aun_front::{
    DefKind, SemanticModel, SourceMap, ast,
    lexer::{Lexer, TokenKind},
};
use aun_ir::Span;
use lsp_types::{
    InlayHint, InlayHintKind, InlayHintLabel, Location, Range, TextEdit, Uri, WorkspaceEdit,
};
use std::collections::HashMap;
use std::path::Path;

/// Find all reference locations of `ident` starting from `(file_id, byte_offset)`.
///
/// If `ident` resolves to a local binding (parameter, `let`, or `for` variable),
/// results are scoped strictly to the enclosing function body. Otherwise, all
/// files in `source_map` are searched via `aun-front`'s lexer.
#[allow(clippy::too_many_arguments)]
pub fn find_references(
    files: &[ast::File],
    source_map: &SourceMap,
    semantic: &SemanticModel,
    uri: &Uri,
    file_id: u16,
    byte_offset: usize,
    ident: &str,
    include_declaration: bool,
) -> Vec<Location> {
    // 1. Prefer compiler-checked `SemanticModel` reference resolution whenever available
    //    for value/field/member/function symbols (exact scope + shadowing + field separation).
    if let Some(def) = semantic.def_at(file_id, byte_offset)
        && !def.is_monomorphized
        && matches!(
            def.kind,
            DefKind::Local { .. }
                | DefKind::Param
                | DefKind::Field
                | DefKind::Method
                | DefKind::Function
                | DefKind::ExternFn
                | DefKind::Static
                | DefKind::Const
                | DefKind::EnumVariant
        )
    {
        let spans = semantic.references_of(def.id, include_declaration);
        let mut locs = Vec::with_capacity(spans.len());
        for sp in spans {
            if let Some(sf) = source_map.get(sp.file_id) {
                let file_uri = path_to_uri(Path::new(&sf.path)).unwrap_or_else(|| uri.clone());
                locs.push(Location::new(file_uri, span_to_range(&sf.src, sp)));
            }
        }
        return locs;
    }

    if let Some(local) = find_local_binding(files, file_id, byte_offset, ident) {
        let fn_span = enclosing_fn_span(files, file_id, byte_offset);
        let Some(sf) = source_map.get(file_id) else {
            return Vec::new();
        };
        let Ok(tokens) = Lexer::new(file_id, &sf.src).tokenize() else {
            return Vec::new();
        };
        let mut locs = Vec::new();
        for tok in tokens {
            let TokenKind::Ident(name) = tok.kind else {
                continue;
            };
            if name != ident {
                continue;
            }
            if let Some(fsp) = fn_span
                && (tok.span.start < fsp.start || tok.span.end > fsp.end)
            {
                continue;
            }
            if !include_declaration
                && tok.span.start >= local.span.start
                && tok.span.end <= local.span.end
            {
                continue;
            }
            locs.push(Location::new(uri.clone(), span_to_range(&sf.src, tok.span)));
        }
        return locs;
    }

    // Workspace-wide search across all loaded source files.
    let mut locs = Vec::new();
    for (idx, sf) in source_map.files.iter().enumerate() {
        if sf.path.is_empty() && sf.src.is_empty() {
            continue;
        }
        let fid = idx as u16;
        let Ok(tokens) = Lexer::new(fid, &sf.src).tokenize() else {
            continue;
        };
        let file_uri = path_to_uri(Path::new(&sf.path)).unwrap_or_else(|| uri.clone());
        for tok in tokens {
            let TokenKind::Ident(name) = tok.kind else {
                continue;
            };
            if name == ident {
                locs.push(Location::new(
                    file_uri.clone(),
                    span_to_range(&sf.src, tok.span),
                ));
            }
        }
    }
    locs
}

/// Rename all references of the symbol at `(file_id, byte_offset)` to `new_name`.
#[allow(clippy::too_many_arguments)]
pub fn rename_symbol(
    files: &[ast::File],
    source_map: &SourceMap,
    semantic: &SemanticModel,
    uri: &Uri,
    file_id: u16,
    byte_offset: usize,
    ident: &str,
    new_name: &str,
) -> Option<WorkspaceEdit> {
    if !is_valid_identifier(new_name) {
        return None;
    }
    let locs = find_references(
        files,
        source_map,
        semantic,
        uri,
        file_id,
        byte_offset,
        ident,
        true,
    );
    if locs.is_empty() {
        return None;
    }
    let mut changes: HashMap<Uri, Vec<TextEdit>> = HashMap::new();
    for loc in locs {
        changes.entry(loc.uri).or_default().push(TextEdit {
            range: loc.range,
            new_text: new_name.to_string(),
        });
    }
    Some(WorkspaceEdit {
        changes: Some(changes),
        document_changes: None,
        change_annotations: None,
    })
}

/// Compute Inlay Hints in `range` for `file_id`:
/// - Inferred types on `let` bindings without explicit `: Type`
/// - Parameter + register ABI labels on `extern "asm"` function calls
pub fn inlay_hints(
    files: &[ast::File],
    semantic: &SemanticModel,
    file_id: u16,
    src: &str,
    range: Range,
) -> Vec<InlayHint> {
    // Collect `extern "asm"` parameter + register signatures and normal fn return types.
    let mut extern_params: HashMap<String, Vec<(String, String)>> = HashMap::new();
    let mut fn_returns: HashMap<String, String> = HashMap::new();
    for file in files {
        collect_sig_tables(&file.items, &mut extern_params, &mut fn_returns);
    }

    let mut hints = Vec::new();
    for file in files {
        collect_hints_in_items(
            &file.items,
            semantic,
            file_id,
            src,
            range,
            &extern_params,
            &fn_returns,
            &mut hints,
        );
    }
    hints
}

fn collect_sig_tables(
    items: &[ast::Item],
    extern_params: &mut HashMap<String, Vec<(String, String)>>,
    fn_returns: &mut HashMap<String, String>,
) {
    for item in items {
        match item {
            ast::Item::Fn(f) => {
                if let Some(rt) = &f.ret_ty {
                    fn_returns.insert(f.name.clone(), format_type(rt));
                }
            }
            ast::Item::ExternAsm(blk) => {
                for ef in &blk.fns {
                    let ps: Vec<(String, String)> = ef
                        .params
                        .iter()
                        .map(|p| (p.name.clone(), p.reg.clone()))
                        .collect();
                    extern_params.insert(ef.name.clone(), ps);
                    if let Some((rt, _)) = &ef.ret {
                        fn_returns.insert(ef.name.clone(), format_type(rt));
                    }
                }
            }
            ast::Item::Mod {
                items: Some(inner), ..
            } => collect_sig_tables(inner, extern_params, fn_returns),
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_hints_in_items(
    items: &[ast::Item],
    semantic: &SemanticModel,
    file_id: u16,
    src: &str,
    range: Range,
    extern_params: &HashMap<String, Vec<(String, String)>>,
    fn_returns: &HashMap<String, String>,
    out: &mut Vec<InlayHint>,
) {
    for item in items {
        match item {
            ast::Item::Fn(f) if f.span.file_id == file_id => {
                collect_hints_in_block(
                    &f.body,
                    semantic,
                    file_id,
                    src,
                    range,
                    extern_params,
                    fn_returns,
                    out,
                );
            }
            ast::Item::Impl(im) if im.span.file_id == file_id => {
                for m in &im.methods {
                    collect_hints_in_block(
                        &m.body,
                        semantic,
                        file_id,
                        src,
                        range,
                        extern_params,
                        fn_returns,
                        out,
                    );
                }
            }
            ast::Item::Machine(m) if m.span.file_id == file_id => {
                for meth in &m.methods {
                    collect_hints_in_block(
                        &meth.body,
                        semantic,
                        file_id,
                        src,
                        range,
                        extern_params,
                        fn_returns,
                        out,
                    );
                }
                for on_blk in &m.on_blocks {
                    for meth in &on_blk.methods {
                        collect_hints_in_block(
                            &meth.body,
                            semantic,
                            file_id,
                            src,
                            range,
                            extern_params,
                            fn_returns,
                            out,
                        );
                    }
                }
            }
            ast::Item::Mod {
                items: Some(inner), ..
            } => collect_hints_in_items(
                inner,
                semantic,
                file_id,
                src,
                range,
                extern_params,
                fn_returns,
                out,
            ),
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_hints_in_block(
    block: &ast::Block,
    semantic: &SemanticModel,
    file_id: u16,
    src: &str,
    range: Range,
    extern_params: &HashMap<String, Vec<(String, String)>>,
    fn_returns: &HashMap<String, String>,
    out: &mut Vec<InlayHint>,
) {
    for stmt in &block.stmts {
        match stmt {
            ast::Stmt::Let {
                name,
                ty: None,
                init,
                span,
                ..
            } if span.file_id == file_id => {
                let inferred = semantic
                    .let_inferred_type(*span)
                    .map(str::to_string)
                    .or_else(|| infer_expr_type(init, fn_returns));
                if let Some(inferred) = inferred {
                    // Place hint right after the binding name inside the `let` span.
                    let start = (span.start as usize).min(src.len());
                    let end = (span.end as usize).min(src.len());
                    if let Some(rel) = src[start..end].find(name.as_str()) {
                        let pos = byte_offset_to_position(src, start + rel + name.len());
                        if pos >= range.start && pos <= range.end {
                            out.push(InlayHint {
                                position: pos,
                                label: InlayHintLabel::String(format!(": {inferred}")),
                                kind: Some(InlayHintKind::TYPE),
                                text_edits: None,
                                tooltip: None,
                                padding_left: Some(false),
                                padding_right: Some(false),
                                data: None,
                            });
                        }
                    }
                }
                collect_hints_in_expr(init, semantic, file_id, src, range, extern_params, out);
            }
            ast::Stmt::Let { init, .. } | ast::Stmt::LetConcat { init, .. } => {
                collect_hints_in_expr(init, semantic, file_id, src, range, extern_params, out);
            }
            ast::Stmt::Assign { target, value, .. } => {
                collect_hints_in_expr(target, semantic, file_id, src, range, extern_params, out);
                collect_hints_in_expr(value, semantic, file_id, src, range, extern_params, out);
            }
            ast::Stmt::Expr(e) => {
                collect_hints_in_expr(e, semantic, file_id, src, range, extern_params, out);
            }
            ast::Stmt::Return(Some(e), _) => {
                collect_hints_in_expr(e, semantic, file_id, src, range, extern_params, out);
            }
            ast::Stmt::While { cond, body, .. } => {
                collect_hints_in_expr(cond, semantic, file_id, src, range, extern_params, out);
                collect_hints_in_block(
                    body,
                    semantic,
                    file_id,
                    src,
                    range,
                    extern_params,
                    fn_returns,
                    out,
                );
            }
            ast::Stmt::Loop { body, .. } | ast::Stmt::For { body, .. } => {
                collect_hints_in_block(
                    body,
                    semantic,
                    file_id,
                    src,
                    range,
                    extern_params,
                    fn_returns,
                    out,
                );
            }
            _ => {}
        }
    }
    if let Some(tail) = &block.tail {
        collect_hints_in_expr(tail, semantic, file_id, src, range, extern_params, out);
    }
}

fn collect_hints_in_expr(
    expr: &ast::Expr,
    semantic: &SemanticModel,
    file_id: u16,
    src: &str,
    range: Range,
    extern_params: &HashMap<String, Vec<(String, String)>>,
    out: &mut Vec<InlayHint>,
) {
    match &expr.kind {
        ast::ExprKind::Call { callee, args } => {
            if let ast::ExprKind::Ident(name) = &callee.kind
                && let Some(params) = extern_params.get(name)
            {
                for (arg, (pname, reg)) in args.iter().zip(params.iter()) {
                    if arg.span.file_id == file_id {
                        let pos = byte_offset_to_position(src, arg.span.start as usize);
                        if pos >= range.start && pos <= range.end {
                            out.push(InlayHint {
                                position: pos,
                                label: InlayHintLabel::String(format!("{pname}[{reg}]:")),
                                kind: Some(InlayHintKind::PARAMETER),
                                text_edits: None,
                                tooltip: None,
                                padding_left: Some(false),
                                padding_right: Some(true),
                                data: None,
                            });
                        }
                    }
                }
            }
            for a in args {
                collect_hints_in_expr(a, semantic, file_id, src, range, extern_params, out);
            }
        }
        ast::ExprKind::Binary { lhs, rhs, .. } => {
            collect_hints_in_expr(lhs, semantic, file_id, src, range, extern_params, out);
            collect_hints_in_expr(rhs, semantic, file_id, src, range, extern_params, out);
        }
        ast::ExprKind::Unary { expr: inner, .. } | ast::ExprKind::Cast { expr: inner, .. } => {
            collect_hints_in_expr(inner, semantic, file_id, src, range, extern_params, out);
        }
        ast::ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            collect_hints_in_expr(cond, semantic, file_id, src, range, extern_params, out);
            let empty_ret = HashMap::new();
            collect_hints_in_block(
                then_block,
                semantic,
                file_id,
                src,
                range,
                extern_params,
                &empty_ret,
                out,
            );
            if let Some(eb) = else_branch {
                collect_hints_in_expr(eb, semantic, file_id, src, range, extern_params, out);
            }
        }
        ast::ExprKind::Block(b)
        | ast::ExprKind::Unsafe { body: b }
        | ast::ExprKind::WithBank { body: b, .. }
        | ast::ExprKind::Critical { body: b } => {
            let empty_ret = HashMap::new();
            collect_hints_in_block(
                b,
                semantic,
                file_id,
                src,
                range,
                extern_params,
                &empty_ret,
                out,
            );
        }
        _ => {}
    }
}

fn infer_expr_type(expr: &ast::Expr, fn_returns: &HashMap<String, String>) -> Option<String> {
    match &expr.kind {
        ast::ExprKind::IntLit {
            suffix: Some(suffix),
            ..
        } => Some(suffix.clone()),
        ast::ExprKind::FixedLit {
            suffix: Some(suffix),
            ..
        } => Some(suffix.clone()),
        ast::ExprKind::BoolLit(_) => Some("bool".to_string()),
        ast::ExprKind::StructLit { name, .. } => Some(name.clone()),
        ast::ExprKind::Cast { ty, .. } => Some(format_type(ty)),
        ast::ExprKind::Call { callee, .. } => {
            if let ast::ExprKind::Ident(name) = &callee.kind {
                fn_returns.get(name).cloned()
            } else {
                None
            }
        }
        _ => None,
    }
}

fn enclosing_fn_span(files: &[ast::File], file_id: u16, byte_offset: usize) -> Option<Span> {
    for file in files {
        if let Some(sp) = find_fn_span_in_items(&file.items, file_id, byte_offset) {
            return Some(sp);
        }
    }
    None
}

fn find_fn_span_in_items(items: &[ast::Item], file_id: u16, byte_offset: usize) -> Option<Span> {
    for item in items {
        match item {
            ast::Item::Fn(f) if contains(f.span, file_id, byte_offset) => return Some(f.span),
            ast::Item::Impl(im) => {
                for m in &im.methods {
                    if contains(m.span, file_id, byte_offset) {
                        return Some(m.span);
                    }
                }
            }
            ast::Item::Machine(m) => {
                for meth in &m.methods {
                    if contains(meth.span, file_id, byte_offset) {
                        return Some(meth.span);
                    }
                }
                for on_blk in &m.on_blocks {
                    for meth in &on_blk.methods {
                        if contains(meth.span, file_id, byte_offset) {
                            return Some(meth.span);
                        }
                    }
                }
            }
            ast::Item::Mod {
                items: Some(inner), ..
            } => {
                if let Some(sp) = find_fn_span_in_items(inner, file_id, byte_offset) {
                    return Some(sp);
                }
            }
            _ => {}
        }
    }
    None
}

fn contains(span: Span, file_id: u16, byte_offset: usize) -> bool {
    span.file_id == file_id
        && (span.start as usize) <= byte_offset
        && byte_offset <= (span.end as usize)
}

fn is_valid_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}
