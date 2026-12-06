//! Non-intrusive best-practice and idiomatic Aun hints (`DiagnosticSeverity::HINT`)
//! linked to embedded Aun guides (`idiomatic-aun`, `optimization-guide`,
//! `memory-optimization`).

use crate::diagnostics::DiagnosticData;
use crate::position::{path_to_uri, span_to_range};
use aun_front::{SourceMap, ast};
use aun_ir::Span;
use lsp_types::{Diagnostic, DiagnosticSeverity, NumberOrString, Uri};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Collect AST-level best-practice hints across all parsed files in the project.
pub fn collect_best_practice_hints(
    files: &[ast::File],
    source_map: &SourceMap,
    fallback_uri: &Uri,
) -> HashMap<Uri, Vec<Diagnostic>> {
    let mut struct_names = HashSet::new();
    for file in files {
        collect_struct_names(&file.items, &mut struct_names);
    }

    let mut grouped: HashMap<Uri, Vec<Diagnostic>> = HashMap::new();
    for file in files {
        inspect_items(
            &file.items,
            &struct_names,
            source_map,
            fallback_uri,
            &mut grouped,
        );
    }
    grouped
}

fn collect_struct_names(items: &[ast::Item], out: &mut HashSet<String>) {
    for item in items {
        match item {
            ast::Item::Struct(s) => {
                out.insert(s.name.clone());
            }
            ast::Item::Mod {
                items: Some(inner), ..
            } => collect_struct_names(inner, out),
            _ => {}
        }
    }
}

fn push_hint(
    code: &str,
    guide_topic: &str,
    message: String,
    span: Span,
    source_map: &SourceMap,
    fallback_uri: &Uri,
    grouped: &mut HashMap<Uri, Vec<Diagnostic>>,
) {
    let Some(sf) = source_map.get(span.file_id) else {
        return;
    };
    let uri = path_to_uri(Path::new(&sf.path)).unwrap_or_else(|| fallback_uri.clone());
    let range = span_to_range(&sf.src, span);
    let data = serde_json::to_value(DiagnosticData {
        rule_code: code.to_string(),
        guide_topic: Some(guide_topic.to_string()),
    })
    .ok();

    grouped.entry(uri).or_default().push(Diagnostic {
        range,
        severity: Some(DiagnosticSeverity::HINT),
        code: Some(NumberOrString::String(code.to_string())),
        code_description: None,
        source: Some("aun".to_string()),
        message,
        related_information: None,
        tags: None,
        data,
    });
}

fn inspect_items(
    items: &[ast::Item],
    struct_names: &HashSet<String>,
    source_map: &SourceMap,
    fallback_uri: &Uri,
    grouped: &mut HashMap<Uri, Vec<Diagnostic>>,
) {
    for item in items {
        match item {
            // H001: `static mut` array of structs -> suggest `Pool<T, N>` + `Handle<T>`.
            ast::Item::Static(s) if s.is_mut => {
                if let ast::TypeExpr::Array { elem, len } = &s.ty
                    && *len >= 4
                    && let ast::TypeExpr::Named(name) = elem.as_ref()
                    && struct_names.contains(name)
                {
                    push_hint(
                        "H001",
                        "idiomatic-aun",
                        format!(
                            "consider `Pool<{name}, {len}>` with 1-byte `Handle<{name}>` instead of a raw `[ {name}; {len} ]` array for static entity management"
                        ),
                        s.span,
                        source_map,
                        fallback_uri,
                        grouped,
                    );
                }
            }
            // H002: `extern "asm"` fn without explicit `clobbers(...)`.
            ast::Item::ExternAsm(blk) => {
                for ef in &blk.fns {
                    if ef.clobbers.is_none() {
                        push_hint(
                            "H002",
                            "optimization-guide",
                            format!(
                                "extern \"asm\" fn `{}` omits `clobbers(...)`; declaring exact clobbered registers preserves caller-side register promotion",
                                ef.name
                            ),
                            ef.span,
                            source_map,
                            fallback_uri,
                            grouped,
                        );
                    }
                }
            }
            // H003: large local array inside a function body.
            ast::Item::Fn(f) => {
                inspect_block_for_large_locals(&f.body, source_map, fallback_uri, grouped);
            }
            ast::Item::Impl(im) => {
                for m in &im.methods {
                    inspect_block_for_large_locals(&m.body, source_map, fallback_uri, grouped);
                }
            }
            // H004: multi-state `machine` without explicit `transitions` block.
            ast::Item::Machine(m) => {
                if m.states.len() >= 2 && m.transitions.is_empty() {
                    push_hint(
                        "H004",
                        "idiomatic-aun",
                        format!(
                            "machine `{}` declares {} states without a `transitions` block; adding `transitions {{ ... }}` enables compile-time transition verification",
                            m.name,
                            m.states.len()
                        ),
                        m.span,
                        source_map,
                        fallback_uri,
                        grouped,
                    );
                }
                for meth in &m.methods {
                    inspect_block_for_large_locals(&meth.body, source_map, fallback_uri, grouped);
                }
                for on_blk in &m.on_blocks {
                    for meth in &on_blk.methods {
                        inspect_block_for_large_locals(
                            &meth.body,
                            source_map,
                            fallback_uri,
                            grouped,
                        );
                    }
                }
            }
            ast::Item::Mod {
                items: Some(inner), ..
            } => inspect_items(inner, struct_names, source_map, fallback_uri, grouped),
            _ => {}
        }
    }
}

fn inspect_block_for_large_locals(
    block: &ast::Block,
    source_map: &SourceMap,
    fallback_uri: &Uri,
    grouped: &mut HashMap<Uri, Vec<Diagnostic>>,
) {
    for stmt in &block.stmts {
        match stmt {
            ast::Stmt::Let {
                name,
                ty: Some(ast::TypeExpr::Array { len, .. }),
                span,
                ..
            } if *len >= 16 => {
                push_hint(
                    "H003",
                    "memory-optimization",
                    format!(
                        "local array `{name}` has {len} elements; consider a state-scoped `static` or dedicated `#[space]` buffer to keep Uchiguri RAM overlay compact"
                    ),
                    *span,
                    source_map,
                    fallback_uri,
                    grouped,
                );
            }
            ast::Stmt::While { body, .. }
            | ast::Stmt::Loop { body, .. }
            | ast::Stmt::For { body, .. } => {
                inspect_block_for_large_locals(body, source_map, fallback_uri, grouped);
            }
            _ => {}
        }
    }
}
