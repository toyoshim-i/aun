//! CodeLens provider (`textDocument/codeLens`) for Aun:
//! - `▶ Run aun test` above `#[test]` functions
//! - State/transition summary + `aun inspect` action above `machine` declarations
//! - `Inspect RAM & T-states` action above `#[entry]` / `pub fn main`

use crate::position::span_to_range;
use aun_front::ast;
use lsp_types::{CodeLens, Command};
use std::path::Path;

/// Compute CodeLens items for `file_id` within `files`.
pub fn code_lenses(
    files: &[ast::File],
    file_id: u16,
    src: &str,
    target_path: &Path,
) -> Vec<CodeLens> {
    let target_str = target_path.to_string_lossy().into_owned();
    let mut lenses = Vec::new();
    for file in files {
        collect_lenses(&file.items, file_id, src, &target_str, &mut lenses);
    }
    lenses
}

fn collect_lenses(
    items: &[ast::Item],
    file_id: u16,
    src: &str,
    target_path: &str,
    out: &mut Vec<CodeLens>,
) {
    for item in items {
        match item {
            ast::Item::Fn(f) if f.span.file_id == file_id => {
                let is_test = f.attrs.iter().any(|a| a.name == "test");
                let is_entry =
                    f.attrs.iter().any(|a| a.name == "entry") || (f.is_pub && f.name == "main");

                if is_test {
                    let range = span_to_range(src, f.span);
                    out.push(CodeLens {
                        range,
                        command: Some(Command {
                            title: "▶ Run aun test".to_string(),
                            command: "aun.runTest".to_string(),
                            arguments: Some(vec![
                                serde_json::Value::String(target_path.to_string()),
                                serde_json::Value::String(f.name.clone()),
                            ]),
                        }),
                        data: None,
                    });
                } else if is_entry {
                    let range = span_to_range(src, f.span);
                    out.push(CodeLens {
                        range,
                        command: Some(Command {
                            title: "Inspect RAM & T-states (aun inspect)".to_string(),
                            command: "aun.runInspect".to_string(),
                            arguments: Some(vec![serde_json::Value::String(
                                target_path.to_string(),
                            )]),
                        }),
                        data: None,
                    });
                }
            }
            ast::Item::Machine(m) if m.span.file_id == file_id => {
                let state_count = count_states(&m.states);
                let edge_count: usize = m.transitions.iter().map(|(_, dsts, _)| dsts.len()).sum();
                let title = format!(
                    "machine {}: {} state{}, {} transition{} — Inspect",
                    m.name,
                    state_count,
                    if state_count == 1 { "" } else { "s" },
                    edge_count,
                    if edge_count == 1 { "" } else { "s" },
                );
                out.push(CodeLens {
                    range: span_to_range(src, m.span),
                    command: Some(Command {
                        title,
                        command: "aun.runInspect".to_string(),
                        arguments: Some(vec![serde_json::Value::String(target_path.to_string())]),
                    }),
                    data: None,
                });
            }
            ast::Item::Mod {
                items: Some(inner), ..
            } => collect_lenses(inner, file_id, src, target_path, out),
            _ => {}
        }
    }
}

fn count_states(states: &[ast::StateDecl]) -> usize {
    states.iter().map(|s| 1 + count_states(&s.children)).sum()
}
