//! Diagnostic translation, error-code classification, and guide/quick-fix Code Actions.

use crate::position::{path_to_uri, span_to_range};
use aun_front::{Diagnostic as AunDiagnostic, Severity, SourceMap};
use lsp_types::{
    CodeAction, CodeActionKind, CodeActionOrCommand, Command, Diagnostic, DiagnosticSeverity,
    NumberOrString, Range, TextEdit, Uri, WorkspaceEdit,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// Structured documentation for a diagnostic rule (e.g. `E001`..`E009`, `O001`, `W001`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuleDoc {
    pub code: String,
    pub title: String,
    pub summary: String,
    pub markdown: String,
}

/// Hook injected by the host binary (`aun-cli`) to connect embedded `agent-man`
/// documentation and rule classification to the LSP server.
pub trait DocProvider: Send + Sync {
    fn classify_error(&self, message: &str) -> Option<String>;
    fn rule_doc(&self, code: &str) -> Option<RuleDoc>;
    fn guide_doc(&self, topic: &str) -> Option<String>;
}

/// Default no-op provider for standalone tests or callers without embedded docs.
pub struct NullDocProvider;

impl DocProvider for NullDocProvider {
    fn classify_error(&self, _message: &str) -> Option<String> {
        None
    }
    fn rule_doc(&self, _code: &str) -> Option<RuleDoc> {
        None
    }
    fn guide_doc(&self, _topic: &str) -> Option<String> {
        None
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticData {
    pub rule_code: String,
    #[serde(default)]
    pub guide_topic: Option<String>,
}

/// Map a diagnostic rule code to the most relevant built-in Aun guide topic.
pub fn related_guide_for_rule(code: &str) -> Option<&'static str> {
    match code {
        "E001" | "E002" | "E009" => Some("language-reference"),
        "E003" | "E008" | "O001" => Some("optimization-guide"),
        "E004" | "E005" => Some("idiomatic-aun"),
        "E006" | "E007" => Some("memory-optimization"),
        _ => None,
    }
}

/// Convert Aun front-end diagnostics into per-URI LSP diagnostics.
pub fn to_lsp_diagnostics(
    diagnostics: &[AunDiagnostic],
    source_map: &SourceMap,
    fallback_uri: &Uri,
    docs: &dyn DocProvider,
) -> HashMap<Uri, Vec<Diagnostic>> {
    let mut grouped: HashMap<Uri, Vec<Diagnostic>> = HashMap::new();

    for diag in diagnostics {
        let (uri, range) = if let Some(sf) = source_map.get(diag.span.file_id) {
            let uri = path_to_uri(Path::new(&sf.path)).unwrap_or_else(|| fallback_uri.clone());
            let range = span_to_range(&sf.src, diag.span);
            (uri, range)
        } else {
            (fallback_uri.clone(), Range::default())
        };

        let severity = match diag.severity {
            Severity::Error => DiagnosticSeverity::ERROR,
            Severity::Warning => DiagnosticSeverity::WARNING,
        };

        let rule_code = docs.classify_error(&diag.message);
        let mut message = diag.message.clone();
        if let Some(code) = &rule_code
            && let Some(rule) = docs.rule_doc(code)
            && !rule.summary.is_empty()
        {
            message.push_str(&format!("\n\nhint [{code}]: {}", rule.summary));
        }

        let data = rule_code.as_ref().and_then(|c| {
            serde_json::to_value(DiagnosticData {
                rule_code: c.clone(),
                guide_topic: related_guide_for_rule(c).map(str::to_string),
            })
            .ok()
        });

        let lsp_diag = Diagnostic {
            range,
            severity: Some(severity),
            code: rule_code.map(NumberOrString::String),
            code_description: None,
            source: Some("aun".to_string()),
            message,
            related_information: None,
            tags: None,
            data,
        };

        grouped.entry(uri).or_default().push(lsp_diag);
    }

    grouped
}

/// Build LSP Code Actions for diagnostics overlapping the requested range:
/// - "Show guide for `<CODE>`" command opening the embedded rule Markdown in the editor
/// - Quick Fix for `O001` (`#[smc]` -> `#[dispatch(patchable)]`)
pub fn code_actions_for_diagnostics(
    uri: &Uri,
    src: &str,
    context_diagnostics: &[Diagnostic],
    docs: &dyn DocProvider,
) -> Vec<CodeActionOrCommand> {
    let mut actions = Vec::new();
    let mut seen_codes = std::collections::HashSet::new();
    let mut seen_guides = std::collections::HashSet::new();

    for diag in context_diagnostics {
        let diag_data = diag
            .data
            .as_ref()
            .and_then(|v| serde_json::from_value::<DiagnosticData>(v.clone()).ok());
        let code = match &diag.code {
            Some(NumberOrString::String(s)) => Some(s.clone()),
            _ => diag_data.as_ref().map(|d| d.rule_code.clone()),
        };

        if let Some(code) = code {
            // Quick Fix for O001: replace `#[smc]` with `#[dispatch(patchable)]`.
            if code == "O001"
                && let Some(edit) = build_smc_quickfix(uri, src, diag.range)
            {
                actions.push(CodeActionOrCommand::CodeAction(CodeAction {
                    title: "Replace `#[smc]` with `#[dispatch(patchable)]`".to_string(),
                    kind: Some(CodeActionKind::QUICKFIX),
                    diagnostics: Some(vec![diag.clone()]),
                    edit: Some(edit),
                    command: None,
                    is_preferred: Some(true),
                    disabled: None,
                    data: None,
                }));
            }

            if seen_codes.insert(code.clone())
                && let Some(rule) = docs.rule_doc(&code)
            {
                let title = if rule.title.is_empty() {
                    format!("Aun: Show guide for {code}")
                } else {
                    format!("Aun: Show guide for {code} ({})", rule.title)
                };
                let cmd = Command {
                    title: title.clone(),
                    command: "aun.showRule".to_string(),
                    arguments: Some(vec![
                        serde_json::Value::String(rule.code),
                        serde_json::Value::String(rule.title),
                        serde_json::Value::String(rule.markdown),
                    ]),
                };
                actions.push(CodeActionOrCommand::CodeAction(CodeAction {
                    title,
                    kind: Some(CodeActionKind::QUICKFIX),
                    diagnostics: Some(vec![diag.clone()]),
                    edit: None,
                    command: Some(cmd),
                    is_preferred: Some(false),
                    disabled: None,
                    data: None,
                }));
            }
        }

        // Attach related long-form guide action (for both error rules and H00x hints).
        let guide_topic = diag_data
            .as_ref()
            .and_then(|d| d.guide_topic.clone())
            .or_else(|| {
                if let Some(NumberOrString::String(c)) = &diag.code {
                    related_guide_for_rule(c).map(str::to_string)
                } else {
                    None
                }
            });
        if let Some(topic) = guide_topic
            && seen_guides.insert(topic.clone())
            && let Some(md) = docs.guide_doc(&topic)
        {
            let title = format!("Aun: Read guide `{topic}`");
            let cmd = Command {
                title: title.clone(),
                command: "aun.showRule".to_string(),
                arguments: Some(vec![
                    serde_json::Value::String(topic.clone()),
                    serde_json::Value::String(topic),
                    serde_json::Value::String(md),
                ]),
            };
            actions.push(CodeActionOrCommand::CodeAction(CodeAction {
                title,
                kind: Some(CodeActionKind::QUICKFIX),
                diagnostics: Some(vec![diag.clone()]),
                edit: None,
                command: Some(cmd),
                is_preferred: Some(false),
                disabled: None,
                data: None,
            }));
        }
    }

    actions
}

fn build_smc_quickfix(uri: &Uri, src: &str, range: Range) -> Option<WorkspaceEdit> {
    let line_idx = range.start.line as usize;
    let line = src.lines().nth(line_idx)?;
    let col_byte = line.find("#[smc]")?;
    let start_utf16 = line[..col_byte].chars().map(char::len_utf16).sum::<usize>() as u32;
    let end_utf16 = start_utf16 + "#[smc]".len() as u32;
    let edit_range = Range::new(
        lsp_types::Position::new(range.start.line, start_utf16),
        lsp_types::Position::new(range.start.line, end_utf16),
    );
    let mut changes = HashMap::new();
    changes.insert(
        uri.clone(),
        vec![TextEdit {
            range: edit_range,
            new_text: "#[dispatch(patchable)]".to_string(),
        }],
    );
    Some(WorkspaceEdit {
        changes: Some(changes),
        document_changes: None,
        change_annotations: None,
    })
}
