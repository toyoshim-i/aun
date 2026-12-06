//! Aun Language Server Protocol (LSP) implementation.
//!
//! Runs over stdio (`run_stdio`) via `aun lsp` and connects `aun-front` analysis
//! with embedded diagnostic rules/guides (`DocProvider`) to provide:
//! - Real-time diagnostics with rule codes (`E001`–`E009`, `O001`, `W001`) and hints
//! - Code Actions to open rule guides (`aun.showRule`) and apply quick fixes
//! - Hierarchical Document Symbols (Outline)
//! - Go to Definition across files / `mod` / `include!` / `aun.toml` projects
//! - Hover cards for user-defined items and built-in types/intrinsics

// `lsp_types::Uri` (from `fluent-uri`) caches parsed offsets in a `Cell`, which
// triggers `clippy::mutable_key_type` on `HashMap<Uri, _>` / `HashSet<Uri>`
// (including `lsp_types::WorkspaceEdit::changes`).
#![allow(clippy::mutable_key_type)]

pub mod diagnostics;
pub mod position;
pub mod project;
pub mod symbols;

pub use diagnostics::{DocProvider, NullDocProvider, RuleDoc};

use aun_front::{AnalyzedProject, analyze_files_with_overrides};
use lsp_server::{Connection, ExtractError, Message, Notification, Request, RequestId, Response};
use lsp_types::notification::{
    DidChangeTextDocument, DidCloseTextDocument, DidOpenTextDocument, DidSaveTextDocument,
    Notification as _, PublishDiagnostics,
};
use lsp_types::request::{CodeActionRequest, DocumentSymbolRequest, GotoDefinition, HoverRequest};
use lsp_types::{
    CodeActionKind, CodeActionOptions, CodeActionProviderCapability, DocumentSymbolResponse,
    GotoDefinitionResponse, HoverProviderCapability, InitializeParams, OneOf,
    PublishDiagnosticsParams, ServerCapabilities, TextDocumentSyncCapability, TextDocumentSyncKind,
    Uri,
};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::{Path, PathBuf};

/// In-memory server state for open documents and cached analysis.
pub struct ServerState {
    docs: Box<dyn DocProvider>,
    /// Open document texts keyed by canonicalized (or raw) path.
    open_docs: HashMap<PathBuf, String>,
    /// URI -> path mapping for open documents.
    uri_paths: HashMap<Uri, PathBuf>,
    /// Last analysis snapshot per project root key (first source path).
    snapshots: HashMap<PathBuf, ProjectSnapshot>,
    /// URIs that currently have non-empty diagnostics published on the client.
    published_uris: HashSet<Uri>,
}

struct ProjectSnapshot {
    analyzed: AnalyzedProject,
    symbols: symbols::SymbolIndex,
}

impl ServerState {
    pub fn new(docs: Box<dyn DocProvider>) -> Self {
        Self {
            docs,
            open_docs: HashMap::new(),
            uri_paths: HashMap::new(),
            snapshots: HashMap::new(),
            published_uris: HashSet::new(),
        }
    }

    fn canonical_or_raw(path: &Path) -> PathBuf {
        std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    }

    pub fn open_document(&mut self, uri: Uri, text: String) -> Vec<PublishDiagnosticsParams> {
        let Some(path) = position::uri_to_path(&uri) else {
            return Vec::new();
        };
        let key = Self::canonical_or_raw(&path);
        self.open_docs.insert(key.clone(), text.clone());
        self.open_docs.insert(path.clone(), text);
        self.uri_paths.insert(uri.clone(), path.clone());
        self.analyze_for_uri(&uri, &path)
    }

    pub fn change_document(&mut self, uri: Uri, text: String) -> Vec<PublishDiagnosticsParams> {
        let Some(path) = position::uri_to_path(&uri) else {
            return Vec::new();
        };
        let key = Self::canonical_or_raw(&path);
        self.open_docs.insert(key, text.clone());
        self.open_docs.insert(path.clone(), text);
        self.uri_paths.insert(uri.clone(), path.clone());
        self.analyze_for_uri(&uri, &path)
    }

    pub fn save_document(&mut self, uri: Uri) -> Vec<PublishDiagnosticsParams> {
        let Some(path) = position::uri_to_path(&uri) else {
            return Vec::new();
        };
        self.analyze_for_uri(&uri, &path)
    }

    pub fn close_document(&mut self, uri: &Uri) {
        if let Some(path) = self.uri_paths.remove(uri) {
            let key = Self::canonical_or_raw(&path);
            self.open_docs.remove(&key);
            self.open_docs.remove(&path);
        }
    }

    fn analyze_for_uri(&mut self, uri: &Uri, path: &Path) -> Vec<PublishDiagnosticsParams> {
        let sources = project::resolve_project_sources(path);
        let root_key = sources
            .first()
            .map(|p| Self::canonical_or_raw(p))
            .unwrap_or_else(|| Self::canonical_or_raw(path));
        let path_refs: Vec<&Path> = sources.iter().map(PathBuf::as_path).collect();

        // Analyze with `include_cfg_test = true` so `#[test]` and `#[cfg(test)]`
        // blocks also receive full diagnostics and navigation in the editor.
        let analyzed = analyze_files_with_overrides(&path_refs, &self.open_docs, true);
        let grouped = diagnostics::to_lsp_diagnostics(
            &analyzed.diagnostics,
            &analyzed.source_map,
            uri,
            self.docs.as_ref(),
        );

        let symbols = symbols::SymbolIndex::build(&analyzed.parsed_files);
        self.snapshots
            .insert(root_key, ProjectSnapshot { analyzed, symbols });

        let mut notifications = Vec::new();
        let mut next_published = HashSet::new();

        for (diag_uri, diags) in grouped {
            if !diags.is_empty() {
                next_published.insert(diag_uri.clone());
            }
            notifications.push(PublishDiagnosticsParams {
                uri: diag_uri,
                diagnostics: diags,
                version: None,
            });
        }

        // Clear previously published diagnostics on URIs that now have zero diagnostics.
        for old_uri in self.published_uris.iter() {
            if !next_published.contains(old_uri) {
                notifications.push(PublishDiagnosticsParams {
                    uri: old_uri.clone(),
                    diagnostics: Vec::new(),
                    version: None,
                });
            }
        }
        // Always ensure the active document itself is cleared if it had no errors.
        if !next_published.contains(uri) && !self.published_uris.contains(uri) {
            notifications.push(PublishDiagnosticsParams {
                uri: uri.clone(),
                diagnostics: Vec::new(),
                version: None,
            });
        }

        self.published_uris = next_published;
        notifications
    }

    fn snapshot_for_uri(&self, uri: &Uri) -> Option<(&ProjectSnapshot, PathBuf)> {
        let path = position::uri_to_path(uri)?;
        let sources = project::resolve_project_sources(&path);
        let root_key = sources
            .first()
            .map(|p| Self::canonical_or_raw(p))
            .unwrap_or_else(|| Self::canonical_or_raw(&path));
        self.snapshots.get(&root_key).map(|s| (s, path))
    }

    fn find_file_id_and_src<'a>(
        &'a self,
        snap: &'a ProjectSnapshot,
        path: &Path,
    ) -> Option<(u16, &'a str)> {
        let canon = Self::canonical_or_raw(path);
        for (idx, sf) in snap.analyzed.source_map.files.iter().enumerate() {
            if sf.path.is_empty() {
                continue;
            }
            let sf_path = Path::new(&sf.path);
            if sf_path == path || Self::canonical_or_raw(sf_path) == canon {
                return Some((idx as u16, sf.src.as_str()));
            }
        }
        None
    }

    pub fn document_symbols(&self, uri: &Uri) -> Option<DocumentSymbolResponse> {
        let (snap, path) = self.snapshot_for_uri(uri)?;
        let (file_id, src) = self.find_file_id_and_src(snap, &path)?;
        let syms = symbols::document_symbols_for_file(&snap.analyzed.parsed_files, file_id, src);
        Some(DocumentSymbolResponse::Nested(syms))
    }

    pub fn goto_definition(
        &self,
        uri: &Uri,
        pos: lsp_types::Position,
    ) -> Option<GotoDefinitionResponse> {
        let (snap, path) = self.snapshot_for_uri(uri)?;
        let (_, src) = self.find_file_id_and_src(snap, &path)?;
        let offset = position::position_to_byte_offset(src, pos);
        let (ident, _, _) = position::ident_at_offset(src, offset)?;
        let locs = snap
            .symbols
            .definitions(ident, &snap.analyzed.source_map, uri);
        match locs.len() {
            0 => None,
            1 => Some(GotoDefinitionResponse::Scalar(locs.into_iter().next()?)),
            _ => Some(GotoDefinitionResponse::Array(locs)),
        }
    }

    pub fn hover(&self, uri: &Uri, pos: lsp_types::Position) -> Option<lsp_types::Hover> {
        let (snap, path) = self.snapshot_for_uri(uri)?;
        let (_, src) = self.find_file_id_and_src(snap, &path)?;
        let offset = position::position_to_byte_offset(src, pos);
        let (ident, _, _) = position::ident_at_offset(src, offset)?;
        snap.symbols.hover(ident)
    }

    pub fn code_actions(
        &self,
        uri: &Uri,
        context_diagnostics: &[lsp_types::Diagnostic],
    ) -> Vec<lsp_types::CodeActionOrCommand> {
        let src = position::uri_to_path(uri)
            .and_then(|p| {
                self.open_docs
                    .get(&Self::canonical_or_raw(&p))
                    .or_else(|| self.open_docs.get(&p))
                    .cloned()
                    .or_else(|| std::fs::read_to_string(&p).ok())
            })
            .unwrap_or_default();
        diagnostics::code_actions_for_diagnostics(
            uri,
            &src,
            context_diagnostics,
            self.docs.as_ref(),
        )
    }
}

/// Start the Aun LSP server over stdio and run until client shutdown.
pub fn run_stdio(docs: Box<dyn DocProvider>) -> Result<(), Box<dyn Error + Sync + Send>> {
    let (connection, io_threads) = Connection::stdio();

    let server_capabilities = serde_json::to_value(ServerCapabilities {
        text_document_sync: Some(TextDocumentSyncCapability::Kind(TextDocumentSyncKind::FULL)),
        document_symbol_provider: Some(OneOf::Left(true)),
        definition_provider: Some(OneOf::Left(true)),
        hover_provider: Some(HoverProviderCapability::Simple(true)),
        code_action_provider: Some(CodeActionProviderCapability::Options(CodeActionOptions {
            code_action_kinds: Some(vec![CodeActionKind::QUICKFIX]),
            ..Default::default()
        })),
        ..Default::default()
    })?;

    let init_params = connection.initialize(server_capabilities)?;
    let _params: InitializeParams = serde_json::from_value(init_params)?;

    main_loop(&connection, ServerState::new(docs))?;
    drop(connection);
    io_threads.join()?;
    Ok(())
}

fn main_loop(
    connection: &Connection,
    mut state: ServerState,
) -> Result<(), Box<dyn Error + Sync + Send>> {
    for msg in &connection.receiver {
        match msg {
            Message::Request(req) => {
                if connection.handle_shutdown(&req)? {
                    return Ok(());
                }
                handle_request(connection, &state, req)?;
            }
            Message::Notification(not) => {
                handle_notification(connection, &mut state, not)?;
            }
            Message::Response(_) => {}
        }
    }
    Ok(())
}

fn handle_request(
    connection: &Connection,
    state: &ServerState,
    req: Request,
) -> Result<(), Box<dyn Error + Sync + Send>> {
    let req = match cast_req::<DocumentSymbolRequest>(req) {
        Ok((id, params)) => {
            let result = state.document_symbols(&params.text_document.uri);
            send_ok(connection, id, result)?;
            return Ok(());
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(err @ ExtractError::JsonError { .. }) => return Err(err.into()),
    };

    let req = match cast_req::<GotoDefinition>(req) {
        Ok((id, params)) => {
            let uri = &params.text_document_position_params.text_document.uri;
            let pos = params.text_document_position_params.position;
            let result = state.goto_definition(uri, pos);
            send_ok(connection, id, result)?;
            return Ok(());
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(err @ ExtractError::JsonError { .. }) => return Err(err.into()),
    };

    let req = match cast_req::<HoverRequest>(req) {
        Ok((id, params)) => {
            let uri = &params.text_document_position_params.text_document.uri;
            let pos = params.text_document_position_params.position;
            let result = state.hover(uri, pos);
            send_ok(connection, id, result)?;
            return Ok(());
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(err @ ExtractError::JsonError { .. }) => return Err(err.into()),
    };

    let req = match cast_req::<CodeActionRequest>(req) {
        Ok((id, params)) => {
            let actions =
                state.code_actions(&params.text_document.uri, &params.context.diagnostics);
            send_ok(connection, id, actions)?;
            return Ok(());
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(err @ ExtractError::JsonError { .. }) => return Err(err.into()),
    };

    // Unknown/unhandled request: reply with null result to keep the client unblocked.
    send_ok(connection, req.id, serde_json::Value::Null)?;
    Ok(())
}

fn handle_notification(
    connection: &Connection,
    state: &mut ServerState,
    not: Notification,
) -> Result<(), Box<dyn Error + Sync + Send>> {
    let not = match cast_not::<DidOpenTextDocument>(not) {
        Ok(params) => {
            let updates = state.open_document(params.text_document.uri, params.text_document.text);
            publish_all(connection, updates)?;
            return Ok(());
        }
        Err(ExtractError::MethodMismatch(not)) => not,
        Err(err @ ExtractError::JsonError { .. }) => return Err(err.into()),
    };

    let not = match cast_not::<DidChangeTextDocument>(not) {
        Ok(params) => {
            if let Some(change) = params.content_changes.into_iter().last() {
                let updates = state.change_document(params.text_document.uri, change.text);
                publish_all(connection, updates)?;
            }
            return Ok(());
        }
        Err(ExtractError::MethodMismatch(not)) => not,
        Err(err @ ExtractError::JsonError { .. }) => return Err(err.into()),
    };

    let not = match cast_not::<DidSaveTextDocument>(not) {
        Ok(params) => {
            let updates = state.save_document(params.text_document.uri);
            publish_all(connection, updates)?;
            return Ok(());
        }
        Err(ExtractError::MethodMismatch(not)) => not,
        Err(err @ ExtractError::JsonError { .. }) => return Err(err.into()),
    };

    let _ = match cast_not::<DidCloseTextDocument>(not) {
        Ok(params) => {
            state.close_document(&params.text_document.uri);
            return Ok(());
        }
        Err(ExtractError::MethodMismatch(not)) => not,
        Err(err @ ExtractError::JsonError { .. }) => return Err(err.into()),
    };

    Ok(())
}

fn publish_all(
    connection: &Connection,
    updates: Vec<PublishDiagnosticsParams>,
) -> Result<(), Box<dyn Error + Sync + Send>> {
    for params in updates {
        let not = Notification::new(PublishDiagnostics::METHOD.to_string(), params);
        connection.sender.send(Message::Notification(not))?;
    }
    Ok(())
}

fn send_ok<T: serde::Serialize>(
    connection: &Connection,
    id: RequestId,
    result: T,
) -> Result<(), Box<dyn Error + Sync + Send>> {
    let resp = Response {
        id,
        result: Some(serde_json::to_value(result)?),
        error: None,
    };
    connection.sender.send(Message::Response(resp))?;
    Ok(())
}

fn cast_req<R>(req: Request) -> Result<(RequestId, R::Params), ExtractError<Request>>
where
    R: lsp_types::request::Request,
    R::Params: serde::de::DeserializeOwned,
{
    req.extract(R::METHOD)
}

fn cast_not<N>(not: Notification) -> Result<N::Params, ExtractError<Notification>>
where
    N: lsp_types::notification::Notification,
    N::Params: serde::de::DeserializeOwned,
{
    not.extract(N::METHOD)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lsp_types::{HoverContents, Position, Uri};
    use std::str::FromStr;

    struct MockDocs;

    impl DocProvider for MockDocs {
        fn classify_error(&self, message: &str) -> Option<String> {
            let lower = message.to_ascii_lowercase();
            if lower.contains("#[smc]") && lower.contains("obsolete") {
                Some("O001".to_string())
            } else if lower.contains("type mismatch") {
                Some("E001".to_string())
            } else {
                None
            }
        }
        fn rule_doc(&self, code: &str) -> Option<RuleDoc> {
            Some(RuleDoc {
                code: code.to_string(),
                title: format!("Rule {code}"),
                summary: format!("Summary for {code}"),
                markdown: format!("# {code}\nDetailed guide."),
            })
        }
        fn guide_doc(&self, _topic: &str) -> Option<String> {
            None
        }
    }

    #[test]
    fn diagnostics_outline_definition_and_hover_work_in_memory() {
        let uri = Uri::from_str("file:///tmp/aun_lsp_test_sample.aun").unwrap();
        let src = "\
struct Player {
    x: u8,
    y: u8,
}

fn helper(p: &Player) -> u8 {
    p.x
}

pub fn main() {
    let p: Player = Player { x: 1u8, y: 2u8 };
    let _v: u8 = helper(&p);
}
";
        let mut state = ServerState::new(Box::new(MockDocs));
        let updates = state.open_document(uri.clone(), src.to_string());
        assert_eq!(updates.len(), 1);
        assert!(
            updates[0].diagnostics.is_empty(),
            "unexpected diagnostics: {:?}",
            updates[0].diagnostics
        );

        // Document symbols should contain Player, helper, main.
        let Some(DocumentSymbolResponse::Nested(syms)) = state.document_symbols(&uri) else {
            panic!("expected nested document symbols");
        };
        let names: Vec<&str> = syms.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, vec!["Player", "helper", "main"]);

        // Go to definition on `helper` call on line 11.
        let def_pos = Position::new(11, 19);
        let def = state.goto_definition(&uri, def_pos);
        assert!(def.is_some(), "expected definition for `helper`");

        // Hover on `Player` on line 10.
        let hover = state.hover(&uri, Position::new(10, 12)).expect("hover");
        let HoverContents::Markup(m) = hover.contents else {
            panic!("expected markdown hover");
        };
        assert!(m.value.contains("struct Player"));
    }

    #[test]
    fn error_code_and_guide_code_action_are_attached() {
        let uri = Uri::from_str("file:///tmp/aun_lsp_test_err.aun").unwrap();
        let bad_src = "pub fn main() {\n    let x: u8 = 1u16;\n}\n";
        let mut state = ServerState::new(Box::new(MockDocs));
        let updates = state.open_document(uri.clone(), bad_src.to_string());
        let diags = &updates[0].diagnostics;
        assert!(!diags.is_empty(), "expected type mismatch diagnostic");
        assert_eq!(
            diags[0].code,
            Some(lsp_types::NumberOrString::String("E001".to_string()))
        );
        assert!(diags[0].message.contains("hint [E001]: Summary for E001"));

        let actions = state.code_actions(&uri, diags);
        assert_eq!(actions.len(), 1);
        let lsp_types::CodeActionOrCommand::CodeAction(ca) = &actions[0] else {
            panic!("expected CodeAction");
        };
        assert_eq!(ca.command.as_ref().unwrap().command, "aun.showRule");

        // Fixing the error clears diagnostics on the next change.
        let good_src = "pub fn main() {\n    let x: u8 = 1u8;\n}\n";
        let cleared = state.change_document(uri.clone(), good_src.to_string());
        assert_eq!(cleared.len(), 1);
        assert!(cleared[0].diagnostics.is_empty());
    }
}
