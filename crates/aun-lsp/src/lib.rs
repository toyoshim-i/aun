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

pub mod codelens;
pub mod completion;
pub mod diagnostics;
pub mod hints;
pub mod position;
pub mod project;
pub mod refactor;
pub mod semantic_tokens;
pub mod symbols;

pub use diagnostics::{DocProvider, NullDocProvider, RuleDoc};

use aun_front::{AnalyzedProject, analyze_files_with_overrides};
use lsp_server::{Connection, ExtractError, Message, Notification, Request, RequestId, Response};
use lsp_types::notification::{
    DidChangeTextDocument, DidCloseTextDocument, DidOpenTextDocument, DidSaveTextDocument,
    Notification as _, PublishDiagnostics,
};
use lsp_types::request::{
    CodeActionRequest, CodeLensRequest, Completion, DocumentSymbolRequest, GotoDefinition,
    HoverRequest, InlayHintRequest, References, Rename, SemanticTokensFullRequest,
    SignatureHelpRequest,
};
use lsp_types::{
    CodeActionKind, CodeActionOptions, CodeActionProviderCapability, CodeLens, CodeLensOptions,
    CompletionOptions, CompletionResponse, DocumentSymbolResponse, GotoDefinitionResponse, Hover,
    HoverContents, HoverProviderCapability, InitializeParams, InlayHint, Location, MarkupContent,
    MarkupKind, OneOf, PublishDiagnosticsParams, SemanticTokensFullOptions, SemanticTokensOptions,
    SemanticTokensResult, SemanticTokensServerCapabilities, ServerCapabilities, SignatureHelp,
    SignatureHelpOptions, TextDocumentSyncCapability, TextDocumentSyncKind, Uri, WorkspaceEdit,
};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Cached `aun.toml` resolution keyed by directory path + manifest mtime.
struct CachedManifest {
    manifest_path: Option<PathBuf>,
    mtime: Option<SystemTime>,
    sources: Vec<PathBuf>,
}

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
    /// Cached `aun.toml` source lists keyed by document parent directory.
    manifest_cache: HashMap<PathBuf, CachedManifest>,
    /// Cached on-disk contents for non-open project files keyed by canonical path + mtime.
    disk_file_cache: HashMap<PathBuf, (SystemTime, String)>,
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
            manifest_cache: HashMap::new(),
            disk_file_cache: HashMap::new(),
        }
    }

    fn canonical_or_raw(path: &Path) -> PathBuf {
        std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    }

    fn file_mtime(path: &Path) -> Option<SystemTime> {
        std::fs::metadata(path).ok()?.modified().ok()
    }

    fn resolve_project_sources_cached(&mut self, path: &Path) -> Vec<PathBuf> {
        let dir_key = path
            .parent()
            .map(Self::canonical_or_raw)
            .unwrap_or_else(|| PathBuf::from("."));
        if let Some(entry) = self.manifest_cache.get(&dir_key) {
            let valid = match &entry.manifest_path {
                Some(mp) => Self::file_mtime(mp) == entry.mtime && entry.mtime.is_some(),
                None => !dir_key.join("aun.toml").is_file(),
            };
            if valid {
                if entry.manifest_path.is_some() {
                    return entry.sources.clone();
                }
                return vec![path.to_path_buf()];
            }
        }
        let (sources, manifest_path) = project::resolve_project_sources_with_manifest(path);
        let mtime = manifest_path.as_deref().and_then(Self::file_mtime);
        let cached_sources = if manifest_path.is_some() {
            sources.clone()
        } else {
            Vec::new()
        };
        self.manifest_cache.insert(
            dir_key,
            CachedManifest {
                manifest_path,
                mtime,
                sources: cached_sources,
            },
        );
        sources
    }

    fn build_analysis_overrides(&mut self, sources: &[PathBuf]) -> HashMap<PathBuf, String> {
        let mut overrides = self.open_docs.clone();
        for src_path in sources {
            let canon = Self::canonical_or_raw(src_path);
            if overrides.contains_key(&canon) || overrides.contains_key(src_path) {
                continue;
            }
            let Some(mtime) = Self::file_mtime(&canon) else {
                continue;
            };
            let content = match self.disk_file_cache.get(&canon) {
                Some((cached_mtime, text)) if *cached_mtime == mtime => text.clone(),
                _ => {
                    let Ok(text) = std::fs::read_to_string(&canon) else {
                        continue;
                    };
                    self.disk_file_cache
                        .insert(canon.clone(), (mtime, text.clone()));
                    text
                }
            };
            overrides.insert(canon, content.clone());
            overrides.insert(src_path.clone(), content);
        }
        overrides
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
        let canon = Self::canonical_or_raw(&path);
        self.disk_file_cache.remove(&canon);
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
        let sources = self.resolve_project_sources_cached(path);
        let root_key = sources
            .first()
            .map(|p| Self::canonical_or_raw(p))
            .unwrap_or_else(|| Self::canonical_or_raw(path));
        let path_refs: Vec<&Path> = sources.iter().map(PathBuf::as_path).collect();
        let overrides = self.build_analysis_overrides(&sources);

        // Analyze with `include_cfg_test = true` so `#[test]` and `#[cfg(test)]`
        // blocks also receive full diagnostics and navigation in the editor.
        let mut analyzed = analyze_files_with_overrides(&path_refs, &overrides, true);
        let mut grouped = diagnostics::to_lsp_diagnostics(
            &analyzed.diagnostics,
            &analyzed.source_map,
            uri,
            self.docs.as_ref(),
        );
        for (hint_uri, hint_diags) in
            hints::collect_best_practice_hints(&analyzed.parsed_files, &analyzed.source_map, uri)
        {
            grouped.entry(hint_uri).or_default().extend(hint_diags);
        }

        let parse_incomplete = analyzed.parsed_files.len() < path_refs.len()
            || analyzed.parsed_files.iter().all(|f| f.items.is_empty());
        if parse_incomplete
            && let Some(prev) = self.snapshots.get_mut(&root_key)
            && !prev.analyzed.parsed_files.is_empty()
        {
            // Keep the last valid AST, SymbolIndex, and SemanticModel so outline, hover,
            // goto-definition, and dot-completion stay functional while the user is mid-edit.
            prev.analyzed.diagnostics = analyzed.diagnostics;
        } else {
            if analyzed.semantic.is_empty()
                && let Some(prev) = self.snapshots.get(&root_key)
                && !prev.analyzed.semantic.is_empty()
            {
                analyzed.semantic = prev.analyzed.semantic.clone();
            }
            let symbols = symbols::SymbolIndex::build(&analyzed.parsed_files);
            self.snapshots
                .insert(root_key, ProjectSnapshot { analyzed, symbols });
        }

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
        let dir_key = path
            .parent()
            .map(Self::canonical_or_raw)
            .unwrap_or_else(|| PathBuf::from("."));
        let root_key = if let Some(entry) = self.manifest_cache.get(&dir_key) {
            entry
                .sources
                .first()
                .map(|p| Self::canonical_or_raw(p))
                .unwrap_or_else(|| Self::canonical_or_raw(&path))
        } else {
            let sources = project::resolve_project_sources(&path);
            sources
                .first()
                .map(|p| Self::canonical_or_raw(p))
                .unwrap_or_else(|| Self::canonical_or_raw(&path))
        };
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
        let (file_id, src) = self.find_file_id_and_src(snap, &path)?;
        let offset = position::position_to_byte_offset(src, pos);

        // Prefer compiler-checked `SemanticModel` resolution (exact scopes, fields, methods, calls).
        if let Some(def) = snap.analyzed.semantic.def_at(file_id, offset)
            && let Some(sf) = snap.analyzed.source_map.get(def.name_span.file_id)
        {
            let target_uri =
                position::path_to_uri(Path::new(&sf.path)).unwrap_or_else(|| uri.clone());
            let range = position::span_to_range(&sf.src, def.name_span);
            return Some(GotoDefinitionResponse::Scalar(Location::new(
                target_uri, range,
            )));
        }

        let (ident, _, _) = position::ident_at_offset(src, offset)?;

        // Fallback for unparsed/type-annotation positions.
        if let Some(local) =
            symbols::find_local_binding(&snap.analyzed.parsed_files, file_id, offset, ident)
        {
            let range = position::span_to_range(src, local.span);
            return Some(GotoDefinitionResponse::Scalar(Location::new(
                uri.clone(),
                range,
            )));
        }

        let locs = snap
            .symbols
            .definitions(ident, &snap.analyzed.source_map, uri);
        match locs.len() {
            0 => None,
            1 => Some(GotoDefinitionResponse::Scalar(locs.into_iter().next()?)),
            _ => Some(GotoDefinitionResponse::Array(locs)),
        }
    }

    pub fn hover(&self, uri: &Uri, pos: lsp_types::Position) -> Option<Hover> {
        let (snap, path) = self.snapshot_for_uri(uri)?;
        let (file_id, src) = self.find_file_id_and_src(snap, &path)?;
        let offset = position::position_to_byte_offset(src, pos);

        // Prefer compiler-checked `SemanticModel` hover (real inferred types & resolved fields),
        // deferring monomorphized generic items to `SymbolIndex` so `<T>` signatures stay intact.
        if let Some(def) = snap.analyzed.semantic.def_at(file_id, offset)
            && !def.is_monomorphized
        {
            let mut md = format!("```aun\n{}\n```", def.signature);
            if let Some(detail) = &def.detail
                && !detail.is_empty()
            {
                md.push_str("\n\n");
                md.push_str(detail);
            } else if def.kind.is_local() {
                md.push_str(&format!("\n\n({})", def.kind.label()));
            }
            return Some(Hover {
                contents: HoverContents::Markup(MarkupContent {
                    kind: MarkupKind::Markdown,
                    value: md,
                }),
                range: None,
            });
        }

        let (ident, _, _) = position::ident_at_offset(src, offset)?;

        if let Some(local) =
            symbols::find_local_binding(&snap.analyzed.parsed_files, file_id, offset, ident)
        {
            let md = format!("```aun\n{}\n```\n\n({})", local.signature, local.kind_label);
            return Some(Hover {
                contents: HoverContents::Markup(MarkupContent {
                    kind: MarkupKind::Markdown,
                    value: md,
                }),
                range: None,
            });
        }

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

    fn live_src_for_path<'a>(
        &'a self,
        snap: &'a ProjectSnapshot,
        path: &Path,
    ) -> Option<(u16, &'a str)> {
        let (file_id, snap_src) = self.find_file_id_and_src(snap, path)?;
        let canon = Self::canonical_or_raw(path);
        let src = self
            .open_docs
            .get(&canon)
            .or_else(|| self.open_docs.get(path))
            .map(String::as_str)
            .unwrap_or(snap_src);
        Some((file_id, src))
    }

    pub fn completion(&self, uri: &Uri, pos: lsp_types::Position) -> Option<CompletionResponse> {
        let (snap, path) = self.snapshot_for_uri(uri)?;
        let (file_id, src) = self.live_src_for_path(snap, &path)?;
        let offset = position::position_to_byte_offset(src, pos);
        Some(completion::complete(
            &snap.analyzed.parsed_files,
            &snap.symbols,
            &snap.analyzed.semantic,
            file_id,
            src,
            offset,
        ))
    }

    pub fn signature_help(&self, uri: &Uri, pos: lsp_types::Position) -> Option<SignatureHelp> {
        let (snap, path) = self.snapshot_for_uri(uri)?;
        let (_, src) = self.live_src_for_path(snap, &path)?;
        let offset = position::position_to_byte_offset(src, pos);
        completion::signature_help(&snap.analyzed.parsed_files, src, offset)
    }

    pub fn semantic_tokens_full(&self, uri: &Uri) -> Option<SemanticTokensResult> {
        let (snap, path) = self.snapshot_for_uri(uri)?;
        let (file_id, src) = self.find_file_id_and_src(snap, &path)?;
        let tokens = semantic_tokens::compute_semantic_tokens(file_id, src, &snap.symbols);
        Some(SemanticTokensResult::Tokens(tokens))
    }

    pub fn references(
        &self,
        uri: &Uri,
        pos: lsp_types::Position,
        include_declaration: bool,
    ) -> Option<Vec<Location>> {
        let (snap, path) = self.snapshot_for_uri(uri)?;
        let (file_id, src) = self.find_file_id_and_src(snap, &path)?;
        let offset = position::position_to_byte_offset(src, pos);
        let (ident, _, _) = position::ident_at_offset(src, offset)?;
        let locs = refactor::find_references(
            &snap.analyzed.parsed_files,
            &snap.analyzed.source_map,
            &snap.analyzed.semantic,
            uri,
            file_id,
            offset,
            ident,
            include_declaration,
        );
        (!locs.is_empty()).then_some(locs)
    }

    pub fn rename(
        &self,
        uri: &Uri,
        pos: lsp_types::Position,
        new_name: &str,
    ) -> Option<WorkspaceEdit> {
        let (snap, path) = self.snapshot_for_uri(uri)?;
        let (file_id, src) = self.find_file_id_and_src(snap, &path)?;
        let offset = position::position_to_byte_offset(src, pos);
        let (ident, _, _) = position::ident_at_offset(src, offset)?;
        refactor::rename_symbol(
            &snap.analyzed.parsed_files,
            &snap.analyzed.source_map,
            &snap.analyzed.semantic,
            uri,
            file_id,
            offset,
            ident,
            new_name,
        )
    }

    pub fn inlay_hints(&self, uri: &Uri, range: lsp_types::Range) -> Option<Vec<InlayHint>> {
        let (snap, path) = self.snapshot_for_uri(uri)?;
        let (file_id, src) = self.find_file_id_and_src(snap, &path)?;
        Some(refactor::inlay_hints(
            &snap.analyzed.parsed_files,
            &snap.analyzed.semantic,
            file_id,
            src,
            range,
        ))
    }

    pub fn code_lens(&self, uri: &Uri) -> Option<Vec<CodeLens>> {
        let (snap, path) = self.snapshot_for_uri(uri)?;
        let (file_id, src) = self.find_file_id_and_src(snap, &path)?;
        Some(codelens::code_lenses(
            &snap.analyzed.parsed_files,
            file_id,
            src,
            &path,
        ))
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
        completion_provider: Some(CompletionOptions {
            trigger_characters: Some(vec![".".to_string(), ":".to_string(), "#".to_string()]),
            ..Default::default()
        }),
        signature_help_provider: Some(SignatureHelpOptions {
            trigger_characters: Some(vec!["(".to_string(), ",".to_string()]),
            retrigger_characters: None,
            work_done_progress_options: Default::default(),
        }),
        semantic_tokens_provider: Some(SemanticTokensServerCapabilities::SemanticTokensOptions(
            SemanticTokensOptions {
                legend: semantic_tokens::legend(),
                full: Some(SemanticTokensFullOptions::Bool(true)),
                range: None,
                work_done_progress_options: Default::default(),
            },
        )),
        references_provider: Some(OneOf::Left(true)),
        rename_provider: Some(OneOf::Left(true)),
        inlay_hint_provider: Some(OneOf::Left(true)),
        code_lens_provider: Some(CodeLensOptions {
            resolve_provider: Some(false),
        }),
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

    let req = match cast_req::<Completion>(req) {
        Ok((id, params)) => {
            let uri = &params.text_document_position.text_document.uri;
            let pos = params.text_document_position.position;
            let result = state.completion(uri, pos);
            send_ok(connection, id, result)?;
            return Ok(());
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(err @ ExtractError::JsonError { .. }) => return Err(err.into()),
    };

    let req = match cast_req::<SignatureHelpRequest>(req) {
        Ok((id, params)) => {
            let uri = &params.text_document_position_params.text_document.uri;
            let pos = params.text_document_position_params.position;
            let result = state.signature_help(uri, pos);
            send_ok(connection, id, result)?;
            return Ok(());
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(err @ ExtractError::JsonError { .. }) => return Err(err.into()),
    };

    let req = match cast_req::<SemanticTokensFullRequest>(req) {
        Ok((id, params)) => {
            let result = state.semantic_tokens_full(&params.text_document.uri);
            send_ok(connection, id, result)?;
            return Ok(());
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(err @ ExtractError::JsonError { .. }) => return Err(err.into()),
    };

    let req = match cast_req::<References>(req) {
        Ok((id, params)) => {
            let uri = &params.text_document_position.text_document.uri;
            let pos = params.text_document_position.position;
            let result = state.references(uri, pos, params.context.include_declaration);
            send_ok(connection, id, result)?;
            return Ok(());
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(err @ ExtractError::JsonError { .. }) => return Err(err.into()),
    };

    let req = match cast_req::<Rename>(req) {
        Ok((id, params)) => {
            let uri = &params.text_document_position.text_document.uri;
            let pos = params.text_document_position.position;
            let result = state.rename(uri, pos, &params.new_name);
            send_ok(connection, id, result)?;
            return Ok(());
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(err @ ExtractError::JsonError { .. }) => return Err(err.into()),
    };

    let req = match cast_req::<InlayHintRequest>(req) {
        Ok((id, params)) => {
            let result = state.inlay_hints(&params.text_document.uri, params.range);
            send_ok(connection, id, result)?;
            return Ok(());
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(err @ ExtractError::JsonError { .. }) => return Err(err.into()),
    };

    let req = match cast_req::<CodeLensRequest>(req) {
        Ok((id, params)) => {
            let result = state.code_lens(&params.text_document.uri);
            send_ok(connection, id, result)?;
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
        fn guide_doc(&self, topic: &str) -> Option<String> {
            Some(format!("# Guide: {topic}\nBest practices for {topic}."))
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
        // Should include both the E001 rule guide and the related long-form guide.
        assert!(actions.len() >= 2, "actions: {actions:?}");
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

    #[test]
    fn completion_signature_help_hints_local_nav_and_semantic_tokens() {
        let uri = Uri::from_str("file:///tmp/aun_lsp_test_stage3.aun").unwrap();
        let src = "\
enum Mode { Idle, Active }

struct Actor {
    x: u8,
    y: u8,
}

static mut ACTORS: [Actor; 8] = [Actor { x: 0u8, y: 0u8 }; 8];

fn move_actor(a: &mut Actor, dx: u8) -> u8 {
    let next_x: u8 = a.x +% dx;
    next_x
}

pub fn main() {
    let mut hero: Actor = Actor { x: 1u8, y: 2u8 };
    let _r: u8 = move_actor(&mut hero, 3u8);
    let _m: Mode = Mode::Idle;
}
";
        let mut state = ServerState::new(Box::new(MockDocs));
        let updates = state.open_document(uri.clone(), src.to_string());
        let diags = &updates[0].diagnostics;

        // Best-practice hint H001 should fire on `static mut ACTORS: [Actor; 8]`.
        let h001 = diags
            .iter()
            .find(|d| d.code == Some(lsp_types::NumberOrString::String("H001".to_string())))
            .expect("expected H001 hint for static mut struct array");
        assert_eq!(h001.severity, Some(lsp_types::DiagnosticSeverity::HINT));
        let hint_actions = state.code_actions(&uri, std::slice::from_ref(h001));
        assert!(
            hint_actions.iter().any(|a| match a {
                lsp_types::CodeActionOrCommand::CodeAction(ca) =>
                    ca.title.contains("idiomatic-aun"),
                _ => false,
            }),
            "expected idiomatic-aun guide action, got: {hint_actions:?}"
        );

        // Dot completion on `a.` inside `move_actor` (line 10, right after `a.`).
        let Some(CompletionResponse::Array(dot_items)) =
            state.completion(&uri, Position::new(10, 23))
        else {
            panic!("expected completion array");
        };
        let dot_labels: Vec<&str> = dot_items.iter().map(|i| i.label.as_str()).collect();
        assert!(dot_labels.contains(&"x"), "dot_labels: {dot_labels:?}");
        assert!(dot_labels.contains(&"y"), "dot_labels: {dot_labels:?}");

        // Path completion on `Mode::` (line 17, right after `Mode::`).
        let Some(CompletionResponse::Array(path_items)) =
            state.completion(&uri, Position::new(17, 25))
        else {
            panic!("expected path completion array");
        };
        let path_labels: Vec<&str> = path_items.iter().map(|i| i.label.as_str()).collect();
        assert!(
            path_labels.contains(&"Idle") && path_labels.contains(&"Active"),
            "path_labels: {path_labels:?}"
        );

        // Signature help inside `move_actor(&mut hero, 3u8)` at 2nd argument (line 16, col 40).
        let sig = state
            .signature_help(&uri, Position::new(16, 40))
            .expect("expected signature help");
        assert_eq!(sig.active_parameter, Some(1));
        assert!(sig.signatures[0].label.contains("fn move_actor"));

        // Local variable Go to Definition & Hover on `next_x` (line 11, col 6).
        let local_def = state
            .goto_definition(&uri, Position::new(11, 6))
            .expect("expected local definition for `next_x`");
        let GotoDefinitionResponse::Scalar(loc) = local_def else {
            panic!("expected scalar location");
        };
        assert_eq!(loc.range.start.line, 10);

        let local_hover = state
            .hover(&uri, Position::new(11, 6))
            .expect("expected local hover for `next_x`");
        let HoverContents::Markup(m) = local_hover.contents else {
            panic!("expected markdown hover");
        };
        assert!(m.value.contains("let next_x: u8"), "hover: {}", m.value);

        // Semantic tokens should be non-empty.
        let Some(SemanticTokensResult::Tokens(sem)) = state.semantic_tokens_full(&uri) else {
            panic!("expected semantic tokens");
        };
        assert!(!sem.data.is_empty());
    }

    #[test]
    fn references_rename_inlay_hints_and_codelens() {
        let uri = Uri::from_str("file:///tmp/aun_lsp_test_stage4.aun").unwrap();
        let src = "\
extern \"asm\" {
    fn putc(ch: u8 in A) clobbers(AF);
}

fn foo(val: u8) -> u8 {
    let doubled = val +% val;
    unsafe { putc(doubled); }
    doubled
}

#[test]
fn test_foo() {
    let val: u8 = foo(3u8);
    assert!(val == 6u8);
}
";
        let mut state = ServerState::new(Box::new(MockDocs));
        let _ = state.open_document(uri.clone(), src.to_string());

        // Local references for `val` inside `foo` (line 5) must NOT include `val` in `test_foo`.
        let refs = state
            .references(&uri, Position::new(5, 19), true)
            .expect("references for local `val`");
        assert_eq!(refs.len(), 3, "refs: {refs:?}");
        assert!(refs.iter().all(|loc| loc.range.start.line <= 7));

        // Rename `foo` across both functions.
        let edit = state
            .rename(&uri, Position::new(4, 4), "bar")
            .expect("rename edit");
        let edits = edit.changes.unwrap().remove(&uri).unwrap();
        assert_eq!(edits.len(), 2, "edits: {edits:?}");
        assert!(edits.iter().all(|e| e.new_text == "bar"));

        // Inlay hints should include `ch[A]:` for `putc(doubled)`.
        let hints = state
            .inlay_hints(
                &uri,
                lsp_types::Range::new(Position::new(0, 0), Position::new(20, 0)),
            )
            .expect("inlay hints");
        assert!(
            hints.iter().any(|h| matches!(
                &h.label,
                lsp_types::InlayHintLabel::String(s) if s == "ch[A]:"
            )),
            "expected register inlay hint, got: {hints:?}"
        );

        // CodeLens should include `▶ Run aun test` on `test_foo`.
        let lenses = state.code_lens(&uri).expect("code lenses");
        assert!(
            lenses.iter().any(|l| l
                .command
                .as_ref()
                .is_some_and(|c| c.command == "aun.runTest")),
            "expected aun.runTest codelens, got: {lenses:?}"
        );
    }

    #[test]
    fn lsp_formats_generics_and_hides_monomorphized_names() {
        let uri = Uri::from_str("file:///tmp/aun_lsp_generics.aun").unwrap();
        let src = "\
struct Box<T, const N: u8> {
    items: [T; N],
}

type SmallBox<T> = Box<T, 4>;

fn clamp_u<T>(x: T, lo: T) -> T {
    if x < lo { lo } else { x }
}

pub fn main() -> u8 {
    let mut v: Vec<u8, 4> = Vec::<u8, 4>::new();
    let _ = v.push(clamp_u(3u8, 1u8));
    let _b: SmallBox<u8> = default::<SmallBox<u8>>();
    *v.get(0u8)
}
";
        let mut state = ServerState::new(Box::new(MockDocs));
        let _ = state.open_document(uri.clone(), src.to_string());

        // Document symbols should expose user generic items and never leak monomorphized names.
        let DocumentSymbolResponse::Nested(syms) =
            state.document_symbols(&uri).expect("document symbols")
        else {
            panic!("expected nested document symbols");
        };
        let names: Vec<&str> = syms.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"Box"), "expected Box in outline: {names:?}");
        assert!(
            names.contains(&"SmallBox"),
            "expected SmallBox in outline: {names:?}"
        );
        assert!(
            names.contains(&"clamp_u"),
            "expected clamp_u in outline: {names:?}"
        );
        assert!(
            !names.iter().any(|n| n.contains("__")),
            "synthesized monomorphized names must not appear in outline: {names:?}"
        );

        // Hover on `Box`, `SmallBox`, and `clamp_u` should format generic parameters.
        let hover_text = |line: u32, col: u32| -> String {
            let h = state
                .hover(&uri, Position::new(line, col))
                .expect("expected hover");
            match h.contents {
                lsp_types::HoverContents::Markup(m) => m.value,
                _ => String::new(),
            }
        };
        let box_h = hover_text(0, 7);
        assert!(
            box_h.contains("struct Box<T, const N: u8>"),
            "expected generic struct signature in hover, got: {box_h}"
        );
        let alias_h = hover_text(4, 5);
        assert!(
            alias_h.contains("type SmallBox<T>"),
            "expected generic type alias signature in hover, got: {alias_h}"
        );
        let fn_h = hover_text(6, 3);
        assert!(
            fn_h.contains("fn clamp_u<T>"),
            "expected generic fn signature in hover, got: {fn_h}"
        );
    }

    #[test]
    fn lsp_preserves_last_good_snapshot_and_dot_completion_on_parse_error() {
        let uri = Uri::from_str("file:///tmp/aun_lsp_parse_recovery.aun").unwrap();
        let valid_src = "\
struct Point {
    x: u8,
    y: u8,
}

pub fn main() -> u8 {
    let p: Point = Point { x: 1u8, y: 2u8 };
    p.x
}
";
        let mut state = ServerState::new(Box::new(MockDocs));
        let open_diags = state.open_document(uri.clone(), valid_src.to_string());
        assert!(
            open_diags.iter().all(|p| p.diagnostics.is_empty()),
            "valid file should produce no diagnostics: {open_diags:?}"
        );

        // Simulate user mid-edit typing `p.` which introduces a syntax error.
        let broken_src = "\
struct Point {
    x: u8,
    y: u8,
}

pub fn main() -> u8 {
    let p: Point = Point { x: 1u8, y: 2u8 };
    p.
}
";
        let edit_diags = state.change_document(uri.clone(), broken_src.to_string());
        assert!(
            edit_diags.iter().any(|p| !p.diagnostics.is_empty()),
            "syntax error must still publish diagnostics"
        );

        // Outline and hover must remain populated from the last good snapshot.
        let DocumentSymbolResponse::Nested(syms) =
            state.document_symbols(&uri).expect("document symbols")
        else {
            panic!("expected nested document symbols");
        };
        assert!(
            syms.iter().any(|s| s.name == "Point"),
            "outline must not vanish on parse error: {syms:?}"
        );
        let hover = state.hover(&uri, Position::new(0, 8));
        assert!(
            hover.is_some(),
            "hover must remain available on parse error"
        );

        // Dot completion right after `p.` on line 7 col 6 must still offer `x` and `y`.
        let comp = state
            .completion(&uri, Position::new(7, 6))
            .expect("completion response");
        let labels: Vec<String> = match comp {
            CompletionResponse::Array(items) => items.into_iter().map(|i| i.label).collect(),
            CompletionResponse::List(list) => list.items.into_iter().map(|i| i.label).collect(),
        };
        assert!(
            labels.iter().any(|l| l == "x") && labels.iter().any(|l| l == "y"),
            "dot completion should offer Point fields across syntax error, got: {labels:?}"
        );
    }

    #[test]
    fn rename_and_references_use_semantic_scopes_and_ignore_struct_fields_and_shadowing() {
        let uri = Uri::from_str("file:///tmp/aun_lsp_semantic_rename.aun").unwrap();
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
        let mut state = ServerState::new(Box::new(MockDocs));
        let updates = state.open_document(uri.clone(), src.to_string());
        assert!(
            updates.iter().all(|u| u.diagnostics.is_empty()),
            "unexpected diagnostics: {updates:?}"
        );

        // 1. Renaming param `x` (line 5 col 8) must ONLY touch param `x` (3 occurrences:
        //    decl `x: u8`, value `x` in `Point { x: x }`, and `+% x`).
        //    It must NOT touch `struct Point { x: u8 }`, field label `x:`, `s.x`, or shadowed `let x`.
        let param_edit = state
            .rename(&uri, Position::new(5, 8), "px")
            .expect("rename edit for param x");
        let param_edits = param_edit.changes.unwrap().remove(&uri).unwrap();
        assert_eq!(param_edits.len(), 3, "param_edits: {param_edits:?}");
        assert!(
            param_edits
                .iter()
                .all(|e| e.range.start.line >= 5 && e.range.start.line <= 7),
            "param rename leaked outside param scope: {param_edits:?}"
        );

        // 2. Renaming field `s.x` (line 7 col 14) must ONLY touch `Point.x` (4 occurrences:
        //    decl `x: u8`, struct lit `x: x`, read `s.x`, write `s.x = x`) and NOT local/param `x`.
        let field_edit = state
            .rename(&uri, Position::new(7, 14), "coord_x")
            .expect("rename edit for field x");
        let field_edits = field_edit.changes.unwrap().remove(&uri).unwrap();
        assert_eq!(field_edits.len(), 4, "field_edits: {field_edits:?}");
        let field_lines: Vec<u32> = field_edits.iter().map(|e| e.range.start.line).collect();
        assert_eq!(field_lines, vec![1, 6, 7, 9]);

        // 3. Renaming shadowed local `let x` (line 8 col 8) touches ONLY lines 8, 9 (RHS), 10.
        let shadow_edit = state
            .rename(&uri, Position::new(8, 8), "final_x")
            .expect("rename edit for shadowed x");
        let shadow_edits = shadow_edit.changes.unwrap().remove(&uri).unwrap();
        assert_eq!(shadow_edits.len(), 3, "shadow_edits: {shadow_edits:?}");
        let shadow_lines: Vec<u32> = shadow_edits.iter().map(|e| e.range.start.line).collect();
        assert_eq!(shadow_lines, vec![8, 9, 10]);
    }

    #[test]
    fn inlay_hints_hover_and_dot_completion_use_compiler_inferred_types() {
        let uri = Uri::from_str("file:///tmp/aun_lsp_semantic_types.aun").unwrap();
        let src = "\
struct Vec2 {
    dx: u8,
    dy: u8,
}

fn make_vec(v: u8) -> Vec2 {
    Vec2 { dx: v, dy: v +% 1u8 }
}

pub fn main() -> u8 {
    let v = make_vec(3u8);
    let sum = v.dx +% v.dy;
    sum
}
";
        let mut state = ServerState::new(Box::new(MockDocs));
        let updates = state.open_document(uri.clone(), src.to_string());
        assert!(
            updates.iter().all(|u| u.diagnostics.is_empty()),
            "unexpected diagnostics: {updates:?}"
        );

        // Inlay hints must show compiler-inferred `: Vec2` on `let v` and `: u8` on `let sum`.
        let hints = state
            .inlay_hints(
                &uri,
                lsp_types::Range::new(Position::new(0, 0), Position::new(20, 0)),
            )
            .expect("inlay hints");
        let hint_labels: Vec<String> = hints
            .iter()
            .filter_map(|h| match &h.label {
                lsp_types::InlayHintLabel::String(s) => Some(s.clone()),
                _ => None,
            })
            .collect();
        assert!(
            hint_labels.contains(&": Vec2".to_string()),
            "expected `: Vec2` inlay hint, got: {hint_labels:?}"
        );
        assert!(
            hint_labels.contains(&": u8".to_string()),
            "expected `: u8` inlay hint on binary expression, got: {hint_labels:?}"
        );

        // Hover on `sum` (line 12 col 5) must show real compiler-inferred `let sum: u8`.
        let hover = state.hover(&uri, Position::new(12, 5)).expect("hover sum");
        let HoverContents::Markup(m) = hover.contents else {
            panic!("expected markdown hover");
        };
        assert!(
            m.value.contains("let sum: u8"),
            "expected inferred type on hover, got: {}",
            m.value
        );

        // Mid-edit `v.` on unannotated `let v = make_vec(3u8);` must still complete `dx`/`dy`
        // using the recovered `SemanticModel`.
        let edited = "\
struct Vec2 {
    dx: u8,
    dy: u8,
}

fn make_vec(v: u8) -> Vec2 {
    Vec2 { dx: v, dy: v +% 1u8 }
}

pub fn main() -> u8 {
    let v = make_vec(3u8);
    v.
}
";
        let _ = state.change_document(uri.clone(), edited.to_string());
        let comp = state
            .completion(&uri, Position::new(11, 6))
            .expect("completion on v.");
        let labels: Vec<String> = match comp {
            CompletionResponse::Array(items) => items.into_iter().map(|i| i.label).collect(),
            CompletionResponse::List(list) => list.items.into_iter().map(|i| i.label).collect(),
        };
        assert!(
            labels.contains(&"dx".to_string()) && labels.contains(&"dy".to_string()),
            "expected Vec2 fields for unannotated `v.`, got: {labels:?}"
        );
    }

    #[test]
    fn workspace_disk_and_manifest_cache_reuses_unchanged_sibling_files() {
        let dir = std::env::temp_dir().join(format!("aun_lsp_cache_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("aun.toml"),
            "sources = [\"src/main.aun\", \"src/helper.aun\"]\n",
        )
        .unwrap();
        let main_path = dir.join("src/main.aun");
        let helper_path = dir.join("src/helper.aun");
        let main_src = "pub fn main() -> u8 { helper::add_one(4u8) }\n";
        let helper_src = "pub fn add_one(x: u8) -> u8 { x +% 1u8 }\n";
        std::fs::write(&main_path, main_src).unwrap();
        std::fs::write(&helper_path, helper_src).unwrap();

        let main_uri = position::path_to_uri(&main_path).unwrap();
        let mut state = ServerState::new(Box::new(MockDocs));
        let updates = state.open_document(main_uri.clone(), main_src.to_string());
        assert!(
            updates.iter().all(|u| u.diagnostics.is_empty()),
            "unexpected diagnostics: {updates:?}"
        );
        assert!(
            !state.manifest_cache.is_empty(),
            "expected manifest_cache to be populated"
        );
        assert!(
            !state.disk_file_cache.is_empty(),
            "expected sibling file to be cached in disk_file_cache"
        );

        // Goto-definition on `add_one` inside `main.aun` should jump to `helper.aun`.
        let def = state
            .goto_definition(&main_uri, Position::new(0, 32))
            .expect("cross-file goto definition");
        let GotoDefinitionResponse::Scalar(loc) = def else {
            panic!("expected scalar location");
        };
        assert!(
            loc.uri.as_str().ends_with("helper.aun"),
            "expected helper.aun URI, got: {}",
            loc.uri.as_str()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
