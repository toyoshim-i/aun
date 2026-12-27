//! Aun frontend: lexer, parser, AST, type checker, borrow checker, and IR lowering.

pub mod ast;
pub mod check;
pub mod diag;
pub mod lexer;
pub mod manifest;
pub mod monomorph;
pub mod parser;
pub mod resolve;
pub mod semantic;
mod stdlib;

pub use check::Checker;
pub use diag::{CompileError, Diagnostic, Severity, SourceFile, SourceLocation, SourceMap};
pub use parser::Parser;
pub use semantic::{
    DefId, DefInfo, DefKind, LocalScopeEntry, MemberInfo, MemberKind, ResolvedRef, SemanticModel,
};

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Result of front-end analysis suitable for IDE/LSP consumption.
///
/// Even when diagnostics contain errors, `parsed_files` and `source_map` retain
/// whatever files were successfully parsed so navigation features (outline,
/// go-to-definition, hover) remain available.
#[derive(Debug, Clone)]
pub struct AnalyzedProject {
    pub parsed_files: Vec<ast::File>,
    pub source_map: SourceMap,
    pub diagnostics: Vec<Diagnostic>,
    pub program: Option<aun_ir::IrProgram>,
    pub semantic: SemanticModel,
}

fn read_source_with_overrides(
    path: &Path,
    overrides: &HashMap<PathBuf, String>,
) -> std::io::Result<String> {
    if let Some(s) = overrides.get(path) {
        return Ok(s.clone());
    }
    if let Ok(canon) = std::fs::canonicalize(path)
        && let Some(s) = overrides.get(&canon)
    {
        return Ok(s.clone());
    }
    std::fs::read_to_string(path)
}

fn file_exists_with_overrides(path: &Path, overrides: &HashMap<PathBuf, String>) -> bool {
    if overrides.contains_key(path) || path.is_file() {
        return true;
    }
    std::fs::canonicalize(path)
        .map(|c| overrides.contains_key(&c))
        .unwrap_or(false)
}

/// Analyze one or more `.aun` translation units using optional in-memory file
/// overrides (for unsaved editor buffers). Returns parsed ASTs, `SourceMap`,
/// diagnostics, and (on success) the lowered `IrProgram`.
pub fn analyze_files_with_overrides(
    paths: &[&Path],
    overrides: &HashMap<PathBuf, String>,
    include_cfg_test: bool,
) -> AnalyzedProject {
    let mut source_map = SourceMap::default();
    let mut parsed_files = Vec::new();
    let mut diagnostics = Vec::new();

    if paths.is_empty() {
        diagnostics.push(Diagnostic::error(
            "no input `.aun` files provided",
            aun_ir::Span::default(),
        ));
        return AnalyzedProject {
            parsed_files,
            source_map,
            diagnostics,
            program: None,
            semantic: SemanticModel::default(),
        };
    }

    let mut next_file_id = 1u16;
    let mut units = Vec::with_capacity(paths.len());
    let mut had_parse_error = false;

    let mut cfg = CfgContext {
        include_cfg_test,
        ..Default::default()
    };
    for (idx, &path) in paths.iter().enumerate() {
        let file_id = if idx == 0 {
            0
        } else {
            let fid = next_file_id;
            next_file_id = next_file_id.wrapping_add(1);
            fid
        };
        let src = match read_source_with_overrides(path, overrides) {
            Ok(s) => s,
            Err(e) => {
                diagnostics.push(Diagnostic::error(
                    format!("failed to read `{}`: {e}", path.display()),
                    aun_ir::Span::default(),
                ));
                had_parse_error = true;
                continue;
            }
        };
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let mut stack = vec![canonical];
        let (file, file_diags) = load_and_expand_file_recover(
            file_id,
            &src,
            path,
            true,
            &mut cfg,
            overrides,
            &mut stack,
            &mut next_file_id,
            &mut source_map,
        );
        if !file_diags.is_empty() {
            diagnostics.extend(file_diags);
            had_parse_error = true;
        }
        if !file.items.is_empty() || !had_parse_error {
            parsed_files.push(file.clone());
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unit")
                .to_string();
            units.push((stem, file));
        }
    }

    if units.is_empty() {
        return AnalyzedProject {
            parsed_files,
            source_map,
            diagnostics,
            program: None,
            semantic: SemanticModel::default(),
        };
    }

    let resolved = if units.len() == 1 {
        resolve::resolve_file(units.pop().unwrap().1)
    } else {
        resolve::resolve_units(units)
    };
    let resolved = match resolved.and_then(monomorph::monomorphize_file) {
        Ok(r) => r,
        Err(diags) => {
            if !had_parse_error {
                diagnostics.extend(diags);
            }
            return AnalyzedProject {
                parsed_files,
                source_map,
                diagnostics,
                program: None,
                semantic: SemanticModel::default(),
            };
        }
    };

    let (program, mut semantic, check_diags) = Checker::check_and_lower_with_semantic(&resolved);
    semantic.refine_spans(&source_map);
    if had_parse_error {
        // Keep parser diagnostics authoritative without spamming cascading checker errors,
        // while still returning the recovered partial `SemanticModel`.
        return AnalyzedProject {
            parsed_files,
            source_map,
            diagnostics,
            program: None,
            semantic,
        };
    }

    diagnostics.extend(check_diags);
    let program = program.map(|mut p| {
        p.source_files = source_map.paths();
        p
    });
    AnalyzedProject {
        parsed_files,
        source_map,
        diagnostics,
        program,
        semantic,
    }
}

/// Convenience helper: lex, parse, resolve modules, type/borrow-check, and lower a source string to `IrProgram`.
/// `#[cfg(test)]` items are stripped.
pub fn compile_str(file_id: u16, src: &str) -> Result<aun_ir::IrProgram, Vec<Diagnostic>> {
    compile_str_with_options(file_id, src, false)
}

/// Test-mode variant of [`compile_str`] that retains `#[cfg(test)]` items.
pub fn compile_str_for_test(file_id: u16, src: &str) -> Result<aun_ir::IrProgram, Vec<Diagnostic>> {
    compile_str_with_options(file_id, src, true)
}

fn compile_str_with_options(
    file_id: u16,
    src: &str,
    include_cfg_test: bool,
) -> Result<aun_ir::IrProgram, Vec<Diagnostic>> {
    let mut file = Parser::parse_str(file_id, src)?;
    let mut cfg = CfgContext {
        include_cfg_test,
        ..Default::default()
    };
    cfg.update_from_items(&file.items);
    file.items = filter_cfg(file.items, &cfg)?;
    let resolved = resolve::resolve_file(file)?;
    let resolved = monomorph::monomorphize_file(resolved)?;
    Checker::check_and_lower(&resolved)
}

/// Read, recursively expand `include!("...")` and `mod foo;` directives relative to each file,
/// resolve modules, type/borrow-check, and lower a source file to `(root_source, IrProgram)`.
/// `#[cfg(test)]` items are stripped.
pub fn compile_file(
    path: &std::path::Path,
) -> Result<(String, aun_ir::IrProgram), Vec<Diagnostic>> {
    compile_file_with_options_map(path, false).map_err(|e| e.diagnostics)
}

/// Variant of [`compile_file`] returning a [`CompileError`] with the [`SourceMap`] on failure.
pub fn compile_file_with_map(
    path: &std::path::Path,
) -> Result<(String, aun_ir::IrProgram), CompileError> {
    compile_file_with_options_map(path, false)
}

/// Test-mode variant of [`compile_file`] that retains `#[cfg(test)]` items.
pub fn compile_file_for_test(
    path: &std::path::Path,
) -> Result<(String, aun_ir::IrProgram), Vec<Diagnostic>> {
    compile_file_with_options_map(path, true).map_err(|e| e.diagnostics)
}

fn compile_file_with_options_map(
    path: &std::path::Path,
    include_cfg_test: bool,
) -> Result<(String, aun_ir::IrProgram), CompileError> {
    let mut source_map = SourceMap::default();
    let root_src = std::fs::read_to_string(path).map_err(|e| CompileError {
        diagnostics: vec![Diagnostic::error(
            format!("failed to read `{}`: {e}", path.display()),
            aun_ir::Span::default(),
        )],
        source_map: source_map.clone(),
    })?;
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut stack = vec![canonical];
    let mut next_file_id = 1u16;
    let mut cfg = CfgContext {
        include_cfg_test,
        ..Default::default()
    };
    let file = load_and_expand_file(
        0,
        &root_src,
        path,
        true,
        &mut cfg,
        &mut stack,
        &mut next_file_id,
        &mut source_map,
    )
    .map_err(|diagnostics| CompileError {
        diagnostics,
        source_map: source_map.clone(),
    })?;
    let resolved = resolve::resolve_file(file)
        .and_then(monomorph::monomorphize_file)
        .map_err(|diagnostics| CompileError {
            diagnostics,
            source_map: source_map.clone(),
        })?;
    let mut program = Checker::check_and_lower(&resolved).map_err(|diagnostics| CompileError {
        diagnostics,
        source_map: source_map.clone(),
    })?;
    program.source_files = source_map.paths();
    Ok((root_src, program))
}

/// Compile multiple `.aun` translation units into a single whole-program `IrProgram`
/// (with cross-unit WPO Uchiguri, outlining, `pub fn` exports, and private isolation).
/// `#[cfg(test)]` items are stripped.
pub fn compile_files(
    paths: &[&std::path::Path],
) -> Result<(String, aun_ir::IrProgram), Vec<Diagnostic>> {
    compile_files_with_options_map(paths, false).map_err(|e| e.diagnostics)
}

/// Variant of [`compile_files`] returning a [`CompileError`] with the [`SourceMap`] on failure.
pub fn compile_files_with_map(
    paths: &[&std::path::Path],
) -> Result<(String, aun_ir::IrProgram), CompileError> {
    compile_files_with_options_map(paths, false)
}

/// Test-mode variant of [`compile_files`] that retains `#[cfg(test)]` items.
pub fn compile_files_for_test(
    paths: &[&std::path::Path],
) -> Result<(String, aun_ir::IrProgram), Vec<Diagnostic>> {
    compile_files_with_options_map(paths, true).map_err(|e| e.diagnostics)
}

/// Test-mode variant of [`compile_files_with_map`] that retains `#[cfg(test)]` items.
pub fn compile_files_for_test_with_map(
    paths: &[&std::path::Path],
) -> Result<(String, aun_ir::IrProgram), CompileError> {
    compile_files_with_options_map(paths, true)
}

fn compile_files_with_options_map(
    paths: &[&std::path::Path],
    include_cfg_test: bool,
) -> Result<(String, aun_ir::IrProgram), CompileError> {
    if paths.is_empty() {
        return Err(CompileError {
            diagnostics: vec![Diagnostic::error(
                "no input `.aun` files provided",
                aun_ir::Span::default(),
            )],
            source_map: SourceMap::default(),
        });
    }
    if paths.len() == 1 {
        return compile_file_with_options_map(paths[0], include_cfg_test);
    }
    // Phase 2: read, lex, and parse all top-level input files in parallel while keeping
    // canonical file order for `source_map`, `cfg` propagation, and deterministic diagnostics.
    type ParsedTopResult = Result<(String, ast::File), (String, Vec<Diagnostic>)>;
    let parsed_top: Vec<ParsedTopResult> =
        aun_ir::parallel::par_map_indexed(paths, |idx, &path| {
            let src = std::fs::read_to_string(path).map_err(|e| {
                (
                    String::new(),
                    vec![Diagnostic::error(
                        format!("failed to read `{}`: {e}", path.display()),
                        aun_ir::Span::default(),
                    )],
                )
            })?;
            let file_id = idx as u16;
            let parsed = Parser::parse_str(file_id, &src).map_err(|diags| (src.clone(), diags))?;
            Ok((src, parsed))
        });

    let mut first_src = String::new();
    let mut next_file_id = paths.len() as u16;
    let mut source_map = SourceMap::default();
    let mut cfg = CfgContext {
        include_cfg_test,
        ..Default::default()
    };
    let mut units = Vec::with_capacity(paths.len());
    let empty_overrides = HashMap::new();
    for (idx, (&path, res)) in paths.iter().zip(parsed_top).enumerate() {
        let file_id = idx as u16;
        let (src, parsed) = match res {
            Ok(v) => v,
            Err((err_src, diagnostics)) => {
                if !err_src.is_empty() {
                    source_map.set(file_id, path.to_string_lossy().into_owned(), &err_src);
                }
                return Err(CompileError {
                    diagnostics,
                    source_map,
                });
            }
        };
        if idx == 0 {
            first_src = src.clone();
        }
        source_map.set(file_id, path.to_string_lossy().into_owned(), &src);
        cfg.update_from_items(&parsed.items);
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let mut stack = vec![canonical];
        let expanded_items = expand_items(
            parsed.items,
            path,
            true,
            &mut cfg,
            &empty_overrides,
            &mut stack,
            &mut next_file_id,
            &mut source_map,
        )
        .map_err(|diagnostics| CompileError {
            diagnostics,
            source_map: source_map.clone(),
        })?;
        let filtered = filter_cfg(expanded_items, &cfg).map_err(|diagnostics| CompileError {
            diagnostics,
            source_map: source_map.clone(),
        })?;
        let file = ast::File { items: filtered };
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unit")
            .to_string();
        units.push((stem, file));
    }
    let resolved = resolve::resolve_units(units)
        .and_then(monomorph::monomorphize_file)
        .map_err(|diagnostics| CompileError {
            diagnostics,
            source_map: source_map.clone(),
        })?;
    let mut program = Checker::check_and_lower(&resolved).map_err(|diagnostics| CompileError {
        diagnostics,
        source_map: source_map.clone(),
    })?;
    program.source_files = source_map.paths();
    Ok((first_src, program))
}

#[derive(Debug, Clone, Default)]
struct CfgContext {
    include_cfg_test: bool,
    target_name: Option<String>,
    arch: Option<String>,
    cpu: Option<String>,
}

impl CfgContext {
    fn update_from_items(&mut self, items: &[ast::Item]) {
        for item in items {
            if let ast::Item::Target(t) = item {
                if self.target_name.is_none() {
                    self.target_name = Some(t.name.clone());
                }
                if self.arch.is_none() {
                    self.arch = Some(t.arch.clone());
                }
                if self.cpu.is_none() {
                    self.cpu = t.variant.clone();
                }
            }
        }
    }
}

fn split_cfg_args(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                let seg = s[start..i].trim();
                if !seg.is_empty() {
                    parts.push(seg);
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

fn eval_cfg_expr(expr: &str, cfg: &CfgContext, span: aun_ir::Span) -> Result<bool, Diagnostic> {
    let s = expr.trim();
    if s == "test" {
        return Ok(cfg.include_cfg_test);
    }
    if let Some(inner) = s.strip_prefix("not(").and_then(|r| r.strip_suffix(')')) {
        return Ok(!eval_cfg_expr(inner, cfg, span)?);
    }
    if let Some(inner) = s.strip_prefix("all(").and_then(|r| r.strip_suffix(')')) {
        for part in split_cfg_args(inner) {
            if !eval_cfg_expr(part, cfg, span)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if let Some(inner) = s.strip_prefix("any(").and_then(|r| r.strip_suffix(')')) {
        for part in split_cfg_args(inner) {
            if eval_cfg_expr(part, cfg, span)? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    if let Some((k, v)) = s.split_once('=') {
        let k = k.trim();
        let v = v.trim();
        return match k {
            "arch" => Ok(cfg.arch.as_deref() == Some(v)),
            "cpu" => Ok(cfg.cpu.as_deref() == Some(v)),
            "target" => Ok(cfg.target_name.as_deref() == Some(v)),
            _ => Err(Diagnostic::error(
                format!("unknown `#[cfg(...)]` predicate `{s}`"),
                span,
            )),
        };
    }
    Err(Diagnostic::error(
        format!("invalid `#[cfg(...)]` predicate `{s}`"),
        span,
    ))
}

fn eval_attrs_cfg(attrs: &[ast::Attr], cfg: &CfgContext) -> Result<bool, Diagnostic> {
    for attr in attrs {
        if attr.name != "cfg" {
            continue;
        }
        if attr.args.is_empty() {
            return Err(Diagnostic::error(
                "empty `#[cfg(...)]` attribute",
                attr.span,
            ));
        }
        for arg in &attr.args {
            if !eval_cfg_expr(arg, cfg, attr.span)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn filter_cfg(items: Vec<ast::Item>, cfg: &CfgContext) -> Result<Vec<ast::Item>, Vec<Diagnostic>> {
    let mut out = Vec::with_capacity(items.len());
    let mut diags = Vec::new();
    for item in items {
        match eval_attrs_cfg(item.attrs(), cfg) {
            Ok(false) => continue,
            Ok(true) => {}
            Err(d) => {
                diags.push(d);
                continue;
            }
        }
        match item {
            ast::Item::Mod {
                attrs,
                is_pub,
                name,
                items: Some(inner),
                span,
            } => {
                let inner_filtered = match filter_cfg(inner, cfg) {
                    Ok(v) => v,
                    Err(ds) => {
                        diags.extend(ds);
                        Vec::new()
                    }
                };
                out.push(ast::Item::Mod {
                    attrs,
                    is_pub,
                    name,
                    items: Some(inner_filtered),
                    span,
                });
            }
            ast::Item::Impl(mut imp) => {
                let mut kept = Vec::with_capacity(imp.methods.len());
                for m in imp.methods {
                    match eval_attrs_cfg(&m.attrs, cfg) {
                        Ok(true) => kept.push(m),
                        Ok(false) => {}
                        Err(d) => diags.push(d),
                    }
                }
                imp.methods = kept;
                for ob in &mut imp.on_blocks {
                    let mut kept_m = Vec::with_capacity(ob.methods.len());
                    for m in std::mem::take(&mut ob.methods) {
                        match eval_attrs_cfg(&m.attrs, cfg) {
                            Ok(true) => kept_m.push(m),
                            Ok(false) => {}
                            Err(d) => diags.push(d),
                        }
                    }
                    ob.methods = kept_m;
                }
                out.push(ast::Item::Impl(imp));
            }
            ast::Item::Machine(mut mach) => {
                let mut kept = Vec::with_capacity(mach.methods.len());
                for m in mach.methods {
                    match eval_attrs_cfg(&m.attrs, cfg) {
                        Ok(true) => kept.push(m),
                        Ok(false) => {}
                        Err(d) => diags.push(d),
                    }
                }
                mach.methods = kept;
                for ob in &mut mach.on_blocks {
                    let mut kept_m = Vec::with_capacity(ob.methods.len());
                    for m in std::mem::take(&mut ob.methods) {
                        match eval_attrs_cfg(&m.attrs, cfg) {
                            Ok(true) => kept_m.push(m),
                            Ok(false) => {}
                            Err(d) => diags.push(d),
                        }
                    }
                    ob.methods = kept_m;
                }
                out.push(ast::Item::Machine(mach));
            }
            ast::Item::ExternAsm(mut block) => {
                let mut kept = Vec::with_capacity(block.fns.len());
                for ef in block.fns {
                    match eval_attrs_cfg(&ef.attrs, cfg) {
                        Ok(true) => kept.push(ef),
                        Ok(false) => {}
                        Err(d) => diags.push(d),
                    }
                }
                block.fns = kept;
                out.push(ast::Item::ExternAsm(block));
            }
            other => out.push(other),
        }
    }
    if diags.is_empty() {
        Ok(out)
    } else {
        Err(diags)
    }
}

#[allow(clippy::too_many_arguments)]
fn load_and_expand_file(
    file_id: u16,
    src: &str,
    cur_path: &std::path::Path,
    is_root: bool,
    cfg: &mut CfgContext,
    stack: &mut Vec<std::path::PathBuf>,
    next_file_id: &mut u16,
    source_map: &mut SourceMap,
) -> Result<ast::File, Vec<Diagnostic>> {
    let empty = HashMap::new();
    load_and_expand_file_with_overrides(
        file_id,
        src,
        cur_path,
        is_root,
        cfg,
        &empty,
        stack,
        next_file_id,
        source_map,
    )
}

#[allow(clippy::too_many_arguments)]
fn load_and_expand_file_recover(
    file_id: u16,
    src: &str,
    cur_path: &std::path::Path,
    is_root: bool,
    cfg: &mut CfgContext,
    overrides: &HashMap<PathBuf, String>,
    stack: &mut Vec<std::path::PathBuf>,
    next_file_id: &mut u16,
    source_map: &mut SourceMap,
) -> (ast::File, Vec<Diagnostic>) {
    source_map.set(file_id, cur_path.to_string_lossy().into_owned(), src);
    let (parsed, mut diags) = Parser::parse_str_recover(file_id, src);
    cfg.update_from_items(&parsed.items);
    let items_after_expand = match expand_items(
        parsed.items.clone(),
        cur_path,
        is_root,
        cfg,
        overrides,
        stack,
        next_file_id,
        source_map,
    ) {
        Ok(expanded) => expanded,
        Err(expand_diags) => {
            diags.extend(expand_diags);
            parsed.items
        }
    };
    let filtered = match filter_cfg(items_after_expand.clone(), cfg) {
        Ok(f) => f,
        Err(cfg_diags) => {
            diags.extend(cfg_diags);
            items_after_expand
        }
    };
    (ast::File { items: filtered }, diags)
}

#[allow(clippy::too_many_arguments)]
fn load_and_expand_file_with_overrides(
    file_id: u16,
    src: &str,
    cur_path: &std::path::Path,
    is_root: bool,
    cfg: &mut CfgContext,
    overrides: &HashMap<PathBuf, String>,
    stack: &mut Vec<std::path::PathBuf>,
    next_file_id: &mut u16,
    source_map: &mut SourceMap,
) -> Result<ast::File, Vec<Diagnostic>> {
    source_map.set(file_id, cur_path.to_string_lossy().into_owned(), src);
    let parsed = Parser::parse_str(file_id, src)?;
    cfg.update_from_items(&parsed.items);
    let expanded_items = expand_items(
        parsed.items,
        cur_path,
        is_root,
        cfg,
        overrides,
        stack,
        next_file_id,
        source_map,
    )?;
    let filtered = filter_cfg(expanded_items, cfg)?;
    Ok(ast::File { items: filtered })
}

fn resolve_mod_candidates(
    cur_path: &std::path::Path,
    is_root: bool,
    name: &str,
) -> Vec<std::path::PathBuf> {
    let base_dir = cur_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let file_name = cur_path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let stem = cur_path.file_stem().and_then(|s| s.to_str()).unwrap_or("");

    let mut cands = Vec::new();
    if !is_root && file_name != "mod.aun" && !stem.is_empty() {
        cands.push(base_dir.join(stem).join(format!("{name}.aun")));
        cands.push(base_dir.join(stem).join(name).join("mod.aun"));
    }
    cands.push(base_dir.join(format!("{name}.aun")));
    cands.push(base_dir.join(name).join("mod.aun"));
    cands
}

#[allow(clippy::too_many_arguments)]
fn expand_items(
    items: Vec<ast::Item>,
    cur_path: &std::path::Path,
    is_root: bool,
    cfg: &mut CfgContext,
    overrides: &HashMap<PathBuf, String>,
    stack: &mut Vec<std::path::PathBuf>,
    next_file_id: &mut u16,
    source_map: &mut SourceMap,
) -> Result<Vec<ast::Item>, Vec<Diagnostic>> {
    let base_dir = cur_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let mut expanded_items = Vec::with_capacity(items.len());
    for item in items {
        if !eval_attrs_cfg(item.attrs(), cfg).map_err(|d| vec![d])? {
            continue;
        }
        match item {
            ast::Item::Include { path: rel, span } => {
                let inc_path = base_dir.join(&rel);
                let canon = std::fs::canonicalize(&inc_path).unwrap_or_else(|_| inc_path.clone());
                if stack.contains(&canon) {
                    return Err(vec![Diagnostic::error(
                        format!("cyclic include detected: `{}`", inc_path.display()),
                        span,
                    )]);
                }
                let inc_src = read_source_with_overrides(&inc_path, overrides).map_err(|e| {
                    vec![Diagnostic::error(
                        format!("failed to include `{}`: {e}", inc_path.display()),
                        span,
                    )]
                })?;
                let child_id = *next_file_id;
                *next_file_id = next_file_id.wrapping_add(1);
                stack.push(canon);
                let child_file = load_and_expand_file_with_overrides(
                    child_id,
                    &inc_src,
                    &inc_path,
                    is_root,
                    cfg,
                    overrides,
                    stack,
                    next_file_id,
                    source_map,
                )?;
                stack.pop();
                expanded_items.extend(child_file.items);
            }
            ast::Item::Mod {
                attrs,
                is_pub,
                name,
                items: None,
                span,
            } => {
                let cands = resolve_mod_candidates(cur_path, is_root, &name);
                let Some(mod_path) = cands
                    .iter()
                    .find(|p| file_exists_with_overrides(p, overrides))
                    .cloned()
                else {
                    let tried: Vec<String> =
                        cands.iter().map(|p| p.display().to_string()).collect();
                    return Err(vec![Diagnostic::error(
                        format!(
                            "file not found for module `{name}` (tried: {})",
                            tried.join(", ")
                        ),
                        span,
                    )]);
                };
                let canon = std::fs::canonicalize(&mod_path).unwrap_or_else(|_| mod_path.clone());
                if stack.contains(&canon) {
                    return Err(vec![Diagnostic::error(
                        format!(
                            "cyclic module dependency detected: `{}`",
                            mod_path.display()
                        ),
                        span,
                    )]);
                }
                let mod_src = read_source_with_overrides(&mod_path, overrides).map_err(|e| {
                    vec![Diagnostic::error(
                        format!("failed to read module `{}`: {e}", mod_path.display()),
                        span,
                    )]
                })?;
                let child_id = *next_file_id;
                *next_file_id = next_file_id.wrapping_add(1);
                stack.push(canon);
                let child_file = load_and_expand_file_with_overrides(
                    child_id,
                    &mod_src,
                    &mod_path,
                    false,
                    cfg,
                    overrides,
                    stack,
                    next_file_id,
                    source_map,
                )?;
                stack.pop();
                expanded_items.push(ast::Item::Mod {
                    attrs,
                    is_pub,
                    name,
                    items: Some(child_file.items),
                    span,
                });
            }
            ast::Item::Mod {
                attrs,
                is_pub,
                name,
                items: Some(inner),
                span,
            } => {
                let inner_expanded = expand_items(
                    inner,
                    cur_path,
                    false,
                    cfg,
                    overrides,
                    stack,
                    next_file_id,
                    source_map,
                )?;
                expanded_items.push(ast::Item::Mod {
                    attrs,
                    is_pub,
                    name,
                    items: Some(inner_expanded),
                    span,
                });
            }
            other => expanded_items.push(other),
        }
    }
    Ok(expanded_items)
}

#[cfg(test)]
mod const_reference_tests {
    use super::compile_str;

    fn init_of(prog: &aun_ir::IrProgram, name: &str) -> Vec<u8> {
        prog.globals
            .iter()
            .find(|g| g.name == name)
            .unwrap()
            .init
            .clone()
    }

    #[test]
    fn aggregate_consts_can_refer_to_other_aggregate_consts() {
        // `LIST` and `WRAP` refer to consts declared both before and after them.
        let src = "struct P { a: u8, b: u8 }\n\
            struct W { p: P, tail: [u8; 2] }\n\
            const Z: P = P { a: 1u8, b: 2u8 };\n\
            const LIST: [P; 3] = [Z, LATE, Z];\n\
            const FILL: [P; 2] = [Z; 2];\n\
            const WRAP: W = W { p: LATE, tail: BYTES };\n\
            const LATE: P = P { a: 3u8, b: 4u8 };\n\
            const BYTES: [u8; 2] = [5u8, 6u8];\n\
            pub fn main() {}\n";
        let prog = compile_str(0, src).expect("front");
        assert_eq!(init_of(&prog, "LIST"), [1, 2, 3, 4, 1, 2]);
        assert_eq!(init_of(&prog, "FILL"), [1, 2, 1, 2]);
        assert_eq!(init_of(&prog, "WRAP"), [3, 4, 5, 6]);
    }

    #[test]
    fn aggregate_const_cycles_and_type_mismatches_are_rejected() {
        let cycle = "struct P { a: u8 }\nconst A: P = B;\nconst B: P = A;\npub fn main() {}\n";
        assert!(compile_str(0, cycle).is_err());
        let mismatch = "struct P { a: u8 }\nstruct Q { a: u8 }\n\
            const A: P = P { a: 1u8 };\nconst B: Q = A;\npub fn main() {}\n";
        assert!(compile_str(0, mismatch).is_err());
    }

    #[test]
    fn cfg_arch_cpu_target_and_combinators_filter_items() {
        let arm_src = r#"
            target rp2350b_fc : arm(cortex_m33) {
                space flash : rom @ 0x10000000..0x10010000;
                space sram  : ram @ 0x20000000..0x20010000;
            }
            #[cfg(cpu = "cortex_m33")]
            const VAL_CPU: u8 = 11u8;
            #[cfg(not(cpu = "cortex_m33"))]
            const VAL_CPU: u8 = 99u8;

            #[cfg(all(arch = "arm", target = "rp2350b_fc"))]
            const VAL_BOARD: u8 = 22u8;
            #[cfg(not(all(arch = "arm", target = "rp2350b_fc")))]
            const VAL_BOARD: u8 = 88u8;

            #[cfg(any(arch = "aarch64", arch = "z80"))]
            fn should_be_stripped() -> u8 { undefined_symbol_never_checked() }

            #[cfg(arch = "aarch64")]
            mod nonexistent_file_never_loaded;

            pub fn main() -> u8 {
                VAL_CPU + VAL_BOARD
            }
        "#;
        let prog = compile_str(0, arm_src).expect("arm cfg compile");
        assert!(
            prog.functions
                .iter()
                .all(|f| f.name != "should_be_stripped")
        );

        let aarch64_src = r#"
            target macos_host : aarch64 {
                space code : rom @ 0x1000..0x8000;
                space ram  : ram @ 0x8000..0xF000;
            }
            #[cfg(cpu = "cortex_m33")]
            const VAL_CPU: u8 = 11u8;
            #[cfg(not(cpu = "cortex_m33"))]
            const VAL_CPU: u8 = 99u8;

            #[cfg(any(arch = "arm", arch = "aarch64"))]
            pub fn main() -> u8 { VAL_CPU }
        "#;
        let prog2 = compile_str(0, aarch64_src).expect("aarch64 cfg compile");
        assert!(prog2.functions.iter().any(|f| f.name == "main"));
    }

    #[test]
    fn cfg_disabled_external_mod_skips_file_loading() {
        let mut overrides = std::collections::HashMap::new();
        let root = std::path::PathBuf::from("/virtual/root.aun");
        overrides.insert(
            root.clone(),
            r#"
                target pico2_eval : arm(cortex_m33) {
                    space flash : rom @ 0x10000000..0x10010000;
                    space sram  : ram @ 0x20000000..0x20010000;
                }
                #[cfg(target = "rp2350b_fc")]
                mod only_on_fc_missing;

                pub fn main() {}
            "#
            .to_string(),
        );
        let analyzed = super::analyze_files_with_overrides(&[root.as_path()], &overrides, false);
        assert!(
            analyzed.diagnostics.is_empty(),
            "unexpected diagnostics: {:?}",
            analyzed.diagnostics
        );
        assert!(analyzed.program.is_some());
    }
}
