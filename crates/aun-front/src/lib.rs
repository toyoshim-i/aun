//! Aun frontend: lexer, parser, AST, type checker, borrow checker, and IR lowering.

pub mod ast;
pub mod check;
pub mod diag;
pub mod lexer;
pub mod parser;
pub mod resolve;

pub use check::Checker;
pub use diag::{CompileError, Diagnostic, Severity, SourceFile, SourceLocation, SourceMap};
pub use parser::Parser;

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
        };
    }

    let mut next_file_id = 1u16;
    let mut units = Vec::with_capacity(paths.len());
    let mut had_parse_error = false;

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
        match load_and_expand_file_with_overrides(
            file_id,
            &src,
            path,
            (true, include_cfg_test),
            overrides,
            &mut stack,
            &mut next_file_id,
            &mut source_map,
        ) {
            Ok(file) => {
                parsed_files.push(file.clone());
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unit")
                    .to_string();
                units.push((stem, file));
            }
            Err(diags) => {
                diagnostics.extend(diags);
                had_parse_error = true;
            }
        }
    }

    if had_parse_error {
        return AnalyzedProject {
            parsed_files,
            source_map,
            diagnostics,
            program: None,
        };
    }

    let resolved = if units.len() == 1 {
        resolve::resolve_file(units.pop().unwrap().1)
    } else {
        resolve::resolve_units(units)
    };
    let resolved = match resolved {
        Ok(r) => r,
        Err(diags) => {
            diagnostics.extend(diags);
            return AnalyzedProject {
                parsed_files,
                source_map,
                diagnostics,
                program: None,
            };
        }
    };

    match Checker::check_and_lower(&resolved) {
        Ok(mut program) => {
            program.source_files = source_map.paths();
            AnalyzedProject {
                parsed_files,
                source_map,
                diagnostics,
                program: Some(program),
            }
        }
        Err(diags) => {
            diagnostics.extend(diags);
            AnalyzedProject {
                parsed_files,
                source_map,
                diagnostics,
                program: None,
            }
        }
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
    file.items = filter_cfg_test(file.items, include_cfg_test);
    let resolved = resolve::resolve_file(file)?;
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
    let file = load_and_expand_file(
        0,
        &root_src,
        path,
        (true, include_cfg_test),
        &mut stack,
        &mut next_file_id,
        &mut source_map,
    )
    .map_err(|diagnostics| CompileError {
        diagnostics,
        source_map: source_map.clone(),
    })?;
    let resolved = resolve::resolve_file(file).map_err(|diagnostics| CompileError {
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
    let mut first_src = String::new();
    let mut next_file_id = 1u16;
    let mut source_map = SourceMap::default();
    let mut units = Vec::with_capacity(paths.len());
    for (idx, &path) in paths.iter().enumerate() {
        let src = std::fs::read_to_string(path).map_err(|e| CompileError {
            diagnostics: vec![Diagnostic::error(
                format!("failed to read `{}`: {e}", path.display()),
                aun_ir::Span::default(),
            )],
            source_map: source_map.clone(),
        })?;
        let file_id = if idx == 0 {
            first_src = src.clone();
            0
        } else {
            let fid = next_file_id;
            next_file_id = next_file_id.wrapping_add(1);
            fid
        };
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let mut stack = vec![canonical];
        let file = load_and_expand_file(
            file_id,
            &src,
            path,
            (true, include_cfg_test),
            &mut stack,
            &mut next_file_id,
            &mut source_map,
        )
        .map_err(|diagnostics| CompileError {
            diagnostics,
            source_map: source_map.clone(),
        })?;
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unit")
            .to_string();
        units.push((stem, file));
    }
    let resolved = resolve::resolve_units(units).map_err(|diagnostics| CompileError {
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

fn filter_cfg_test(items: Vec<ast::Item>, include_cfg_test: bool) -> Vec<ast::Item> {
    if include_cfg_test {
        return items;
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if item.is_cfg_test() {
            continue;
        }
        match item {
            ast::Item::Mod {
                attrs,
                is_pub,
                name,
                items: Some(inner),
                span,
            } => {
                out.push(ast::Item::Mod {
                    attrs,
                    is_pub,
                    name,
                    items: Some(filter_cfg_test(inner, false)),
                    span,
                });
            }
            ast::Item::ExternAsm(mut block) => {
                block.fns.retain(|ef| {
                    !ef.attrs
                        .iter()
                        .any(|a| a.name == "cfg" && a.args.iter().any(|arg| arg == "test"))
                });
                out.push(ast::Item::ExternAsm(block));
            }
            other => out.push(other),
        }
    }
    out
}

fn load_and_expand_file(
    file_id: u16,
    src: &str,
    cur_path: &std::path::Path,
    (is_root, include_cfg_test): (bool, bool),
    stack: &mut Vec<std::path::PathBuf>,
    next_file_id: &mut u16,
    source_map: &mut SourceMap,
) -> Result<ast::File, Vec<Diagnostic>> {
    let empty = HashMap::new();
    load_and_expand_file_with_overrides(
        file_id,
        src,
        cur_path,
        (is_root, include_cfg_test),
        &empty,
        stack,
        next_file_id,
        source_map,
    )
}

#[allow(clippy::too_many_arguments)]
fn load_and_expand_file_with_overrides(
    file_id: u16,
    src: &str,
    cur_path: &std::path::Path,
    (is_root, include_cfg_test): (bool, bool),
    overrides: &HashMap<PathBuf, String>,
    stack: &mut Vec<std::path::PathBuf>,
    next_file_id: &mut u16,
    source_map: &mut SourceMap,
) -> Result<ast::File, Vec<Diagnostic>> {
    source_map.set(file_id, cur_path.to_string_lossy().into_owned(), src);
    let parsed = Parser::parse_str(file_id, src)?;
    let filtered = filter_cfg_test(parsed.items, include_cfg_test);
    let expanded_items = expand_items(
        filtered,
        cur_path,
        is_root,
        include_cfg_test,
        overrides,
        stack,
        next_file_id,
        source_map,
    )?;
    Ok(ast::File {
        items: expanded_items,
    })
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
    include_cfg_test: bool,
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
                    (is_root, include_cfg_test),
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
                    (false, include_cfg_test),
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
                    include_cfg_test,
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
}
