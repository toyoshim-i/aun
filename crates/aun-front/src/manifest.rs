//! Shared `aun.toml` manifest parsing and project source discovery.
//!
//! Used by both `aun-cli` (build/test configuration) and `aun-lsp` (multi-file
//! project discovery) so TOML comment stripping, multiline array joining, string
//! extraction, and `sources` resolution share a single implementation.

use std::fs;
use std::path::{Path, PathBuf};

/// Strips `# ...` comments outside quoted strings and trims surrounding whitespace.
pub fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return line[..idx].trim(),
            _ => {}
        }
    }
    line.trim()
}

/// Extracts quoted strings from a `[...]` TOML string array literal.
pub fn extract_toml_string_list(rhs: &str) -> Vec<String> {
    let inner = rhs.trim().trim_start_matches('[').trim_end_matches(']');
    let mut out = Vec::new();
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '"' {
            let mut s = String::new();
            let mut esc = false;
            for c in chars.by_ref() {
                if esc {
                    s.push(c);
                    esc = false;
                } else if c == '\\' {
                    esc = true;
                } else if c == '"' {
                    break;
                } else {
                    s.push(c);
                }
            }
            if !s.is_empty() {
                out.push(s);
            }
        }
    }
    out
}

/// Extracts a single double- or single-quoted TOML string scalar.
pub fn extract_toml_string(rhs: &str) -> Option<String> {
    let t = rhs.trim();
    let quote = if t.starts_with('"') && t.ends_with('"') && t.len() >= 2 {
        '"'
    } else if t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2 {
        '\''
    } else {
        return None;
    };
    let inner = &t[1..t.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut esc = false;
    for ch in inner.chars() {
        if esc {
            out.push(ch);
            esc = false;
        } else if quote == '"' && ch == '\\' {
            esc = true;
        } else {
            out.push(ch);
        }
    }
    Some(out)
}

/// Joins comment-stripped TOML lines across multiline `[...]` arrays into logical statements.
pub fn join_toml_statements(text: &str) -> Vec<String> {
    let mut statements = Vec::new();
    let mut pending = String::new();
    let mut bracket_depth = 0usize;
    for raw in text.lines() {
        let stripped = strip_toml_comment(raw);
        if stripped.is_empty() {
            continue;
        }
        if !pending.is_empty() {
            pending.push(' ');
        }
        pending.push_str(stripped);
        let mut in_quotes = false;
        let mut esc = false;
        for ch in stripped.chars() {
            if esc {
                esc = false;
                continue;
            }
            match ch {
                '\\' if in_quotes => esc = true,
                '"' => in_quotes = !in_quotes,
                '[' if !in_quotes => bracket_depth += 1,
                ']' if !in_quotes => bracket_depth = bracket_depth.saturating_sub(1),
                _ => {}
            }
        }
        if bracket_depth == 0 {
            statements.push(std::mem::take(&mut pending));
        }
    }
    if !pending.is_empty() {
        statements.push(pending);
    }
    statements
}

/// Parses `.aun` source paths declared in an `aun.toml` manifest (`sources`/`source`
/// at root, `[project]`, or `[build]`).
pub fn parse_aun_toml_sources(manifest_path: &Path) -> Option<Vec<PathBuf>> {
    let text = fs::read_to_string(manifest_path).ok()?;
    let base_dir = manifest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    let mut section = String::new();
    let mut sources = Vec::new();
    for stmt in join_toml_statements(&text) {
        let trimmed = stmt.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            section = trimmed[1..trimmed.len() - 1].trim().to_string();
            continue;
        }
        if !section.is_empty() && section != "project" && section != "build" {
            continue;
        }
        if let Some((lhs, rhs)) = trimmed.split_once('=')
            && matches!(lhs.trim(), "sources" | "source")
        {
            let rhs_trim = rhs.trim();
            if rhs_trim.starts_with('[') {
                for s in extract_toml_string_list(rhs_trim) {
                    if s.ends_with(".aun") {
                        sources.push(base_dir.join(s));
                    }
                }
            } else {
                let s = extract_toml_string(rhs_trim)
                    .unwrap_or_else(|| rhs_trim.trim_matches('"').to_string());
                if s.ends_with(".aun") {
                    sources.push(base_dir.join(s));
                }
            }
        }
    }
    Some(sources)
}

/// Walks upward from `file_path` looking for an `aun.toml` manifest and returns the
/// project's `.aun` root source paths (or `[file_path]` if standalone).
pub fn resolve_project_sources(file_path: &Path) -> Vec<PathBuf> {
    resolve_project_sources_with_manifest(file_path).0
}

/// Like [`resolve_project_sources`], also returning the discovered `aun.toml` path (if any)
/// so callers such as `aun-lsp` can cache project layouts by manifest mtime.
pub fn resolve_project_sources_with_manifest(file_path: &Path) -> (Vec<PathBuf>, Option<PathBuf>) {
    let canon_target = fs::canonicalize(file_path).unwrap_or_else(|_| file_path.to_path_buf());
    let mut dir = file_path.parent();
    while let Some(cur) = dir {
        let manifest = cur.join("aun.toml");
        if manifest.is_file()
            && let Some(sources) = parse_aun_toml_sources(&manifest)
            && !sources.is_empty()
        {
            let contains_target = sources.iter().any(|p| {
                let c = fs::canonicalize(p).unwrap_or_else(|_| p.clone());
                c == canon_target
            });
            if contains_target {
                return (sources, Some(manifest));
            }
            let canon_dir = fs::canonicalize(cur).unwrap_or_else(|_| cur.to_path_buf());
            if canon_target.starts_with(&canon_dir) {
                return (sources, Some(manifest));
            }
        }
        dir = cur.parent();
    }
    (vec![file_path.to_path_buf()], None)
}
