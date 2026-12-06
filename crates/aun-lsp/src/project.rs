//! Project root (`aun.toml`) discovery and source list parsing.

use std::fs;
use std::path::{Path, PathBuf};

/// Discover the compilation unit roots for a given `.aun` file.
///
/// Walks upward from `file_path` looking for an `aun.toml` manifest. If found
/// and its `sources` list contains `file_path` (or is non-empty within the same
/// directory tree), returns all `.aun` source paths declared in `aun.toml` so
/// cross-file analysis works seamlessly. Otherwise returns `[file_path]`.
pub fn resolve_project_sources(file_path: &Path) -> Vec<PathBuf> {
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
                return sources;
            }
            // Also check if target is a submodule inside the project directory
            // (e.g. referenced via `mod foo;` or `include!("...")`).
            let canon_dir = fs::canonicalize(cur).unwrap_or_else(|_| cur.to_path_buf());
            if canon_target.starts_with(&canon_dir) {
                return sources;
            }
        }
        dir = cur.parent();
    }
    vec![file_path.to_path_buf()]
}

fn strip_toml_comment(line: &str) -> &str {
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

fn extract_toml_string_list(rhs: &str) -> Vec<String> {
    let inner = rhs.trim().trim_start_matches('[').trim_end_matches(']');
    let mut out = Vec::new();
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '"' {
            let mut s = String::new();
            for c in chars.by_ref() {
                if c == '"' {
                    break;
                }
                s.push(c);
            }
            if !s.is_empty() {
                out.push(s);
            }
        }
    }
    out
}

fn parse_aun_toml_sources(manifest_path: &Path) -> Option<Vec<PathBuf>> {
    let text = fs::read_to_string(manifest_path).ok()?;
    let base_dir = manifest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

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
        for ch in stripped.chars() {
            match ch {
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

    let mut section = String::new();
    let mut sources = Vec::new();
    for stmt in statements {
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
                let s = rhs_trim.trim_matches('"');
                if s.ends_with(".aun") {
                    sources.push(base_dir.join(s));
                }
            }
        }
    }
    Some(sources)
}
