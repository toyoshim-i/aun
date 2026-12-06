use std::fs;
use std::path::{Path, PathBuf};

pub(crate) fn resolve_asm_include(base_dir: &Path, include_dirs: &[PathBuf], rel: &str) -> PathBuf {
    let direct = base_dir.join(rel);
    if direct.is_file() {
        return direct;
    }
    for dir in include_dirs {
        let candidate = dir.join(rel);
        if candidate.is_file() {
            return candidate;
        }
    }
    direct
}

pub(crate) fn load_external_asm_recursive(
    path: &Path,
    include_dirs: &[PathBuf],
    stack: &mut Vec<PathBuf>,
) -> Result<String, String> {
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if stack.contains(&canon) {
        return Err(format!(
            "cyclic `.include` in assembly: `{}`",
            path.display()
        ));
    }
    let src = fs::read_to_string(path)
        .map_err(|e| format!("failed to read assembly `{}`: {e}", path.display()))?;
    let base_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    stack.push(canon);
    let mut out = String::with_capacity(src.len());
    for raw in src.lines() {
        let code = raw.split(';').next().unwrap_or("").trim();
        let mut parts = code.splitn(2, |c: char| c.is_whitespace());
        let head = parts.next().unwrap_or("");
        let tail = parts.next().unwrap_or("").trim();
        if head.eq_ignore_ascii_case(".include") || head.eq_ignore_ascii_case("include") {
            let rel = tail.trim().trim_matches(|c| c == '"' || c == '\'');
            if rel.is_empty() {
                stack.pop();
                return Err(format!(
                    "invalid `.include` directive in `{}`: `{raw}`",
                    path.display()
                ));
            }
            let inc_path = resolve_asm_include(base_dir, include_dirs, rel);
            let inc_text = load_external_asm_recursive(&inc_path, include_dirs, stack)?;
            out.push_str(&inc_text);
            if !inc_text.ends_with('\n') {
                out.push('\n');
            }
        } else {
            out.push_str(raw);
            out.push('\n');
        }
    }
    stack.pop();
    Ok(out)
}

pub(crate) fn load_external_asm(path: &Path, include_dirs: &[PathBuf]) -> Result<String, String> {
    let mut stack = Vec::new();
    load_external_asm_recursive(path, include_dirs, &mut stack)
}
