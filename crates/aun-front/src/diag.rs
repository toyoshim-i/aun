//! Compiler diagnostics with source spans and source-map rendering.

use aun_ir::Span;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub severity: Severity,
    pub message: String,
    pub span: Span,
}

/// A loaded source file tracked by `SourceMap` (indexed by `Span::file_id`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SourceFile {
    pub path: String,
    pub src: String,
}

/// Maps `Span::file_id` back to the original file path and source text
/// (covering root files, `include!("...")` files, and `mod` files).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SourceMap {
    pub files: Vec<SourceFile>,
}

/// Resolved 1-based line/column and source line slice for a diagnostic `Span`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceLocation<'a> {
    pub path: &'a str,
    pub line: usize,
    pub col: usize,
    pub end_line: usize,
    pub end_col: usize,
    pub line_text: &'a str,
    /// Leading prefix of `line_text` before `span.start` (for tab-preserving alignment).
    pub line_prefix: &'a str,
    /// Number of characters to underline on `line_text` (>= 1).
    pub caret_len: usize,
}

/// Frontend compilation error carrying both diagnostics and the `SourceMap`
/// needed to render `path:line:col` and source excerpts.
#[derive(Debug, Clone)]
pub struct CompileError {
    pub diagnostics: Vec<Diagnostic>,
    pub source_map: SourceMap,
}

fn clamp_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn offset_to_line_col_utf8(src: &str, byte_offset: usize) -> (usize, usize) {
    let clamped = clamp_char_boundary(src, byte_offset);
    let prefix = &src[..clamped];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
    let line_start = prefix.rfind('\n').map_or(0, |nl| nl + 1);
    let col = src[line_start..clamped].chars().count() + 1;
    (line, col)
}

impl SourceMap {
    pub fn set(&mut self, file_id: u16, path: impl Into<String>, src: impl Into<String>) {
        let idx = file_id as usize;
        if self.files.len() <= idx {
            self.files.resize_with(idx + 1, SourceFile::default);
        }
        self.files[idx] = SourceFile {
            path: path.into(),
            src: src.into(),
        };
    }

    pub fn get(&self, file_id: u16) -> Option<&SourceFile> {
        let f = self.files.get(file_id as usize)?;
        if f.path.is_empty() && f.src.is_empty() {
            None
        } else {
            Some(f)
        }
    }

    pub fn paths(&self) -> Vec<String> {
        self.files.iter().map(|f| f.path.clone()).collect()
    }

    pub fn locate(&self, span: Span) -> Option<SourceLocation<'_>> {
        let file = self.get(span.file_id)?;
        let src = file.src.as_str();
        let start = clamp_char_boundary(src, span.start as usize);
        let end = clamp_char_boundary(src, (span.end as usize).max(start));
        let (line, col) = offset_to_line_col_utf8(src, start);
        let (end_line, end_col) = offset_to_line_col_utf8(src, end);
        let line_start = src[..start].rfind('\n').map_or(0, |nl| nl + 1);
        let raw_line_end = src[start..]
            .find('\n')
            .map_or(src.len(), |rel| start + rel);
        let line_text = src[line_start..raw_line_end].trim_end_matches('\r');
        let line_prefix = &src[line_start..start.min(line_start + line_text.len())];
        let span_end_in_line = end.min(line_start + line_text.len());
        let caret_len = if span_end_in_line > start {
            src[start..span_end_in_line].chars().count().max(1)
        } else {
            1
        };
        Some(SourceLocation {
            path: file.path.as_str(),
            line,
            col,
            end_line,
            end_col,
            line_text,
            line_prefix,
            caret_len,
        })
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

impl Diagnostic {
    pub fn error(message: impl Into<String>, span: Span) -> Self {
        Self {
            severity: Severity::Error,
            message: message.into(),
            span,
        }
    }

    pub fn warning(message: impl Into<String>, span: Span) -> Self {
        Self {
            severity: Severity::Warning,
            message: message.into(),
            span,
        }
    }

    /// Rust-style human diagnostic with `path:line:col` and a source line caret excerpt.
    pub fn render_pretty(&self, map: &SourceMap) -> String {
        let level = self.severity.as_str();
        let Some(loc) = map.locate(self.span) else {
            if self.span == Span::default() {
                return format!("{level}: {}", self.message);
            }
            return self.to_string();
        };
        let line_num = loc.line.to_string();
        let pad = " ".repeat(line_num.len());
        let caret_pad: String = loc
            .line_prefix
            .chars()
            .map(|c| if c == '\t' { '\t' } else { ' ' })
            .collect();
        let carets = "^".repeat(loc.caret_len);
        format!(
            "{level}: {}\n{pad} --> {}:{}:{}\n{pad} |\n{line_num} | {}\n{pad} | {caret_pad}{carets}",
            self.message, loc.path, loc.line, loc.col, loc.line_text
        )
    }

    /// GCC-style single-line diagnostic (`path:line:col: error: message`).
    pub fn render_short(&self, map: &SourceMap) -> String {
        let level = self.severity.as_str();
        let Some(loc) = map.locate(self.span) else {
            if self.span == Span::default() {
                return format!("{level}: {}", self.message);
            }
            return self.to_string();
        };
        format!(
            "{}:{}:{}: {level}: {}",
            loc.path, loc.line, loc.col, self.message
        )
    }

    /// Machine-readable single-line JSON diagnostic (NDJSON).
    pub fn render_json(&self, map: &SourceMap) -> String {
        let level = self.severity.as_str();
        let msg = json_escape(&self.message);
        if let Some(loc) = map.locate(self.span) {
            format!(
                "{{\"severity\":\"{level}\",\"message\":\"{msg}\",\"file\":\"{}\",\"line\":{},\"col\":{},\"end_line\":{},\"end_col\":{},\"byte_start\":{},\"byte_end\":{}}}",
                json_escape(loc.path),
                loc.line,
                loc.col,
                loc.end_line,
                loc.end_col,
                self.span.start,
                self.span.end
            )
        } else {
            format!(
                "{{\"severity\":\"{level}\",\"message\":\"{msg}\",\"file\":null,\"line\":null,\"col\":null,\"end_line\":null,\"end_col\":null,\"byte_start\":{},\"byte_end\":{}}}",
                self.span.start, self.span.end
            )
        }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let level = self.severity.as_str();
        write!(
            f,
            "{level}[file {}:{}..{}]: {}",
            self.span.file_id, self.span.start, self.span.end, self.message
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::compile_file_with_map;

    #[test]
    fn issue162_diagnostics_report_path_line_col_and_excerpt_across_include_and_mod() {
        let tmp = std::env::temp_dir().join(format!(
            "aun_front_issue162_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(tmp.join("sub")).unwrap();
        let inc_path = tmp.join("sub/raw_inc.aun");
        let mod_path = tmp.join("helper_mod.aun");
        let root_path = tmp.join("main.aun");

        std::fs::write(
            &inc_path,
            "fn touch_hw() {\n    let x: u8 = 1u8;\n    mem_write_u8(0xC000u16, x);\n}\n",
        )
        .unwrap();
        std::fs::write(
            &mod_path,
            "pub fn bad_mod() {\n    mem_write_u8(0xC001u16, 2u8);\n}\n",
        )
        .unwrap();
        std::fs::write(
            &root_path,
            "include!(\"sub/raw_inc.aun\");\nmod helper_mod;\npub fn main() {\n    touch_hw();\n    helper_mod::bad_mod();\n}\n",
        )
        .unwrap();

        let err = compile_file_with_map(&root_path).expect_err("expected unsafe errors");
        assert_eq!(err.diagnostics.len(), 2, "diags: {:?}", err.diagnostics);

        let pretty_all: Vec<String> = err
            .diagnostics
            .iter()
            .map(|d| d.render_pretty(&err.source_map))
            .collect();
        let short_all: Vec<String> = err
            .diagnostics
            .iter()
            .map(|d| d.render_short(&err.source_map))
            .collect();
        let json_all: Vec<String> = err
            .diagnostics
            .iter()
            .map(|d| d.render_json(&err.source_map))
            .collect();

        // Diagnostic 0: inside include!("sub/raw_inc.aun") line 3 col 5
        assert!(
            pretty_all[0].contains("raw_inc.aun:3:5")
                && pretty_all[0].contains("3 |     mem_write_u8(0xC000u16, x);")
                && pretty_all[0].contains("^^^^^^^^^^^^^^^^^^^^^^^^^^"),
            "unexpected pretty[0]:\n{}",
            pretty_all[0]
        );
        assert!(
            short_all[0].contains("raw_inc.aun:3:5: error:"),
            "unexpected short[0]: {}",
            short_all[0]
        );
        assert!(
            json_all[0].contains("\"line\":3,\"col\":5")
                && json_all[0].contains("raw_inc.aun"),
            "unexpected json[0]: {}",
            json_all[0]
        );

        // Diagnostic 1: inside mod helper_mod (helper_mod.aun) line 2 col 5
        assert!(
            pretty_all[1].contains("helper_mod.aun:2:5")
                && pretty_all[1].contains("2 |     mem_write_u8(0xC001u16, 2u8);")
                && pretty_all[1].contains("^^^^^^^^^^^^^^^^^^^^^^^^^^^^"),
            "unexpected pretty[1]:\n{}",
            pretty_all[1]
        );
        assert!(
            short_all[1].contains("helper_mod.aun:2:5: error:"),
            "unexpected short[1]: {}",
            short_all[1]
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
