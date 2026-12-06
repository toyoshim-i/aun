//! Position, range, and `file://` URI conversion utilities between Aun byte
//! offsets and LSP UTF-16 coordinates.

use aun_ir::Span;
use lsp_types::{Position, Range, Uri};
use std::path::{Path, PathBuf};
use std::str::FromStr;

fn clamp_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Convert a UTF-8 byte offset in `src` to an LSP 0-based `(line, utf16_col)` position.
pub fn byte_offset_to_position(src: &str, offset: usize) -> Position {
    let clamped = clamp_char_boundary(src, offset);
    let prefix = &src[..clamped];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() as u32;
    let line_start = prefix.rfind('\n').map_or(0, |nl| nl + 1);
    let utf16_col: usize = src[line_start..clamped].chars().map(char::len_utf16).sum();
    Position::new(line, utf16_col as u32)
}

/// Convert an LSP 0-based `(line, utf16_col)` position to a UTF-8 byte offset in `src`.
pub fn position_to_byte_offset(src: &str, pos: Position) -> usize {
    let mut cur_line = 0u32;
    let mut line_start = 0usize;
    for (idx, b) in src.bytes().enumerate() {
        if cur_line == pos.line {
            line_start = idx;
            break;
        }
        if b == b'\n' {
            cur_line += 1;
            line_start = idx + 1;
        }
    }
    if cur_line < pos.line {
        return src.len();
    }
    let line_end = src[line_start..]
        .find('\n')
        .map_or(src.len(), |rel| line_start + rel);
    let line_slice = src[line_start..line_end].trim_end_matches('\r');

    let mut utf16 = 0u32;
    for (rel_byte, ch) in line_slice.char_indices() {
        if utf16 >= pos.character {
            return line_start + rel_byte;
        }
        utf16 += ch.len_utf16() as u32;
    }
    line_start + line_slice.len()
}

/// Convert an Aun `Span` into an LSP `Range` using `src`.
pub fn span_to_range(src: &str, span: Span) -> Range {
    let start_off = span.start as usize;
    let end_off = (span.end as usize).max(start_off);
    let start = byte_offset_to_position(src, start_off);
    let mut end = byte_offset_to_position(src, end_off);
    if start == end && start_off < src.len() {
        // Ensure non-empty range so editors visibly underline the token.
        let next = src[clamp_char_boundary(src, start_off)..]
            .chars()
            .next()
            .map_or(start_off, |c| start_off + c.len_utf8());
        end = byte_offset_to_position(src, next);
    }
    Range::new(start, end)
}

/// Convert a `file://` LSP `Uri` to a local filesystem `PathBuf`.
pub fn uri_to_path(uri: &Uri) -> Option<PathBuf> {
    let s = uri.as_str();
    let rest = s.strip_prefix("file://")?;
    // Handle `file://localhost/...` and `file:///...`.
    let raw_path = if let Some(after_local) = rest.strip_prefix("localhost/") {
        format!("/{after_local}")
    } else if rest.starts_with('/') {
        rest.to_string()
    } else {
        return None;
    };
    let decoded = percent_decode(&raw_path)?;
    // On Windows-style `file:///C:/...`, strip leading slash before drive letter.
    let bytes = decoded.as_bytes();
    let normalized = if bytes.len() >= 3
        && bytes[0] == b'/'
        && bytes[1].is_ascii_alphabetic()
        && bytes[2] == b':'
    {
        &decoded[1..]
    } else {
        &decoded
    };
    Some(PathBuf::from(normalized))
}

/// Convert a local filesystem `Path` to a `file://` LSP `Uri`.
pub fn path_to_uri(path: &Path) -> Option<Uri> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    let canon = std::fs::canonicalize(&abs).unwrap_or(abs);
    let raw = canon.to_string_lossy().replace('\\', "/");
    let encoded = percent_encode_path(&raw);
    let uri_str = if encoded.starts_with('/') {
        format!("file://{encoded}")
    } else {
        format!("file:///{encoded}")
    };
    Uri::from_str(&uri_str).ok()
}

fn percent_decode(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = hex_val(bytes[i + 1])?;
            let lo = hex_val(bytes[i + 2])?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_encode_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for b in path.bytes() {
        let safe =
            b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~' | b':');
        if safe {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Extract the identifier word at `byte_offset` in `src`, along with its `(start, end)` byte range.
pub fn ident_at_offset(src: &str, byte_offset: usize) -> Option<(&str, usize, usize)> {
    let bytes = src.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut idx = byte_offset.min(bytes.len());
    if idx == bytes.len() || !is_ident_byte(bytes[idx]) {
        if idx > 0 && is_ident_byte(bytes[idx - 1]) {
            idx -= 1;
        } else {
            return None;
        }
    }
    let mut start = idx;
    while start > 0 && is_ident_byte(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = idx + 1;
    while end < bytes.len() && is_ident_byte(bytes[end]) {
        end += 1;
    }
    // Include trailing `!` for macro-like intrinsics such as `asm!` / `assert!` / `include!`.
    if end < bytes.len() && bytes[end] == b'!' {
        end += 1;
    }
    Some((&src[start..end], start, end))
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_utf16_positions() {
        let src = "fn main() {\n    // あいう\n    let x: u8 = 1u8;\n}\n";
        let off = src.find("let x").unwrap();
        let pos = byte_offset_to_position(src, off);
        assert_eq!(pos, Position::new(2, 4));
        assert_eq!(position_to_byte_offset(src, pos), off);
    }

    #[test]
    fn uri_path_roundtrip() {
        let path = Path::new("/tmp/aun test/main.aun");
        let uri = path_to_uri(path).expect("uri");
        assert!(uri.as_str().contains("aun%20test"));
        let back = uri_to_path(&uri).expect("path");
        assert_eq!(back, path);
    }
}
