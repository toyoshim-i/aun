//! Jump tables for dense `Switch` terminators and state dispatch.
//!
//! Entries are 16-bit offsets from the table, which need no relocation. A function too large for
//! that falls back to 32-bit addresses once its whole body is known.

use super::Codegen;
use std::fmt::Write;

/// A table emitted for the current function.
pub(super) struct JumpTable {
    label: String,
    targets: Vec<String>,
}

impl JumpTable {
    /// Dispatch on the zero-based index in `d0.w`.
    fn dispatch(&self, wide: bool) -> String {
        let tbl = &self.label;
        if wide {
            format!(
                "    add.w d0, d0\n    add.w d0, d0\n    lea {tbl}(pc), a0\n    \
                 movea.l (a0, d0.w), a0\n    jmp (a0)\n"
            )
        } else {
            format!(
                "    add.w d0, d0\n    lea {tbl}(pc), a0\n    move.w (a0, d0.w), d0\n    \
                 jmp (a0, d0.w)\n"
            )
        }
    }

    fn data(&self, wide: bool) -> String {
        let tbl = &self.label;
        let mut out = format!("    .align 2\n{tbl}:\n");
        for t in &self.targets {
            let _ = if wide {
                writeln!(out, "    .long {t}")
            } else {
                writeln!(out, "    .word {t} - {tbl}")
            };
        }
        out
    }
}

/// Upper bound on the extension bytes one comma-separated operand (or part of one) needs.
fn operand_bytes(op: &str) -> usize {
    let op = op.trim();
    let is_reg = |s: &str| matches!(s.as_bytes(), [b'd' | b'a', b'0'..=b'7']) || s == "sp";
    let inner = op.trim_start_matches('-').trim_end_matches('+');
    if is_reg(op)
        || (inner.starts_with('(') && inner.ends_with(')') && is_reg(&inner[1..inner.len() - 1]))
    {
        0
    } else if op.ends_with(')') {
        2
    } else {
        4
    }
}

/// Whether `asm` surely encodes to less than 32 KiB, so any two of its labels are in range.
fn fits_word_offsets(asm: &str) -> bool {
    let mut bytes = 0usize;
    for line in asm.lines() {
        let t = line.trim();
        let head = t.split_whitespace().next().unwrap_or("");
        // Inline assembly may reserve space or define data after a label.
        let lower = head.to_ascii_lowercase();
        if t.contains(".res") || t.contains(".ds") || t.contains("ds.") || lower.contains("org") {
            return false;
        }
        let operands: usize = t[head.len()..].split(',').map(operand_bytes).sum();
        let args = &t[head.len()..];
        bytes += if matches!(
            lower.as_str(),
            ".word" | ".long" | ".byte" | ".db" | ".dw" | ".dl" | "dc.b" | "dc.w" | "dc.l"
        ) && !args.contains(['"', '\''])
        {
            // Symbol lengths have no bearing on numeric data encodings.
            let width = match lower.as_str() {
                ".byte" | ".db" | "dc.b" => 1,
                ".word" | ".dw" | "dc.w" => 2,
                _ => 4,
            };
            width * args.split(',').count()
        } else if head.starts_with('.') {
            // Data: up to 4 bytes per item, or the text of a string.
            operands + t.len()
        } else if !head.ends_with(':') {
            2 + operands
        } else if t.len() > head.len() {
            // A label sharing the line with an instruction.
            10
        } else {
            0
        };
        if t.contains(".align") {
            bytes += t
                .split_whitespace()
                .last()
                .and_then(|n| n.parse::<usize>().ok())
                .unwrap_or(1 << 15);
        }
    }
    bytes < (1 << 15)
}

impl Codegen<'_> {
    /// Emits the dispatch for the index in `d0.w` and queues the table behind the function.
    pub(super) fn emit_jump_table(&mut self, label: String, targets: Vec<String>) {
        let table = JumpTable { label, targets };
        self.asm.push_str(&table.dispatch(false));
        self.fn_jump_tables.push_str(&table.data(false));
        self.fn_tables.push(table);
    }

    /// Rewrites the tables of the function emitted from `start` on if it may exceed the 16-bit
    /// range.
    pub(super) fn widen_jump_tables(&mut self, start: usize) {
        let tables = std::mem::take(&mut self.fn_tables);
        if tables.is_empty() || fits_word_offsets(&self.asm[start..]) {
            return;
        }
        let mut body = self.asm.split_off(start);
        for t in &tables {
            body = body.replacen(&t.dispatch(false), &t.dispatch(true), 1);
            body = body.replacen(&t.data(false), &t.data(true), 1);
        }
        self.asm.push_str(&body);
    }
}

#[cfg(test)]
mod tests {
    use super::fits_word_offsets;

    #[test]
    fn large_or_opaque_bodies_need_wide_tables() {
        assert!(fits_word_offsets("f:\n    moveq #0, d0\n    rts\n"));
        let entry = "    .word __long_qualified_function_name_bb123 - __swtbl_f63_0\n";
        assert!(fits_word_offsets(&entry.repeat(16383)));
        assert!(!fits_word_offsets(&entry.repeat(16384)));
        assert!(!fits_word_offsets(&".long a,b\n".repeat(4096)));
        let copy = "    move.l $12345678, $12345678\n";
        assert!(!fits_word_offsets(&copy.repeat((1 << 15) / 10 + 1)));
        let load = "    move.w 8(a0), d0\n    tst.w d0\n    move.b (a1)+, -(sp)\n";
        assert!(fits_word_offsets(&load.repeat(3000)));
        assert!(!fits_word_offsets("buf: .res 40000\n"));
    }
}
