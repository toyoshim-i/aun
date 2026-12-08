//! Generated items remain typed; external and opaque assembly are explicit inputs.
use super::{ParsedLine, parse_inputs};
use crate::lir::{self, LirInst, LirItem};

#[derive(Clone, Debug)]
pub(super) enum InputLine {
    Parsed(ParsedLine),
    Text(String),
}

#[derive(Clone, Debug)]
pub(crate) struct AssemblyInput {
    listing: String,
    generated_items: Vec<LirItem>,
    pub(super) lines: Vec<(usize, InputLine)>,
    next_line: usize,
}
impl Default for AssemblyInput {
    fn default() -> Self {
        Self {
            listing: String::new(),
            generated_items: Vec::new(),
            lines: Vec::new(),
            next_line: 1,
        }
    }
}
impl AssemblyInput {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn generated_items(&self) -> &[LirItem] {
        &self.generated_items
    }
    pub fn listing(&self) -> &str {
        &self.listing
    }
    pub fn append(&mut self, other: &Self) {
        debug_assert!(self.listing.is_empty() || self.listing.ends_with('\n'));
        let offset = self.next_line - 1;
        self.lines
            .extend(other.lines.iter().map(|(n, l)| (n + offset, l.clone())));
        self.generated_items
            .extend_from_slice(&other.generated_items);
        self.listing.push_str(&other.listing);
        self.next_line += other.next_line - 1;
    }
    pub fn external(src: &str) -> Self {
        let mut input = Self::new();
        input.push_external_text(src);
        input
    }
    pub fn push_external_text(&mut self, src: &str) {
        self.lines.extend(
            src.lines()
                .enumerate()
                .map(|(n, s)| (self.next_line + n, InputLine::Text(s.into()))),
        );
        self.listing.push_str(src);
        self.next_line += src.bytes().filter(|b| *b == b'\n').count();
    }
    pub fn push_code_area(&mut self) {
        self.lines.push((
            self.next_line + 1,
            InputLine::Parsed(ParsedLine::Area(false)),
        ));
        self.listing.push_str("\n        .area _CODE\n");
        self.next_line += 2;
    }
    pub fn push_items(&mut self, items: &[LirItem]) {
        for item in items {
            self.push_item(item.clone())
        }
    }
    pub fn push_item(&mut self, item: LirItem) {
        self.generated_items.push(item.clone());
        let text = lir::format_zilog_lir(std::slice::from_ref(&item));
        let line_no = self.next_line;
        let parsed = match item {
            LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => None,
            LirItem::Org(n) => Some(ParsedLine::Org {
                expr: n.to_string(),
                line_no,
            }),
            LirItem::Bndry(n) => Some(ParsedLine::Align {
                expr: n.to_string(),
                line_no,
            }),
            LirItem::Equ(name, n) => Some(ParsedLine::Equ {
                name,
                expr: n.to_string(),
                line_no,
                is_global: true,
            }),
            LirItem::Label(name) if name.ends_with('$') => Some(ParsedLine::LocalLabel(name)),
            LirItem::Label(name) => Some(ParsedLine::Label {
                name: name.trim_end_matches(':').into(),
                is_global: true,
            }),
            LirItem::DataBytes(bytes) => Some(ParsedLine::Db {
                items: bytes.iter().map(ToString::to_string).collect(),
                line_no,
            }),
            LirItem::DataWords(words) => Some(ParsedLine::Dw {
                items: words.iter().map(|s| s.format_zilog()).collect(),
                line_no,
            }),
            LirItem::Inst(LirInst::Raw(_)) => {
                self.push_external_text(&text);
                return;
            }
            LirItem::Inst(inst) => Some(ParsedLine::TypedInst { inst, line_no }),
        };
        if let Some(line) = parsed {
            self.lines.push((line_no, InputLine::Parsed(line)))
        }
        self.listing.push_str(&text);
        self.next_line += text.bytes().filter(|b| *b == b'\n').count();
    }
    pub(crate) fn parse(&self) -> Result<Vec<ParsedLine>, String> {
        parse_inputs(self.lines.iter().cloned())
    }
}
impl std::ops::Deref for AssemblyInput {
    type Target = str;
    fn deref(&self) -> &str {
        self.listing()
    }
}

pub(crate) fn startup_initializer(has_data: bool) -> AssemblyInput {
    use crate::lir::{Reg16, SymExpr};
    let mut input = AssemblyInput::new();
    input.push_item(LirItem::Blank);
    input.push_item(LirItem::Label("__aun_startup_init".into()));
    if has_data {
        for (dst, sym) in [
            (Reg16::HL, "s__INITIALIZER"),
            (Reg16::DE, "s__INITIALIZED"),
            (Reg16::BC, "l__INITIALIZER"),
        ] {
            input.push_item(LirItem::Inst(LirInst::Ld16Imm {
                dst,
                val: SymExpr::Sym(sym.into()),
            }));
        }
        input.push_item(LirItem::Inst(LirInst::Ldir));
    }
    input.push_item(LirItem::Inst(LirInst::Ret(None)));
    input
}
pub(crate) fn initializer_rom(bytes: &[u8]) -> AssemblyInput {
    let mut input = AssemblyInput::new();
    input.push_item(LirItem::Blank);
    input.push_item(LirItem::Label("__aun_init_rom".into()));
    for chunk in bytes.chunks(16) {
        input.push_item(LirItem::DataBytes(chunk.to_vec()))
    }
    input
}

#[cfg(test)]
mod tests {
    use super::super::{assemble_input, assemble_z80_with_ram_and_externs};
    use super::*;
    use crate::lir::{Reg8, Reg16, SymExpr};
    use std::collections::HashSet;

    #[test]
    fn mixed_typed_and_external_input_matches_the_listing() {
        let mut input = AssemblyInput::new();
        input.push_items(&[
            LirItem::Org(0x1000),
            LirItem::Equ("__aun_ram".into(), 0xc000),
            LirItem::Label("main".into()),
            LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: SymExpr::SymOffset("__aun_ram".into(), 7),
            }),
            LirItem::Inst(LirInst::Call {
                cond: None,
                target: "ext".into(),
            }),
            LirItem::Inst(LirInst::Jp {
                cond: None,
                target: "main_bb1".into(),
            }),
            LirItem::Inst(LirInst::Nop),
            LirItem::Label("main_bb1".into()),
            LirItem::Inst(LirInst::Ret(None)),
        ]);
        input.push_external_text(
            "; @aun:ext_begin 0\next::\n ld a, 7\n1$:\n jr 1$\n; @aun:ext_end\n",
        );
        let parsed = input.parse().unwrap();
        assert_eq!(
            parsed
                .iter()
                .filter(|l| matches!(l, ParsedLine::TypedInst { .. }))
                .count(),
            5
        );
        assert_eq!(
            parsed
                .iter()
                .filter(|l| matches!(l, ParsedLine::Inst { .. }))
                .count(),
            2
        );
        let externs = HashSet::new();
        let typed = assemble_input(&input, 0x1000, 0xc000, &externs).unwrap();
        let text =
            assemble_z80_with_ram_and_externs(input.listing(), 0x1000, 0xc000, &externs).unwrap();
        assert_eq!(typed.bytes, text.bytes);
        assert_eq!(typed.symbols, text.symbols);
        assert_eq!(typed.inst_tstates, text.inst_tstates);
        assert_eq!(typed.total_tstates, text.total_tstates);
    }

    #[test]
    fn opaque_conditionals_apply_to_surrounding_typed_items() {
        let mut input = AssemblyInput::new();
        input.push_item(LirItem::Equ("ENABLED".into(), 1));
        input.push_external_text(".ifdef ENABLED\n");
        input.push_item(LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::A,
            src: crate::lir::Op8::Imm(7),
        }));
        input.push_external_text(".else\n");
        input.push_item(LirItem::Inst(LirInst::Halt));
        input.push_external_text(".endif\n");
        let output = assemble_input(&input, 0x1000, 0xc000, &HashSet::new()).unwrap();
        assert_eq!(output.bytes, [0x3e, 7]);
    }
}
