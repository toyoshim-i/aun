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

/// How `__aun_startup_init` should zero-fill `s__BSS` (#831).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BssInitMode {
    /// No BSS bytes to zero.
    None,
    /// Exactly 1 byte at `s__BSS`.
    OneByte,
    /// Known `>= 2` bytes (`l__BSS >= 2`).
    MultiBytes,
    /// External `.s` modules may contribute `_DATA`; check `l__BSS` at runtime.
    DynamicCheck,
}

/// Builds the default `__aun_start` entry stub (`di`, `ld sp, <stack_top>`, `call __aun_startup_init`,
/// `jp main` or SP-preserving `call main; ...; ret` when `main` can return) (#831).
pub(crate) fn build_default_startup_stub(program: &aun_ir::IrProgram) -> (AssemblyInput, u16) {
    use crate::lir::{Reg8, Reg16, SymExpr};
    let mut startup = AssemblyInput::new();
    let has_ic = program
        .target
        .as_ref()
        .is_some_and(|t| !t.interrupt_controllers.is_empty());
    let stack_top = program
        .target
        .as_ref()
        .and_then(|t| t.stacks.first())
        .map(|s| s.end.wrapping_add(1) as u16);
    let main_can_return = program
        .functions
        .iter()
        .find(|f| !f.is_test && f.name == "main")
        .is_none_or(|f| {
            f.blocks
                .iter()
                .any(|bb| matches!(bb.term, aun_ir::Terminator::Return(_)))
        });

    let mut items = vec![LirItem::Label("__aun_start".into())];
    if has_ic {
        items.push(LirItem::Inst(LirInst::Di));
    }
    if let Some(sp_top) = stack_top {
        if main_can_return {
            items.push(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: SymExpr::Addr(0),
            }));
            items.push(LirItem::Inst(LirInst::Add16 {
                dst: Reg16::HL,
                src: Reg16::SP,
            }));
            items.push(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::SP,
                val: SymExpr::Addr(sp_top),
            }));
            items.push(LirItem::Inst(LirInst::Push(Reg16::HL)));
            items.push(LirItem::Inst(LirInst::Call {
                cond: None,
                target: "__aun_startup_init".into(),
            }));
            items.push(LirItem::Inst(LirInst::Call {
                cond: None,
                target: "main".into(),
            }));
            items.push(LirItem::Inst(LirInst::Pop(Reg16::BC)));
            items.push(LirItem::Inst(LirInst::ExDeHl));
            items.push(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::L,
                src: crate::lir::Op8::Reg(Reg8::C),
            }));
            items.push(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::H,
                src: crate::lir::Op8::Reg(Reg8::B),
            }));
            items.push(LirItem::Inst(LirInst::LdSp(Reg16::HL)));
            items.push(LirItem::Inst(LirInst::ExDeHl));
            items.push(LirItem::Inst(LirInst::Ret(None)));
        } else {
            items.push(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::SP,
                val: SymExpr::Addr(sp_top),
            }));
            items.push(LirItem::Inst(LirInst::Call {
                cond: None,
                target: "__aun_startup_init".into(),
            }));
            items.push(LirItem::Inst(LirInst::Jp {
                cond: None,
                target: "main".into(),
            }));
        }
    } else {
        items.push(LirItem::Inst(LirInst::Call {
            cond: None,
            target: "__aun_startup_init".into(),
        }));
        items.push(LirItem::Inst(LirInst::Jp {
            cond: None,
            target: "main".into(),
        }));
    }
    let stub_bytes: u16 = items.iter().map(|it| it.byte_len() as u16).sum();
    items.push(LirItem::Blank);
    startup.push_items(&items);
    (startup, stub_bytes)
}

/// Byte size of `__aun_startup_init` for exact alignment-backfill packing (#828/#831).
pub(crate) fn startup_initializer_size(
    has_data: bool,
    bss_mode: BssInitMode,
    im2_setup: Option<(u16, Option<u16>)>,
) -> usize {
    let mut sz = 1; // ret
    if has_data {
        sz += 11; // ld hl/de/bc (9) + ldir (2)
    }
    sz += match bss_mode {
        BssInitMode::None => 0,
        BssInitMode::OneByte => 4,
        BssInitMode::MultiBytes => 13,
        BssInitMode::DynamicCheck => 22,
    };
    if let Some((_, copy_bytes)) = im2_setup {
        if copy_bytes.is_some() {
            sz += 11; // ld hl/de/bc (9) + ldir (2)
        }
        sz += 6; // ld a, hi (2) + ld i, a (2) + im 2 (2)
    }
    sz
}

/// Builds `__aun_startup_init`, optionally copying `__aun_init_rom`, zero-filling `s__BSS`,
/// copying a RAM-hosted IM 2 vector table (`Some((base, Some(byte_len)))`), and loading
/// `I` + `IM 2` (#828/#831).
pub(crate) fn startup_initializer_with_im2(
    has_data: bool,
    bss_mode: BssInitMode,
    im2_setup: Option<(u16, Option<u16>)>,
) -> AssemblyInput {
    use crate::lir::{AluOp8, Cond, Op8, Reg8, Reg16, SymExpr};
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
    match bss_mode {
        BssInitMode::None => {}
        BssInitMode::OneByte => {
            input.push_item(LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Xor,
                src: Op8::Reg(Reg8::A),
            }));
            input.push_item(LirItem::Inst(LirInst::StMem8 {
                addr: SymExpr::Sym("s__BSS".into()),
                src: Reg8::A,
            }));
        }
        BssInitMode::MultiBytes => {
            input.push_item(LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Xor,
                src: Op8::Reg(Reg8::A),
            }));
            input.push_item(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: SymExpr::Sym("s__BSS".into()),
            }));
            input.push_item(LirItem::Inst(LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::A),
            }));
            input.push_item(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::DE,
                val: SymExpr::SymOffset("s__BSS".into(), 1),
            }));
            input.push_item(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::BC,
                val: SymExpr::SymOffset("l__BSS".into(), -1),
            }));
            input.push_item(LirItem::Inst(LirInst::Ldir));
        }
        BssInitMode::DynamicCheck => {
            input.push_item(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::BC,
                val: SymExpr::Sym("l__BSS".into()),
            }));
            input.push_item(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::B),
            }));
            input.push_item(LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Or,
                src: Op8::Reg(Reg8::C),
            }));
            input.push_item(LirItem::Inst(LirInst::Jr {
                cond: Some(Cond::Z),
                target: "__aun_bss_done".into(),
            }));
            input.push_item(LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Xor,
                src: Op8::Reg(Reg8::A),
            }));
            input.push_item(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: SymExpr::Sym("s__BSS".into()),
            }));
            input.push_item(LirItem::Inst(LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::A),
            }));
            input.push_item(LirItem::Inst(LirInst::Dec16(Reg16::BC)));
            input.push_item(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::B),
            }));
            input.push_item(LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Or,
                src: Op8::Reg(Reg8::C),
            }));
            input.push_item(LirItem::Inst(LirInst::Jr {
                cond: Some(Cond::Z),
                target: "__aun_bss_done".into(),
            }));
            input.push_item(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::DE,
                val: SymExpr::SymOffset("s__BSS".into(), 1),
            }));
            input.push_item(LirItem::Inst(LirInst::Ldir));
            input.push_item(LirItem::Label("__aun_bss_done".into()));
        }
    }
    if let Some((base, copy_bytes)) = im2_setup {
        if let Some(byte_len) = copy_bytes {
            input.push_item(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: SymExpr::Sym("__aun_vector_table_rom".into()),
            }));
            input.push_item(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::DE,
                val: SymExpr::Addr(base),
            }));
            input.push_item(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::BC,
                val: SymExpr::Addr(byte_len),
            }));
            input.push_item(LirItem::Inst(LirInst::Ldir));
        }
        input.push_item(LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::A,
            src: crate::lir::Op8::Imm((base >> 8) as u8),
        }));
        input.push_external_text("    ld i, a\n    im 2\n");
    }
    input.push_item(LirItem::Inst(LirInst::Ret(None)));
    input
}

/// Result of synthesizing Z80 IM 2 `vector_table` + optional `__aun_spurious_isr` (#828).
pub(crate) struct Im2TablePlan {
    /// `(table_base, Some(byte_len) if RAM-copied else None if ROM-embedded)`.
    pub setup: (u16, Option<u16>),
    /// Items to append to `startup` when embedded directly at `.org base`.
    pub startup_items: Vec<LirItem>,
    /// Items to append to `body_items` (ROM table when RAM-copied + optional `__aun_spurious_isr`).
    pub body_items: Vec<LirItem>,
}

/// Builds the Z80 IM 2 vector table and optional `__aun_spurious_isr` when the target declares
/// `interrupt_controller { vector_table @ <base>, count = <N>; ... }` (#828).
pub(crate) fn build_im2_vector_table(
    program: &aun_ir::IrProgram,
    code_origin: u16,
    ram_base: u16,
    symbol_prefix: Option<&str>,
    startup_stub_bytes: u16,
    no_startup: bool,
) -> Result<Option<Im2TablePlan>, String> {
    use crate::lir::{Reg8, Reg16, SymExpr};
    let Some(target) = &program.target else {
        return Ok(None);
    };
    let Some(ic) = target
        .interrupt_controllers
        .iter()
        .find(|ic| ic.vector_table.is_some())
    else {
        return Ok(None);
    };
    let (base, count) = ic.vector_table.unwrap();
    let mut slots: Vec<Option<String>> = vec![None; count as usize];
    for func in &program.functions {
        if func.is_test || func.blocks.is_empty() {
            continue;
        }
        let Some(src_name) = &func.interrupt_source else {
            continue;
        };
        let Some(src) = ic.sources.iter().find(|s| &s.name == src_name) else {
            continue;
        };
        let slot_idx = if src.vector_addr < count {
            src.vector_addr as usize
        } else if src.vector_addr >= base
            && src.vector_addr < base.wrapping_add(count * 2)
            && (src.vector_addr - base).is_multiple_of(2)
        {
            ((src.vector_addr - base) / 2) as usize
        } else {
            continue;
        };
        let fn_sym = if let Some(exp) = &func.export_name {
            exp.clone()
        } else if let Some(pfx) = symbol_prefix {
            format!("{pfx}{}", func.name)
        } else {
            func.name.clone()
        };
        slots[slot_idx] = Some(fn_sym);
    }

    let needs_spurious = slots.iter().any(Option::is_none);
    let entries: Vec<SymExpr> = slots
        .into_iter()
        .map(|s| SymExpr::Sym(s.unwrap_or_else(|| "__aun_spurious_isr".to_string())))
        .collect();

    let mut body_items = Vec::new();
    if needs_spurious {
        body_items.push(LirItem::Blank);
        body_items.push(LirItem::Label("__aun_spurious_isr".into()));
        if !ic.default_rearm.is_empty() {
            body_items.push(LirItem::Inst(LirInst::Push(Reg16::AF)));
            for op in &ic.default_rearm {
                let expr = op.val_expr.trim();
                let parsed_byte = match expr.strip_prefix("0x").or_else(|| expr.strip_prefix("0X"))
                {
                    Some(hex) => u8::from_str_radix(hex, 16).ok(),
                    None => expr.parse::<u8>().ok(),
                };
                if let Some(val) = parsed_byte {
                    if val == 0 {
                        body_items.push(LirItem::Inst(LirInst::Alu8 {
                            op: crate::lir::AluOp8::Xor,
                            src: crate::lir::Op8::Reg(Reg8::A),
                        }));
                    } else {
                        body_items.push(LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::A,
                            src: crate::lir::Op8::Imm(val),
                        }));
                    }
                } else {
                    let (sym, mask) = expr
                        .split_once(['|', '&'])
                        .map_or((expr, None), |(s, m)| (s.trim(), Some(m)));
                    body_items.push(LirItem::Inst(LirInst::LdMem8 {
                        dst: Reg8::A,
                        addr: SymExpr::Sym(sym.to_string()),
                    }));
                    if let Some(mask) = mask {
                        let m = mask.trim();
                        let val = match m.strip_prefix("0x").or_else(|| m.strip_prefix("0X")) {
                            Some(hex) => u8::from_str_radix(hex, 16).ok(),
                            None => m.parse::<u8>().ok(),
                        }
                        .ok_or_else(|| format!("expected byte mask in port write `{expr}`"))?;
                        body_items.push(LirItem::Inst(LirInst::Alu8 {
                            op: if expr.contains('|') {
                                crate::lir::AluOp8::Or
                            } else {
                                crate::lir::AluOp8::And
                            },
                            src: crate::lir::Op8::Imm(val),
                        }));
                    }
                }
                body_items.push(LirItem::Inst(LirInst::OutImmA(op.port)));
            }
            body_items.push(LirItem::Inst(LirInst::Pop(Reg16::AF)));
        }
        body_items.push(LirItem::Inst(LirInst::Ei));
        body_items.push(LirItem::Inst(LirInst::Reti));
    }

    let min_embed = code_origin.saturating_add(startup_stub_bytes);
    let embed_direct =
        !no_startup && base >= min_embed && base < ram_base && (base - code_origin) <= 0x0400;

    let mut startup_items = Vec::new();
    let setup = if embed_direct {
        startup_items.push(LirItem::Org(base));
        startup_items.push(LirItem::Label("__aun_vector_table".into()));
        startup_items.push(LirItem::DataWords(entries));
        startup_items.push(LirItem::Blank);
        (base, None)
    } else {
        body_items.push(LirItem::Blank);
        body_items.push(LirItem::Label("__aun_vector_table_rom".into()));
        body_items.push(LirItem::DataWords(entries));
        (base, Some(count * 2))
    };

    Ok(Some(Im2TablePlan {
        setup,
        startup_items,
        body_items,
    }))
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
