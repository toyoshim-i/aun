//! Typed codegen and peephole stream with presentation spelling for legacy APIs.
//!
//! Generated instructions and metadata are constructed directly. Parsing is only
//! used by explicit assembly ingress and compatibility text APIs.

use super::{LirInst, LirItem, Reg8, parse_line};
use std::borrow::Cow;
use std::fmt::{self, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LirRegion {
    AsmBegin,
    AsmEnd,
    VolatileBegin,
    VolatileEnd,
}

impl LirRegion {
    pub fn as_comment(self) -> &'static str {
        match self {
            Self::AsmBegin => "; @aun:asm_begin",
            Self::AsmEnd => "; @aun:asm_end",
            Self::VolatileBegin => "; @aun:volatile_begin",
            Self::VolatileEnd => "; @aun:volatile_end",
        }
    }
    pub(crate) fn from_comment(comment: &str) -> Option<Self> {
        let t = comment.trim();
        if t == "; @aun:asm_begin" || t.starts_with("; @aun:asm_begin ") {
            Some(Self::AsmBegin)
        } else if t == "; @aun:asm_end" {
            Some(Self::AsmEnd)
        } else if t == "; @aun:volatile_begin" {
            Some(Self::VolatileBegin)
        } else if t == "; @aun:volatile_end" {
            Some(Self::VolatileEnd)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LirAnnotations {
    /// `None` means unknown; `Some([])` explicitly means no registers.
    pub uses: Option<Vec<Reg8>>,
    pub live: Option<Vec<Reg8>>,
    /// Explicitly clobbered / written 8-bit registers on `AsmBegin` (#623).
    pub clobbers: Option<Vec<Reg8>>,
    pub region: Option<LirRegion>,
    pub barrier: bool,
    /// Set on `call` instructions that receive pushed stack arguments so
    /// peepholes never mistake preceding/following `push`/`pop` for dead saves.
    pub stack_args: bool,
}

impl LirAnnotations {
    fn parse(line: &str) -> Self {
        let Some((_, comment)) = line.split_once(';') else {
            return Self::default();
        };
        let regs = |key: &str| -> Option<Vec<Reg8>> {
            let start = comment.find(key)? + key.len();
            let list = comment[start..].split_whitespace().next().unwrap_or("");
            let mut regs = Vec::new();
            for name in list.split(',') {
                if name.is_empty() || name == "-" {
                    continue;
                }
                let reg = Reg8::parse(name)?;
                if !regs.contains(&reg) {
                    regs.push(reg);
                }
            }
            Some(regs)
        };
        let trimmed = comment.trim();
        let region = if trimmed == "@aun:asm_begin" || trimmed.starts_with("@aun:asm_begin ") {
            Some(LirRegion::AsmBegin)
        } else if trimmed == "@aun:asm_end" {
            Some(LirRegion::AsmEnd)
        } else if trimmed == "@aun:volatile_begin" {
            Some(LirRegion::VolatileBegin)
        } else if trimmed == "@aun:volatile_end" {
            Some(LirRegion::VolatileEnd)
        } else {
            None
        };
        Self {
            barrier: line.trim_start().starts_with("; @aun:"),
            uses: regs("@uses="),
            live: regs("@live="),
            clobbers: regs("@clobbers="),
            region,
            stack_args: comment.contains("@stack_args"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct LirLine {
    pub item: LirItem,
    pub annotations: LirAnnotations,
    /// Includes target-defined interrupt-controller snippets, which have no
    /// textual region markers in the legacy output.
    pub inline_asm: bool,
    /// Optional verbatim line text (without trailing newline) preserved ONLY
    /// for compatibility text ingress (`parse_legacy_lines` / `emit_text`).
    /// Typed LIR construction leaves this `None` and renders lazily on demand.
    raw_spelling: Option<String>,
}

impl PartialEq for LirLine {
    fn eq(&self, other: &Self) -> bool {
        self.item == other.item
            && self.annotations == other.annotations
            && self.inline_asm == other.inline_asm
    }
}
impl Eq for LirLine {}

fn push_reg_list(out: &mut String, regs: &[Reg8]) {
    if regs.is_empty() {
        out.push('-');
    } else {
        for (idx, r) in regs.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(r.as_str());
        }
    }
}

impl LirLine {
    fn parse(spelling: String) -> Self {
        let trimmed = spelling.trim_end_matches(['\r', '\n']);
        let raw_spelling = if trimmed.len() == spelling.len() {
            spelling
        } else {
            trimmed.to_string()
        };
        Self {
            item: parse_line(&raw_spelling),
            annotations: LirAnnotations::parse(&raw_spelling),
            inline_asm: false,
            raw_spelling: Some(raw_spelling),
        }
    }

    pub(crate) fn blank() -> Self {
        Self {
            item: LirItem::Blank,
            annotations: LirAnnotations::default(),
            inline_asm: false,
            raw_spelling: None,
        }
    }

    pub(crate) fn label(label: impl Into<String>) -> Self {
        Self {
            item: LirItem::Label(label.into()),
            annotations: LirAnnotations::default(),
            inline_asm: false,
            raw_spelling: None,
        }
    }

    pub(crate) fn region(region: LirRegion) -> Self {
        Self {
            item: LirItem::Region(region),
            annotations: LirAnnotations {
                region: Some(region),
                barrier: true,
                ..LirAnnotations::default()
            },
            inline_asm: false,
            raw_spelling: None,
        }
    }

    /// Explicit compatibility ingress for assembly text. This accepts opaque
    /// assembly and retains its listing spelling.
    pub(crate) fn parse_legacy_lines(lines: &[String]) -> Vec<Self> {
        let mut in_asm = false;
        lines
            .iter()
            .map(|text| {
                let mut line = Self::parse(text.clone());
                match line.annotations.region {
                    Some(LirRegion::AsmBegin) => in_asm = true,
                    Some(LirRegion::AsmEnd) => in_asm = false,
                    _ => {}
                }
                line.inline_asm = in_asm;
                line
            })
            .collect()
    }

    pub(crate) fn annotated_instruction(
        inst: LirInst,
        uses: Option<Vec<Reg8>>,
        live: Option<Vec<Reg8>>,
    ) -> Self {
        Self {
            item: LirItem::Inst(inst),
            annotations: LirAnnotations {
                uses,
                live,
                ..LirAnnotations::default()
            },
            inline_asm: false,
            raw_spelling: None,
        }
    }

    /// Replacements use canonical indentation and drop attached comments.
    /// Assembly provenance is retained.
    pub(crate) fn rewrite_instruction(&self, inst: LirInst) -> Self {
        Self {
            item: LirItem::Inst(inst),
            annotations: LirAnnotations::default(),
            inline_asm: self.inline_asm,
            raw_spelling: None,
        }
    }

    pub(crate) fn rewrite_instruction_with_live(
        &self,
        inst: LirInst,
        live: Option<Vec<Reg8>>,
    ) -> Self {
        Self {
            item: LirItem::Inst(inst),
            annotations: LirAnnotations {
                live,
                ..LirAnnotations::default()
            },
            inline_asm: self.inline_asm,
            raw_spelling: None,
        }
    }

    pub(crate) fn rewrite_instruction_with_uses(
        &self,
        inst: LirInst,
        uses: Option<Vec<Reg8>>,
    ) -> Self {
        Self {
            item: LirItem::Inst(inst),
            annotations: LirAnnotations {
                uses,
                ..LirAnnotations::default()
            },
            inline_asm: self.inline_asm,
            raw_spelling: None,
        }
    }

    /// Renders this line to Zilog assembly (without trailing newline).
    /// Only used at text emission, legacy API, and disk-cache boundaries.
    pub(crate) fn render_zilog(&self) -> Cow<'_, str> {
        if let Some(ref raw) = self.raw_spelling {
            return Cow::Borrowed(raw.as_str());
        }
        let mut out = super::format_zilog_lir(std::slice::from_ref(&self.item));
        if out.ends_with('\n') {
            out.pop();
        }
        if self.annotations.region == Some(LirRegion::AsmBegin) {
            if let Some(ref uses) = self.annotations.uses {
                out.push_str(" @uses=");
                push_reg_list(&mut out, uses);
            }
            if let Some(ref clobbers) = self.annotations.clobbers {
                out.push_str(" @clobbers=");
                push_reg_list(&mut out, clobbers);
            }
        } else if self.annotations.uses.is_some() || self.annotations.live.is_some() {
            out.push_str(" ;");
            if let Some(ref uses) = self.annotations.uses {
                out.push_str(" @uses=");
                push_reg_list(&mut out, uses);
            }
            if let Some(ref live) = self.annotations.live {
                out.push_str(" @live=");
                push_reg_list(&mut out, live);
            }
        }
        Cow::Owned(out)
    }

    pub(crate) fn into_legacy_lines(lines: Vec<Self>) -> Vec<String> {
        lines
            .into_iter()
            .map(|line| match line.raw_spelling {
                Some(raw) => raw,
                None => line.render_zilog().into_owned(),
            })
            .collect()
    }

    pub(crate) fn from_cached_spelling(spelling: String, inline_asm: bool) -> Self {
        let mut line = Self::parse(spelling);
        line.inline_asm = inline_asm;
        line
    }

    pub(crate) fn insert_label(&self, label: String) -> Self {
        Self {
            item: LirItem::Label(label),
            annotations: LirAnnotations::default(),
            inline_asm: self.inline_asm,
            raw_spelling: None,
        }
    }

    /// Unsupported directives and label-plus-instruction syntax remain opaque
    /// boundaries, matching the legacy text API. Equates keep their old position
    /// in a block; they must not silently change CFG decisions during migration.
    pub(crate) fn is_barrier(&self) -> bool {
        self.annotations.barrier || self.annotations.region.is_some()
    }

    pub(crate) fn strip_asm_begin_annotations(&mut self) {
        if self.annotations.region == Some(LirRegion::AsmBegin)
            && (self.annotations.uses.is_some() || self.annotations.clobbers.is_some())
        {
            self.annotations.uses = None;
            self.annotations.clobbers = None;
            self.raw_spelling = None;
        }
    }

    pub(crate) fn is_legacy_directive(&self) -> bool {
        match &self.item {
            LirItem::Org(_) | LirItem::Bndry(_) | LirItem::DataBytes(_) | LirItem::DataWords(_) => {
                true
            }
            LirItem::Inst(LirInst::Raw(code)) => code.starts_with('.') || code.contains(':'),
            _ => false,
        }
    }
}

impl From<LirInst> for LirLine {
    fn from(inst: LirInst) -> Self {
        Self {
            item: LirItem::Inst(inst),
            annotations: LirAnnotations::default(),
            inline_asm: false,
            raw_spelling: None,
        }
    }
}
#[cfg(test)]
impl From<String> for LirLine {
    fn from(text: String) -> Self {
        Self::parse(text)
    }
}
#[cfg(test)]
impl From<&str> for LirLine {
    fn from(text: &str) -> Self {
        Self::parse(text.to_string())
    }
}

#[derive(Default)]
pub struct LirEmission {
    lines: Vec<LirLine>,
    in_asm: bool,
}

impl LirEmission {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn len(&self) -> usize {
        self.lines.len()
    }
    pub(crate) fn emit_item(&mut self, item: LirItem) -> fmt::Result {
        self.lines.push(LirLine {
            item,
            annotations: LirAnnotations::default(),
            inline_asm: self.in_asm,
            raw_spelling: None,
        });
        Ok(())
    }
    pub(crate) fn emit_instruction(&mut self, inst: LirInst) -> fmt::Result {
        self.emit_item(LirItem::Inst(inst))
    }
    pub(crate) fn emit_annotated(
        &mut self,
        inst: LirInst,
        uses: Option<Vec<Reg8>>,
        live: Option<Vec<Reg8>>,
    ) -> fmt::Result {
        self.emit_instruction(inst)?;
        let line = self.lines.last_mut().unwrap();
        line.annotations.uses = uses;
        line.annotations.live = live;
        Ok(())
    }
    pub(crate) fn emit_region(&mut self, region: LirRegion) -> fmt::Result {
        match region {
            LirRegion::AsmBegin => self.in_asm = true,
            LirRegion::AsmEnd => self.in_asm = false,
            _ => {}
        }
        self.emit_item(LirItem::Region(region))?;
        let line = self.lines.last_mut().unwrap();
        line.annotations.region = Some(region);
        line.annotations.barrier = true;
        Ok(())
    }

    pub(crate) fn emit_asm_begin(
        &mut self,
        uses: Option<Vec<Reg8>>,
        clobbers: Option<Vec<Reg8>>,
    ) -> fmt::Result {
        self.emit_region(LirRegion::AsmBegin)?;
        let line = self.lines.last_mut().unwrap();
        line.annotations.uses = uses;
        line.annotations.clobbers = clobbers;
        Ok(())
    }

    pub(crate) fn into_lines(self) -> Vec<LirLine> {
        assert!(!self.in_asm, "unfinished inline assembly");
        self.lines
    }
    pub(crate) fn from_lines(lines: Vec<LirLine>) -> Self {
        Self {
            lines,
            in_asm: false,
        }
    }

    pub fn lines(&self) -> &[LirLine] {
        &self.lines
    }

    pub(crate) fn lines_mut(&mut self) -> &mut [LirLine] {
        &mut self.lines
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    /// Emits a formatted line (which can itself contain embedded newlines).
    pub fn emit_fmt(&mut self, args: fmt::Arguments<'_>) -> fmt::Result {
        let mut text = String::new();
        text.write_fmt(args)?;
        text.push('\n');
        self.emit_text(&text);
        Ok(())
    }

    /// Emits a target-defined assembly snippet without changing its legacy text.
    pub fn emit_inline_fmt(&mut self, args: fmt::Arguments<'_>) -> fmt::Result {
        let previous = self.in_asm;
        self.in_asm = true;
        let result = self.emit_fmt(args);
        self.in_asm = previous;
        result
    }

    /// Emits complete lines, preserving comments, whitespace and newline spelling.
    /// Unknown generated instructions are compiler bugs; only inline asm may be raw.
    #[track_caller]
    pub fn emit_text(&mut self, text: &str) {
        for spelling in text.split_inclusive('\n') {
            let mut line = LirLine::parse(spelling.to_string());
            match line.annotations.region {
                Some(LirRegion::AsmBegin) => {
                    assert!(!self.in_asm, "nested inline assembly region");
                    self.in_asm = true;
                }
                Some(LirRegion::AsmEnd) => {
                    assert!(self.in_asm, "unmatched inline assembly end");
                    self.in_asm = false;
                }
                _ => {}
            }
            assert!(
                self.in_asm || !matches!(line.item, LirItem::Inst(LirInst::Raw(_))),
                "unparsed codegen instruction: {}",
                spelling.trim(),
            );
            line.inline_asm = self.in_asm;
            self.lines.push(line);
        }
    }

    /// Joins an already parsed, complete sequence, e.g. deferred cold stubs.
    pub fn append(&mut self, other: &mut Self) {
        assert!(!self.in_asm && !other.in_asm, "unfinished inline assembly");
        self.lines.append(&mut other.lines);
    }

    /// Listing adapter for compatibility text APIs. Renders each line on demand
    /// while preserving original comments and spelling for text-parsed lines.
    pub fn into_text(self) -> String {
        assert!(!self.in_asm, "unfinished inline assembly");
        let mut out = String::new();
        for line in &self.lines {
            out.push_str(&line.render_zilog());
            out.push('\n');
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_spelling_and_attached_annotations() {
        let source = "\n f:\n  call g ; @uses=a,l @live=-\n\tret ; @live=b,c\n";
        let mut emission = LirEmission::new();
        emission.emit_text(source);
        assert_eq!(
            emission.lines()[2].annotations.uses,
            Some(vec![Reg8::A, Reg8::L])
        );
        assert_eq!(emission.lines()[2].annotations.live, Some(vec![]));
        assert_eq!(
            emission.lines()[3].annotations.live,
            Some(vec![Reg8::B, Reg8::C])
        );
        assert!(matches!(
            emission.lines()[2].item,
            LirItem::Inst(LirInst::Call { .. })
        ));
        assert_eq!(emission.into_text(), source);
    }

    #[test]
    fn preserves_unknown_and_empty_register_sets_distinctly() {
        assert_eq!(LirAnnotations::parse("ret").live, None);
        assert_eq!(LirAnnotations::parse("ret ; @live=ix").live, None);
        assert_eq!(LirAnnotations::parse("ret ; @live=-").live, Some(vec![]));
    }

    #[test]
    fn raw_only_inside_explicit_inline_asm() {
        let mut emission = LirEmission::new();
        emission.emit_text("; @aun:asm_begin\n    custom_op\n; @aun:asm_end\n");
        assert_eq!(
            emission.lines()[0].annotations.region,
            Some(LirRegion::AsmBegin)
        );
        assert!(matches!(
            emission.lines()[1].item,
            LirItem::Inst(LirInst::Raw(_))
        ));
        emission.emit_text("    ret\n");
    }

    #[test]
    #[should_panic(expected = "unparsed codegen instruction")]
    fn rejects_unknown_generated_instructions() {
        LirEmission::new().emit_text("    custom_op\n");
    }

    #[test]
    fn target_snippets_are_inline_asm_without_adding_text_markers() {
        let mut emission = LirEmission::new();
        emission.emit_inline_fmt(format_args!("    im 1")).unwrap();
        emission.emit_text("    ret\n");
        assert!(emission.lines()[0].inline_asm);
        assert!(!emission.lines()[1].inline_asm);
        assert_eq!(emission.into_text(), "    im 1\n    ret\n");
    }
}

#[cfg(test)]
mod typed_region_tests {
    use super::*;
    #[test]
    fn regions_survive_the_final_instruction_handoff() {
        let mut stream = LirEmission::new();
        stream.emit_region(LirRegion::AsmBegin).unwrap();
        stream.emit_instruction(LirInst::Nop).unwrap();
        stream.emit_region(LirRegion::AsmEnd).unwrap();
        stream.emit_region(LirRegion::VolatileBegin).unwrap();
        stream.emit_region(LirRegion::VolatileEnd).unwrap();
        let (items, _) = crate::superopt::emission_parts(stream);
        assert_eq!(
            items,
            vec![
                LirItem::Region(LirRegion::AsmBegin),
                LirItem::Inst(LirInst::Nop),
                LirItem::Region(LirRegion::AsmEnd),
                LirItem::Region(LirRegion::VolatileBegin),
                LirItem::Region(LirRegion::VolatileEnd)
            ]
        );
        let text = super::super::format_zilog_lir(&items);
        assert_eq!(super::super::parse_zilog_to_lir(&text), items);
    }
}
