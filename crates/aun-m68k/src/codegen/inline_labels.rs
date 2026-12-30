//! Scope repeated asm templates after MIR cloning, before parallel emission.
use aun_asm_core::{CommentStyle, strip_comment, strip_labels};
use std::collections::HashSet;

pub(super) fn scope_copies(program: &mut aun_ir::IrProgram) {
    let mut seen = HashSet::new();
    for (id, inst) in program
        .functions
        .iter_mut()
        .flat_map(|f| &mut f.blocks)
        .flat_map(|b| &mut b.insts)
        .enumerate()
    {
        if let aun_ir::IrInst::InlineAsm(a) = inst
            && a.template.contains(':')
            && !seen.insert(a.template.clone())
        {
            a.template = scope(&a.template, id);
        }
    }
}

fn scope(src: &str, id: usize) -> String {
    let labels: HashSet<_> = src
        .lines()
        .flat_map(|line| strip_labels(strip_comment(line, CommentStyle::Semicolon), |_| false).0)
        .collect();
    let mut out = String::new();
    for line in src.split_inclusive('\n') {
        let code = strip_comment(line, CommentStyle::Semicolon);
        let mut quote = None;
        let mut start = 0;
        for (i, c) in code
            .char_indices()
            .chain(std::iter::once((code.len(), '\0')))
        {
            if c.is_alphanumeric() || matches!(c, '_' | '.' | '$') {
                continue;
            }
            let word = &code[start..i];
            out.push_str(word);
            if quote.is_none() && labels.contains(word) {
                out.push_str(&format!("__aun_copy_{id}"));
            }
            if c == '\0' {
                break;
            }
            if quote == Some(c) {
                quote = None;
            } else if quote.is_none() && matches!(c, '\'' | '"') {
                quote = Some(c);
            }
            out.push(c);
            start = i + c.len_utf8();
        }
        out.push_str(&line[code.len()..]);
    }
    out
}

#[test]
fn copied_branches_resolve_locally() {
    let src = "lp: nop\n dbra d2, lp ; lp\n";
    let copy = scope(src, 2);
    assert_eq!(copy, "lp__aun_copy_2: nop\n dbra d2, lp__aun_copy_2 ; lp\n");
    let bin = crate::asm::assemble_m68k(&format!("{src}{copy}"), 0, 65535, None)
        .unwrap()
        .bin;
    assert_eq!(bin.len(), 12);
    assert_eq!(bin[..6], bin[6..]);
    assert_eq!(
        scope("lp: dc.b \"lp\", lp2", 1),
        "lp__aun_copy_1: dc.b \"lp\", lp2"
    );
}
