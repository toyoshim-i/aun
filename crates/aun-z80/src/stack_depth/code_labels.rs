//! #517 / #518 / #531: jump targets named by code labels held in registers (compiler jump tables
//! and computed jumps into unrolled local blocks) and relocated stub address expressions
//! (`<org> + (<label> - <base>)`).

use super::*;
use crate::lir::LirRegion;

pub(super) fn parse_dot_relative_target(target: &str) -> Option<i32> {
    let t = target.trim();
    if t == "." {
        return Some(0);
    }
    let rest = t.strip_prefix('.')?.trim();
    rest.parse::<i32>().ok()
}

pub(super) fn item_byte_len(item: &LirItem) -> i32 {
    match item {
        LirItem::Inst(inst) => inst.byte_len() as i32,
        LirItem::DataBytes(b) => b.len() as i32,
        LirItem::DataWords(w) => (w.len() * 2) as i32,
        _ => 0,
    }
}

pub(super) fn resolve_dot_relative_idx(
    items: &[LirItem],
    cur_idx: usize,
    rel_bytes: i32,
) -> Option<usize> {
    if rel_bytes == 0 {
        return Some(cur_idx);
    }
    if rel_bytes > 0 {
        let mut off = 0i32;
        for (k, item) in items.iter().enumerate().skip(cur_idx) {
            if k > cur_idx && off == rel_bytes {
                return Some(k);
            }
            off += item_byte_len(item);
            if k >= cur_idx && off == rel_bytes && k + 1 < items.len() {
                return Some(k + 1);
            }
        }
        return None;
    }
    let mut off = 0i32;
    for k in (0..cur_idx).rev() {
        off -= item_byte_len(&items[k]);
        if off == rel_bytes {
            return Some(k);
        }
    }
    None
}

/// Parses a numeric Z80 16-bit immediate (`0xF200`, `$F200`, `0F200h`, `#0xF200`, or decimal).
pub(super) fn parse_imm_u16(raw: &str) -> Option<u16> {
    let s = raw.trim().trim_start_matches('#').trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        return u16::from_str_radix(hex, 16).ok();
    }
    if let Some(hex) = s.strip_prefix('$') {
        return u16::from_str_radix(hex, 16).ok();
    }
    if let Some(hex) = s.strip_suffix('h').or_else(|| s.strip_suffix('H'))
        && !hex.is_empty()
        && hex.bytes().next().is_some_and(|b| b.is_ascii_digit())
    {
        return u16::from_str_radix(hex, 16).ok();
    }
    if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
        return s.parse::<u16>().ok();
    }
    None
}

fn strip_balanced_parens(mut s: &str) -> &str {
    loop {
        s = s.trim();
        let bytes = s.as_bytes();
        if bytes.len() < 2 || bytes[0] != b'(' || bytes[bytes.len() - 1] != b')' {
            return s;
        }
        let mut depth = 0i32;
        let mut wraps_whole = true;
        for (idx, &b) in bytes.iter().enumerate() {
            if b == b'(' {
                depth += 1;
            } else if b == b')' {
                depth -= 1;
                if depth == 0 && idx + 1 < bytes.len() {
                    wraps_whole = false;
                    break;
                }
            }
        }
        if wraps_whole && depth == 0 {
            s = &s[1..s.len() - 1];
        } else {
            return s;
        }
    }
}

fn is_label_token(s: &str) -> bool {
    !s.is_empty()
        && parse_imm_u16(s).is_none()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$' | b':'))
}

fn is_org_token(s: &str) -> bool {
    parse_imm_u16(s).is_some() || is_label_token(s)
}

/// Splits `s` on the single top-level occurrence of `op` (`b'+'` or `b'-'`), returning `None`
/// if `op` does not appear at depth 0 or appears more than once at depth 0.
fn split_single_top_level(s: &str, op: u8) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut pos = None;
    for (idx, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth < 0 {
                    return None;
                }
            }
            c if depth == 0 && c == op => {
                if pos.is_some() {
                    return None;
                }
                pos = Some(idx);
            }
            _ => {}
        }
    }
    if depth != 0 {
        return None;
    }
    let idx = pos?;
    Some((s[..idx].trim(), s[idx + 1..].trim()))
}

fn parse_label_diff(expr: &str) -> Option<(&str, &str)> {
    let inner = strip_balanced_parens(expr);
    if inner.contains('+') {
        return None;
    }
    let (lhs, rhs) = split_single_top_level(inner, b'-')?;
    let lhs = strip_balanced_parens(lhs);
    let rhs = strip_balanced_parens(rhs);
    (is_label_token(lhs) && is_label_token(rhs)).then_some((lhs, rhs))
}

/// #531: Parses a relocated call/jump target expression representing `<org> + (<label> - <base>)`
/// (or its equivalent commuted/unparenthesized forms: `(<label> - <base>) + <org>`,
/// `<org> + <label> - <base>`, `<label> - <base> + <org>`).
/// Returns `Some((org_token, label, base))`.
pub(super) fn parse_relocated_target(expr: &str) -> Option<(&str, &str, &str)> {
    let s = strip_balanced_parens(expr);
    // Forms with a single top-level `+`:
    //   1. `<org> + (<label> - <base>)`
    //   2. `(<label> - <base>) + <org>`
    //   3. `<label> - <base> + <org>`
    //   4. `<org> + <label> - <base>`
    if let Some((lhs, rhs)) = split_single_top_level(s, b'+') {
        if let Some((label, base)) = parse_label_diff(rhs) {
            let org = strip_balanced_parens(lhs);
            if is_org_token(org) {
                return Some((org, label, base));
            }
        }
        if let Some((label, base)) = parse_label_diff(lhs) {
            let org = strip_balanced_parens(rhs);
            if is_org_token(org) {
                return Some((org, label, base));
            }
        }
    }
    None
}

fn ext_module_prefix(label: &str) -> Option<&str> {
    if label.starts_with("__aun_ext") {
        label.split("::").next()
    } else {
        None
    }
}

impl StackDepths<'_> {
    /// Index of a uniquely defined label in the analyzed code.
    pub(super) fn local_label_idx(&self, label: &str) -> Option<usize> {
        if self.duplicates.contains(label) {
            return None;
        }
        self.labels.get(label).copied()
    }

    /// #531: Resolves `<org> + (<label> - <base>)` to `<label>` when `<org>` is a constant
    /// address (numeric literal or `.equ`) and `<base>`..=`<label>` lie in the same analyzed
    /// code block (unique labels, `base <= label`, no intervening `.org` or `asm!` boundary).
    pub(super) fn resolve_relocated_target<'b>(&self, target: &'b str) -> Option<&'b str> {
        let (org, label, base) = parse_relocated_target(target)?;
        if parse_imm_u16(org).is_none() && !self.equs.contains_key(org) {
            return None;
        }
        let base_idx = self.local_label_idx(base)?;
        let label_idx = self.local_label_idx(label)?;
        if base_idx > label_idx {
            return None;
        }
        if let (Some(a), Some(b)) = (ext_module_prefix(base), ext_module_prefix(label))
            && a != b
        {
            return None;
        }
        let crosses_boundary = self.items[base_idx..=label_idx].iter().any(|it| {
            matches!(
                it,
                LirItem::Org(_) | LirItem::Region(LirRegion::AsmBegin | LirRegion::AsmEnd)
            )
        });
        if crosses_boundary {
            return None;
        }
        Some(label)
    }

    /// Resolves a branch/call target to its underlying local label when it is a relocated
    /// stub expression and not overridden by an explicit `[stack.externs]` contract.
    pub(super) fn resolve_target<'b>(&self, target: &'b str) -> &'b str {
        if self.labels.contains_key(target) || self.lookup_extern_contract(target).is_some() {
            return target;
        }
        self.resolve_relocated_target(target).unwrap_or(target)
    }

    /// #517: the entries of a `.dw` jump table at `label` (all labels in the analyzed code).
    pub(super) fn jump_table_entries(&self, label: &str) -> Option<Vec<usize>> {
        let start = self.local_label_idx(label)?;
        let words = self.items[start + 1..].iter().find_map(|it| match it {
            LirItem::Label(_) | LirItem::Blank | LirItem::Comment(_) => None,
            LirItem::DataWords(words) => Some(Some(words)),
            _ => Some(None),
        })??;
        words
            .iter()
            .map(|w| match w {
                SymExpr::Sym(s) => self.local_label_idx(s),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .filter(|v| !v.is_empty())
    }

    /// #518: entries of a computed jump into the unrolled block at `start`: the leading run of
    /// stack- and control-neutral instructions (e.g. 8 x `ldi`). Every entry falls through the
    /// rest of the run into the same tail, so all of them reach it at the jump's depth. A run
    /// shorter than two instructions leaves nothing to select and is not resolved.
    pub(super) fn computed_entry_region(&self, start: usize) -> Option<Vec<usize>> {
        const MAX_REGION_INSTS: usize = 256;
        let mut out = Vec::new();
        for (k, item) in self.items.iter().enumerate().skip(start) {
            match item {
                LirItem::Inst(inst) => {
                    let e = inst.effects();
                    let neutral = e.flow == ControlFlow::Next
                        && matches!(e.stack, StackEffect::Adjust(0))
                        && !e.is_reg_opaque()
                        && !self.patched.contains(&k);
                    if !neutral {
                        break;
                    }
                    out.push(k);
                    if out.len() > MAX_REGION_INSTS {
                        return None;
                    }
                }
                LirItem::Label(_)
                | LirItem::Blank
                | LirItem::Comment(_)
                | LirItem::Region(_)
                | LirItem::Equ(..) => {}
                _ => break,
            }
        }
        (out.len() >= 2).then_some(out)
    }
}
