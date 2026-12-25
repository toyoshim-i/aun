//! Whole-program hook selection. Bind calls before lowering, so that the
//! selected implementation has a normal direct call edge, including in debug.
use super::*;
use std::borrow::Cow;

pub(super) struct Hook {
    name: String,
    default: String,
    selected: Option<String>,
    span: Span,
}

pub(super) fn prepare(file: &File) -> Result<(Cow<'_, File>, Vec<Hook>), Vec<Diagnostic>> {
    let mut weak = HashMap::new();
    let mut strong = HashMap::new();
    let mut hooks = Vec::new();
    let mut errors = Vec::new();
    for (i, item) in file.items.iter().enumerate() {
        let Item::Fn(f) = item else { continue };
        let mut marked = false;
        for a in &f.attrs {
            if !matches!(a.name.as_str(), "weak" | "override") {
                continue;
            }
            if marked
                || a.args.len() > 1
                || f.attrs.iter().any(|b| {
                    matches!(
                        b.name.as_str(),
                        "naked" | "entry" | "pre_init" | "interrupt" | "isr_entry" | "export_name"
                    )
                })
            {
                errors.push(Diagnostic::error(
                    "expected one hook attribute on an ordinary function",
                    a.span,
                ));
                continue;
            }
            marked = true;
            let key = a.args.first().unwrap_or(&f.name).clone();
            let map = if a.name == "weak" {
                &mut weak
            } else {
                &mut strong
            };
            if map.insert(key.clone(), i).is_some() {
                errors.push(Diagnostic::error(
                    format!("duplicate #[{}] for hook `{key}`", a.name),
                    a.span,
                ));
            }
        }
    }
    if weak.is_empty() && strong.is_empty() && errors.is_empty() {
        return Ok((Cow::Borrowed(file), hooks));
    }
    let mut out = file.clone();
    for (i, item) in file.items.iter().enumerate() {
        let Item::Fn(f) = item else { continue };
        if let Some(a) = f.attrs.iter().find(|a| a.name == "override") {
            let key = a.args.first().unwrap_or(&f.name);
            if !weak.contains_key(key) {
                errors.push(Diagnostic::error(
                    format!("no weak default for `{key}`"),
                    a.span,
                ));
            }
        } else if f.is_pub
            && weak.contains_key(&f.name)
            && !f.attrs.iter().any(|a| a.name == "weak")
            && strong.insert(f.name.clone(), i).is_some()
        {
            errors.push(Diagnostic::error(
                format!("multiple implementations of hook `{}`", f.name),
                f.span,
            ));
        }
    }
    for item in &mut out.items {
        if let Item::Fn(f) = item {
            f.attrs
                .retain(|a| !matches!(a.name.as_str(), "weak" | "override"));
        }
    }
    for (key, i) in weak {
        let Item::Fn(f) = &mut out.items[i] else {
            unreachable!()
        };
        // A hook is a source-level API, not an unconditional C export.
        f.is_exported = false;
        let Some(&j) = strong.get(&key) else {
            if f.body.stmts.is_empty() && f.body.tail.is_none() && f.ret_ty.is_none() {
                hooks.push(Hook {
                    name: f.name.clone(),
                    default: f.name.clone(),
                    selected: None,
                    span: f.span,
                });
            }
            continue;
        };
        let Item::Fn(g) = &file.items[j] else {
            unreachable!()
        };
        if g.attrs.iter().any(|a| {
            matches!(
                a.name.as_str(),
                "naked" | "entry" | "pre_init" | "interrupt" | "isr_entry"
            )
        }) {
            errors.push(Diagnostic::error(
                "hook implementation must be an ordinary function",
                g.span,
            ));
            continue;
        }
        let name = f.name.clone();
        if name == g.name {
            f.name = format!("__aun_weak_default_{i}");
        }
        hooks.push(Hook {
            name,
            default: f.name.clone(),
            selected: Some(g.name.clone()),
            span: g.span,
        });
    }
    if errors.is_empty() {
        Ok((Cow::Owned(out), hooks))
    } else {
        Err(errors)
    }
}

impl Checker {
    pub(super) fn bind_hooks(&mut self, hooks: Vec<Hook>) {
        for h in hooks {
            let Some(selected) = h.selected else {
                if let Some(sig) = self.fn_sigs.get(&h.name)
                    && !sig.is_extern
                {
                    self.empty_hooks.insert(sig.id);
                }
                continue;
            };
            let (Some(a), Some(b)) = (self.fn_sigs.get(&h.default), self.fn_sigs.get(&selected))
            else {
                self.error("missing hook definition", h.span);
                continue;
            };
            if a.is_extern
                || b.is_extern
                || a.params != b.params
                || a.ret_ty != b.ret_ty
                || a.is_unsafe != b.is_unsafe
                || a.param_ranges != b.param_ranges
                || a.ret_range != b.ret_range
                || self.fn_param_elem_ranges.get(&a.id) != self.fn_param_elem_ranges.get(&b.id)
            {
                self.error(
                    format!("signature mismatch for weak hook `{}`", h.name),
                    h.span,
                );
                continue;
            }
            self.fn_sigs.insert(h.name, b.clone());
        }
    }
}
