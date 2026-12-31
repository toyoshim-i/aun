//! On-demand bundled standard container loader (`include_str!`).
//!
//! Parses `std/containers.aun` only when a program references a bundled container name
//! (`Vec`, `Ring`, `BitSet`, `LinearMap`, `BinaryHeap`, `HashMap`, `DisjointSet`) that
//! is not already defined by user code, preserving single-file build ergonomics with
//! zero overhead for programs that do not use bundled containers.

use crate::ast::*;
use crate::parser::Parser;
use std::collections::HashSet;

const STD_CONTAINERS_SRC: &str = include_str!("../std/containers.aun");

const BUNDLED_NAMES: &[&str] = &[
    "Vec",
    "Ring",
    "BitSet",
    "EnumMap",
    "EnumSet",
    "LinearMap",
    "SortedMap",
    "BinaryHeap",
    "IndexedHeap",
    "HashMap",
    "HashSet",
    "FenwickTree",
    "DisjointSet",
];

/// Injects AST templates for any bundled standard containers referenced by `file`
/// (and not shadowed by user-defined items with the same name).
pub(crate) fn inject_needed_stdlib(file: &mut File) {
    let mut user_defined: HashSet<String> = HashSet::new();
    for item in &file.items {
        match item {
            Item::Struct(s) => {
                user_defined.insert(s.name.clone());
            }
            Item::TypeAlias(t) => {
                user_defined.insert(t.name.clone());
            }
            Item::Enum(e) => {
                user_defined.insert(e.name.clone());
            }
            Item::Machine(m) => {
                user_defined.insert(m.name.clone());
            }
            _ => {}
        }
    }

    let mut referenced: HashSet<String> = HashSet::new();
    for item in &file.items {
        collect_item_refs(item, &mut referenced);
    }

    let mut needed: HashSet<&str> = BUNDLED_NAMES
        .iter()
        .copied()
        .filter(|name| referenced.contains(*name) && !user_defined.contains(*name))
        .collect();
    if needed.is_empty() {
        return;
    }
    // `EnumSet` is backed by `BitSet`; pull in `BitSet` transitively unless shadowed.
    if needed.contains("EnumSet") && !user_defined.contains("BitSet") {
        needed.insert("BitSet");
    }

    let Ok(std_file) = Parser::parse_str(u16::MAX, STD_CONTAINERS_SRC) else {
        return;
    };
    let mut injected = Vec::new();
    for item in std_file.items {
        let keep = match &item {
            Item::Struct(s) => needed.contains(s.name.as_str()),
            Item::Impl(imp) => needed.contains(imp.target.as_str()),
            Item::TypeAlias(t) => needed.contains(t.name.as_str()),
            _ => false,
        };
        if keep {
            injected.push(item);
        }
    }
    injected.append(&mut file.items);
    file.items = injected;
}

fn collect_item_refs(item: &Item, out: &mut HashSet<String>) {
    match item {
        Item::Struct(s) => {
            for (_, ty, def, _) in &s.fields {
                collect_type_refs(ty, out);
                if let Some(e) = def {
                    collect_expr_refs(e, out);
                }
            }
        }
        Item::TypeAlias(t) => collect_type_refs(&t.ty, out),
        Item::Static(st) => {
            collect_type_refs(&st.ty, out);
            if let Some(e) = &st.init {
                collect_expr_refs(e, out);
            }
        }
        Item::Const(c) => {
            collect_type_refs(&c.ty, out);
            collect_expr_refs(&c.value, out);
        }
        Item::Fn(f) => collect_fn_refs(f, out),
        Item::Impl(imp) => {
            out.insert(imp.target.clone());
            for a in &imp.target_args {
                if let GenericArg::Type(t) = a {
                    collect_type_refs(t, out);
                }
            }
            for m in &imp.methods {
                collect_fn_refs(m, out);
            }
            for ob in &imp.on_blocks {
                for m in &ob.methods {
                    collect_fn_refs(m, out);
                }
            }
        }
        Item::Machine(m) => {
            for (_, ty, _) in &m.shared_fields {
                collect_type_refs(ty, out);
            }
            for st in &m.states {
                collect_state_refs(st, out);
            }
            for method in &m.methods {
                collect_fn_refs(method, out);
            }
            for ob in &m.on_blocks {
                for method in &ob.methods {
                    collect_fn_refs(method, out);
                }
            }
        }
        _ => {}
    }
}

fn collect_state_refs(st: &StateDecl, out: &mut HashSet<String>) {
    for (_, ty, _) in &st.fields {
        collect_type_refs(ty, out);
    }
    for sd in &st.statics {
        collect_type_refs(&sd.ty, out);
        if let Some(e) = &sd.init {
            collect_expr_refs(e, out);
        }
    }
    for c in &st.consts {
        collect_type_refs(&c.ty, out);
        collect_expr_refs(&c.value, out);
    }
    for f in &st.fns {
        collect_fn_refs(f, out);
    }
    for ch in &st.children {
        collect_state_refs(ch, out);
    }
}

fn collect_fn_refs(f: &FnDecl, out: &mut HashSet<String>) {
    for p in &f.params {
        collect_type_refs(&p.ty, out);
    }
    if let Some(rt) = &f.ret_ty {
        collect_type_refs(rt, out);
    }
    collect_block_refs(&f.body, out);
}

fn collect_type_refs(ty: &TypeExpr, out: &mut HashSet<String>) {
    match ty {
        TypeExpr::Generic { name, args } => {
            out.insert(name.clone());
            for a in args {
                if let GenericArg::Type(t) = a {
                    collect_type_refs(t, out);
                }
            }
        }
        TypeExpr::Named(n) => {
            out.insert(n.clone());
        }
        TypeExpr::Fixed { base, .. }
        | TypeExpr::Ranged { base, .. }
        | TypeExpr::Ref { inner: base, .. }
        | TypeExpr::VolatileRef { inner: base, .. }
        | TypeExpr::ConstSlice(base)
        | TypeExpr::Slice { inner: base, .. }
        | TypeExpr::Handle(base)
        | TypeExpr::Array { elem: base, .. }
        | TypeExpr::ArrayConst { elem: base, .. }
        | TypeExpr::Pool { elem: base, .. }
        | TypeExpr::Queue { elem: base, .. } => collect_type_refs(base, out),
        TypeExpr::FnPtr { params, ret, .. } => {
            for (p, _) in params {
                collect_type_refs(p, out);
            }
            if let Some((r, _)) = ret {
                collect_type_refs(r, out);
            }
        }
        _ => {}
    }
}

fn collect_block_refs(b: &Block, out: &mut HashSet<String>) {
    for s in &b.stmts {
        collect_stmt_refs(s, out);
    }
    if let Some(t) = &b.tail {
        collect_expr_refs(t, out);
    }
}

fn collect_stmt_refs(s: &Stmt, out: &mut HashSet<String>) {
    match s {
        Stmt::LetConcat { bindings, init, .. } => {
            for b in bindings {
                collect_type_refs(&b.ty, out);
            }
            collect_expr_refs(init, out);
        }
        Stmt::Let { ty, init, .. } => {
            if let Some(t) = ty {
                collect_type_refs(t, out);
            }
            collect_expr_refs(init, out);
        }
        Stmt::Assign { target, value, .. } => {
            collect_expr_refs(target, out);
            collect_expr_refs(value, out);
        }
        Stmt::Expr(e) | Stmt::Return(Some(e), _) => collect_expr_refs(e, out),
        Stmt::While { cond, body, .. } => {
            collect_expr_refs(cond, out);
            collect_block_refs(body, out);
        }
        Stmt::Loop { body, .. } | Stmt::ForBank { body, .. } => collect_block_refs(body, out),
        Stmt::For {
            start, end, body, ..
        } => {
            collect_expr_refs(start, out);
            collect_expr_refs(end, out);
            collect_block_refs(body, out);
        }
        Stmt::ForBcd { value, body, .. }
        | Stmt::ForPool {
            pool: value, body, ..
        }
        | Stmt::ForIterable {
            iterable: value,
            body,
            ..
        } => {
            collect_expr_refs(value, out);
            collect_block_refs(body, out);
        }
        _ => {}
    }
}

fn collect_expr_refs(e: &Expr, out: &mut HashSet<String>) {
    match &e.kind {
        ExprKind::GenericPath { base, args, .. } => {
            if let Some(first) = base.first() {
                out.insert(first.clone());
            }
            for a in args {
                if let GenericArg::Type(t) = a {
                    collect_type_refs(t, out);
                }
            }
        }
        ExprKind::TypeIntrinsic { ty, .. } => collect_type_refs(ty, out),
        ExprKind::Cast { expr, ty, .. } => {
            collect_expr_refs(expr, out);
            collect_type_refs(ty, out);
        }
        ExprKind::Call { callee, args } => {
            collect_expr_refs(callee, out);
            for a in args {
                collect_expr_refs(a, out);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_expr_refs(receiver, out);
            for a in args {
                collect_expr_refs(a, out);
            }
        }
        ExprKind::Unary { expr, .. }
        | ExprKind::Ref { expr, .. }
        | ExprKind::Deref(expr)
        | ExprKind::Field { base: expr, .. }
        | ExprKind::IsState { expr, .. }
        | ExprKind::Assert { cond: expr }
        | ExprKind::ConstAssert { cond: expr, .. }
        | ExprKind::BcdFrom { bytes: expr, .. } => collect_expr_refs(expr, out),
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Index {
            base: lhs,
            index: rhs,
        } => {
            collect_expr_refs(lhs, out);
            collect_expr_refs(rhs, out);
        }
        ExprKind::SliceIndex {
            base, start, end, ..
        } => {
            collect_expr_refs(base, out);
            if let Some(s) = start {
                collect_expr_refs(s, out);
            }
            if let Some(e) = end {
                collect_expr_refs(e, out);
            }
        }
        ExprKind::StructLit { fields, rest, .. } => {
            for (_, v) in fields {
                collect_expr_refs(v, out);
            }
            if let StructLitRest::Base(b) = rest {
                collect_expr_refs(b, out);
            }
        }
        ExprKind::ArrayLit(es) | ExprKind::Concat(es) => {
            for v in es {
                collect_expr_refs(v, out);
            }
        }
        ExprKind::ArrayRepeat { val, .. } => collect_expr_refs(val, out),
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        }
        | ExprKind::IfConst {
            cond,
            then_block,
            else_branch,
        } => {
            collect_expr_refs(cond, out);
            collect_block_refs(then_block, out);
            if let Some(eb) = else_branch {
                collect_expr_refs(eb, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_expr_refs(scrutinee, out);
            for (_, body) in arms {
                collect_expr_refs(body, out);
            }
        }
        ExprKind::Block(b)
        | ExprKind::WithBank { body: b, .. }
        | ExprKind::Critical { body: b }
        | ExprKind::Unsafe { body: b } => collect_block_refs(b, out),
        ExprKind::Transit { fields, .. } => {
            for (_, v) in fields {
                collect_expr_refs(v, out);
            }
        }
        _ => {}
    }
}
