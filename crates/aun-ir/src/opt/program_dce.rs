use crate::*;
use std::collections::{HashSet, VecDeque};

/// Visits every symbol referenced in an `asm!` or `#[naked]` template:
/// - `@aun_sym(name)` placeholders produced by `{...}` interpolation, and
/// - raw operand identifier tokens (e.g. `call _stage1_on_target_hit` in migrated `.s`
///   `#[naked]` bodies), skipping comments, label definitions, and instruction mnemonics (#290).
fn for_each_asm_sym(template: &str, mut f: impl FnMut(&str)) {
    let mut rest = template;
    while let Some(pos) = rest.find("@aun_sym(") {
        let after = &rest[pos + "@aun_sym(".len()..];
        if let Some(end) = after.find(')') {
            let sym = after[..end].trim();
            if !sym.is_empty() {
                f(sym);
            }
            rest = &after[end + 1..];
        } else {
            break;
        }
    }

    for raw_line in template.lines() {
        let code = raw_line.split(';').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        // Strip leading label definition(s) `foo:` / `foo::`.
        let mut after_lbl = code;
        while let Some((head, tail)) = after_lbl.split_once(':') {
            let h = head.trim();
            if !h.is_empty()
                && !h.contains(char::is_whitespace)
                && h.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'$')
            {
                after_lbl = tail.trim_start_matches(':').trim_start();
            } else {
                break;
            }
        }
        if after_lbl.is_empty() {
            continue;
        }
        // Skip the instruction mnemonic (first whitespace-delimited token) and scan operand tokens.
        let Some((_, operands)) = after_lbl.split_once(char::is_whitespace) else {
            continue;
        };
        let bytes = operands.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let tok = &operands[start..i];
                if tok != "aun_sym" {
                    f(tok);
                }
            } else {
                i += 1;
            }
        }
    }
}

/// Visits every identifier or module-qualified path referenced in a bare port-value expression
/// such as `G_IRQ_LEVEL`, `hw::G_IRQ_LEVEL | 0x80`, or `@aun_sym(G_IRQ_LEVEL)` (unlike
/// [`for_each_asm_sym`], value expressions have no leading assembly mnemonic to skip).
fn for_each_expr_sym(expr: &str, mut f: impl FnMut(&str)) {
    let bytes = expr.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_digit() {
            // Skip decimal/hex/binary/octal integer literals so `0x7F` does not yield `x7F`.
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
                    i += 1;
                } else if bytes[i] == b':' && bytes.get(i + 1) == Some(&b':') {
                    i += 2;
                } else {
                    break;
                }
            }
            let tok = &expr[start..i];
            if tok != "aun_sym" {
                f(tok);
            }
        } else {
            i += 1;
        }
    }
}

fn asm_sym_matches(
    sym: &str,
    name: &str,
    export_name: Option<&str>,
    symbol_prefix: Option<&str>,
) -> bool {
    let zsym = name.replace("::", "__");
    if sym == name || export_name == Some(sym) || sym == zsym {
        return true;
    }
    if let Some(pfx) = symbol_prefix
        && !pfx.is_empty()
    {
        if sym.strip_prefix(pfx) == Some(zsym.as_str()) {
            return true;
        }
    } else if !zsym.starts_with('_') && sym.strip_prefix('_') == Some(zsym.as_str()) {
        return true;
    }
    false
}

/// Clears bodies/locals of unreachable private functions after whole-program inlining so
/// zero-caller helpers (e.g., functions inlined into all call sites) emit 0 bytes downstream.
pub fn eliminate_unreachable_functions(program: &mut IrProgram) -> bool {
    eliminate_unreachable_functions_with_options(program, false)
}

/// Like [`eliminate_unreachable_functions`], optionally retaining `#[test]` / `#[mock]` roots.
pub fn eliminate_unreachable_functions_with_options(
    program: &mut IrProgram,
    keep_test_roots: bool,
) -> bool {
    let n = program.functions.len();
    if n == 0 {
        return false;
    }
    let mut reachable = vec![false; n];
    let mut work = VecDeque::new();
    let mark = |fid: usize, reachable: &mut [bool], work: &mut VecDeque<usize>| {
        if fid < reachable.len() && !reachable[fid] {
            reachable[fid] = true;
            work.push_back(fid);
        }
    };

    for (i, f) in program.functions.iter().enumerate() {
        if f.is_pub
            || f.export_name.is_some()
            || f.name == "main"
            || program.entry_fn == Some(f.id)
            || program.pre_init_fn == Some(f.id)
            || (keep_test_roots && (f.is_test || f.mock_target.is_some()))
            || f.interrupt_source.is_some()
            || program.is_isr_root(f)
        {
            mark(i, &mut reachable, &mut work);
        }
    }
    if let Some(target) = &program.target {
        if let Some(ref swap_fn) = target.on_swap_fn
            && let Some(fid) = program.functions.iter().position(|f| f.name == *swap_fn)
        {
            mark(fid, &mut reachable, &mut work);
        }
        for slot in &target.overlay_slots {
            if let Some(ref lfn) = slot.load_fn
                && let Some(fid) = program.functions.iter().position(|f| f.name == *lfn)
            {
                mark(fid, &mut reachable, &mut work);
            }
        }
    }
    let prune_dead_machine_methods = !keep_test_roots
        && program
            .functions
            .iter()
            .any(|f| f.name == "main" || program.entry_fn == Some(f.id));
    let mut live_dispatch_methods: HashSet<(u32, String)> = HashSet::new();
    let mark_dispatch_method = |program: &IrProgram,
                                mid: u32,
                                mname: &str,
                                live_dispatch: &mut HashSet<(u32, String)>,
                                reachable: &mut [bool],
                                work: &mut VecDeque<usize>| {
        if live_dispatch.insert((mid, mname.to_string()))
            && let Some(m) = program.machines.iter().find(|m| m.id == mid)
        {
            for st in &m.states {
                if let Some(&fid) = st.methods.get(mname) {
                    mark(fid as usize, reachable, work);
                }
            }
        }
    };

    for m in &program.machines {
        for st in &m.states {
            if let Some(fid) = st.on_enter {
                mark(fid as usize, &mut reachable, &mut work);
            }
            if let Some(fid) = st.on_exit {
                mark(fid as usize, &mut reachable, &mut work);
            }
            for (mname, &fid) in &st.methods {
                let keep_root = !prune_dead_machine_methods
                    || program
                        .functions
                        .get(fid as usize)
                        .is_some_and(|f| f.is_pub || f.export_name.is_some());
                if keep_root {
                    mark_dispatch_method(
                        program,
                        m.id,
                        mname,
                        &mut live_dispatch_methods,
                        &mut reachable,
                        &mut work,
                    );
                }
            }
        }
    }

    for naked in program.naked_bodies.values() {
        for_each_asm_sym(&naked.template, |sym| {
            for (fi, f) in program.functions.iter().enumerate() {
                if asm_sym_matches(sym, &f.name, f.export_name.as_deref(), None) {
                    mark(fi, &mut reachable, &mut work);
                }
            }
            for m in &program.machines {
                let m_prefix = m.name.replace("::", "__");
                for st in &m.states {
                    for mname in st.methods.keys() {
                        let disp_sym = format!("{m_prefix}_disp_{mname}");
                        if asm_sym_matches(sym, &disp_sym, None, None) {
                            mark_dispatch_method(
                                program,
                                m.id,
                                mname,
                                &mut live_dispatch_methods,
                                &mut reachable,
                                &mut work,
                            );
                        }
                    }
                }
            }
        });
    }

    if work.is_empty() {
        return false;
    }

    while let Some(fi) = work.pop_front() {
        for bb in &program.functions[fi].blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::Call { func, .. } => {
                        mark(*func as usize, &mut reachable, &mut work);
                    }
                    IrInst::AddrFn {
                        target: IrFnTarget::Fn(func),
                        ..
                    } => {
                        mark(*func as usize, &mut reachable, &mut work);
                    }
                    IrInst::StateDispatch {
                        machine_id, method, ..
                    } => {
                        mark_dispatch_method(
                            program,
                            *machine_id,
                            method,
                            &mut live_dispatch_methods,
                            &mut reachable,
                            &mut work,
                        );
                    }
                    IrInst::ExternCall { extern_fn, .. } => {
                        if let Some(ef) = program.externs.get(*extern_fn as usize) {
                            for m in &program.machines {
                                let prefix = format!("{}_disp_", m.name.replace("::", "__"));
                                if let Some(mname) = ef.name.strip_prefix(&prefix) {
                                    mark_dispatch_method(
                                        program,
                                        m.id,
                                        mname,
                                        &mut live_dispatch_methods,
                                        &mut reachable,
                                        &mut work,
                                    );
                                }
                            }
                        }
                    }
                    IrInst::InlineAsm(asm) => {
                        for_each_asm_sym(&asm.template, |sym| {
                            for (tfi, tf) in program.functions.iter().enumerate() {
                                if asm_sym_matches(sym, &tf.name, tf.export_name.as_deref(), None) {
                                    mark(tfi, &mut reachable, &mut work);
                                }
                            }
                            for m in &program.machines {
                                let m_prefix = m.name.replace("::", "__");
                                for st in &m.states {
                                    for mname in st.methods.keys() {
                                        let disp_sym = format!("{m_prefix}_disp_{mname}");
                                        if asm_sym_matches(sym, &disp_sym, None, None) {
                                            mark_dispatch_method(
                                                program,
                                                m.id,
                                                mname,
                                                &mut live_dispatch_methods,
                                                &mut reachable,
                                                &mut work,
                                            );
                                        }
                                    }
                                }
                            }
                        });
                    }
                    _ => {}
                }
            }
        }
    }

    let mut changed = false;
    if prune_dead_machine_methods {
        for m in &mut program.machines {
            let mid = m.id;
            for st in &mut m.states {
                let before = st.methods.len();
                st.methods
                    .retain(|mname, _| live_dispatch_methods.contains(&(mid, mname.clone())));
                if st.methods.len() != before {
                    changed = true;
                }
            }
        }
    }
    for (i, f) in program.functions.iter_mut().enumerate() {
        if !reachable[i] && !f.blocks.is_empty() {
            f.blocks.clear();
            f.locals.clear();
            f.param_count = 0;
            f.next_val = 0;
            changed = true;
        }
    }
    changed
}

/// One dead function or global eliminated by whole-program `--format bin` LTO DCE (`W001`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EliminatedItem {
    pub kind: &'static str,
    pub name: String,
    pub est_bytes: usize,
}

/// Whole-program dead function & global elimination for `--format bin` builds.
///
/// Unlike [`eliminate_unreachable_functions`], this treats plain `pub fn` (used for
/// cross-module visibility inside `.aun`) as non-roots when the program has at least one
/// true entry root (`main`, `#[export]`, ISR, `on_swap`, `overlay_slot.load_fn`,
/// or a symbol referenced by an external `.s` module). Also compacts unreferenced
/// `const` / `static` globals and remaps `IrInst::AddrGlobal` indices.
pub fn eliminate_dead_whole_program_bin(
    program: &mut IrProgram,
    ext_referenced_syms: &HashSet<String>,
    symbol_prefix: Option<&str>,
) -> Vec<EliminatedItem> {
    let n = program.functions.len();
    let sym_referenced = |name: &str, export_name: Option<&str>| -> bool {
        let zsym = name.replace("::", "__");
        if ext_referenced_syms.contains(name) || ext_referenced_syms.contains(&zsym) {
            return true;
        }
        if let Some(exp) = export_name
            && ext_referenced_syms.contains(exp)
        {
            return true;
        }
        if let Some(pfx) = symbol_prefix
            && !pfx.is_empty()
        {
            let prefixed = format!("{pfx}{zsym}");
            if ext_referenced_syms.contains(&prefixed) {
                return true;
            }
        } else if !zsym.starts_with('_') && ext_referenced_syms.contains(&format!("_{zsym}")) {
            return true;
        }
        false
    };

    let mut reachable = vec![false; n];
    let mut work = VecDeque::new();
    let mark = |fid: usize, reachable: &mut [bool], work: &mut VecDeque<usize>| {
        if fid < reachable.len() && !reachable[fid] {
            reachable[fid] = true;
            work.push_back(fid);
        }
    };

    for (i, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        if f.name == "main"
            || program.entry_fn == Some(f.id)
            || program.pre_init_fn == Some(f.id)
            || f.export_name.is_some()
            || f.interrupt_source.is_some()
            || program.is_isr_root(f)
            || sym_referenced(&f.name, f.export_name.as_deref())
        {
            mark(i, &mut reachable, &mut work);
        }
    }
    if let Some(target) = &program.target {
        if let Some(ref swap_fn) = target.on_swap_fn
            && let Some(fid) = program.functions.iter().position(|f| f.name == *swap_fn)
        {
            mark(fid, &mut reachable, &mut work);
        }
        for slot in &target.overlay_slots {
            if let Some(ref lfn) = slot.load_fn
                && let Some(fid) = program.functions.iter().position(|f| f.name == *lfn)
            {
                mark(fid, &mut reachable, &mut work);
            }
        }
    }
    let mut live_dispatch_methods: HashSet<(u32, String)> = HashSet::new();
    let mark_dispatch_method = |program: &IrProgram,
                                mid: u32,
                                mname: &str,
                                live_dispatch: &mut HashSet<(u32, String)>,
                                reachable: &mut [bool],
                                work: &mut VecDeque<usize>| {
        if live_dispatch.insert((mid, mname.to_string()))
            && let Some(m) = program.machines.iter().find(|m| m.id == mid)
        {
            for st in &m.states {
                if let Some(&fid) = st.methods.get(mname) {
                    mark(fid as usize, reachable, work);
                }
            }
        }
    };

    for m in &program.machines {
        let m_prefix = m.name.replace("::", "__");
        let mut all_methods: HashSet<&str> = HashSet::new();
        for st in &m.states {
            if let Some(fid) = st.on_enter {
                mark(fid as usize, &mut reachable, &mut work);
            }
            if let Some(fid) = st.on_exit {
                mark(fid as usize, &mut reachable, &mut work);
            }
            for (mname, &fid) in &st.methods {
                all_methods.insert(mname.as_str());
                // Preserve any method whose state implementation is externally exported or
                // referenced by external assembly (#765).
                if let Some(f) = program.functions.get(fid as usize)
                    && (f.export_name.is_some()
                        || sym_referenced(&f.name, f.export_name.as_deref()))
                {
                    mark_dispatch_method(
                        program,
                        m.id,
                        mname,
                        &mut live_dispatch_methods,
                        &mut reachable,
                        &mut work,
                    );
                }
            }
        }
        // Preserve any dispatch stub `{M}_disp_{method}` referenced by external assembly.
        for mname in all_methods {
            let disp_sym = format!("{m_prefix}_disp_{mname}");
            if sym_referenced(&disp_sym, None) {
                mark_dispatch_method(
                    program,
                    m.id,
                    mname,
                    &mut live_dispatch_methods,
                    &mut reachable,
                    &mut work,
                );
            }
        }
    }

    for naked in program.naked_bodies.values() {
        for_each_asm_sym(&naked.template, |sym| {
            for (fi, f) in program.functions.iter().enumerate() {
                if !f.is_test
                    && !f.blocks.is_empty()
                    && asm_sym_matches(sym, &f.name, f.export_name.as_deref(), symbol_prefix)
                {
                    mark(fi, &mut reachable, &mut work);
                }
            }
            for m in &program.machines {
                let m_prefix = m.name.replace("::", "__");
                for st in &m.states {
                    for mname in st.methods.keys() {
                        let disp_sym = format!("{m_prefix}_disp_{mname}");
                        if asm_sym_matches(sym, &disp_sym, None, symbol_prefix) {
                            mark_dispatch_method(
                                program,
                                m.id,
                                mname,
                                &mut live_dispatch_methods,
                                &mut reachable,
                                &mut work,
                            );
                        }
                    }
                }
            }
        });
    }

    // If no executable entry root exists (e.g. library-only compilation), keep all pub items.
    if work.is_empty() {
        return Vec::new();
    }

    while let Some(fi) = work.pop_front() {
        for bb in &program.functions[fi].blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::Call { func, .. } => {
                        mark(*func as usize, &mut reachable, &mut work);
                    }
                    IrInst::AddrFn {
                        target: IrFnTarget::Fn(func),
                        ..
                    } => {
                        mark(*func as usize, &mut reachable, &mut work);
                    }
                    IrInst::StateDispatch {
                        machine_id, method, ..
                    } => {
                        mark_dispatch_method(
                            program,
                            *machine_id,
                            method,
                            &mut live_dispatch_methods,
                            &mut reachable,
                            &mut work,
                        );
                    }
                    IrInst::ExternCall { extern_fn, .. } => {
                        if let Some(ef) = program.externs.get(*extern_fn as usize) {
                            for m in &program.machines {
                                let prefix = format!("{}_disp_", m.name.replace("::", "__"));
                                if let Some(mname) = ef.name.strip_prefix(&prefix) {
                                    mark_dispatch_method(
                                        program,
                                        m.id,
                                        mname,
                                        &mut live_dispatch_methods,
                                        &mut reachable,
                                        &mut work,
                                    );
                                }
                            }
                        }
                    }
                    IrInst::InlineAsm(asm) => {
                        for_each_asm_sym(&asm.template, |sym| {
                            for (tfi, tf) in program.functions.iter().enumerate() {
                                if !tf.is_test
                                    && !tf.blocks.is_empty()
                                    && asm_sym_matches(
                                        sym,
                                        &tf.name,
                                        tf.export_name.as_deref(),
                                        symbol_prefix,
                                    )
                                {
                                    mark(tfi, &mut reachable, &mut work);
                                }
                            }
                            for m in &program.machines {
                                let m_prefix = m.name.replace("::", "__");
                                for st in &m.states {
                                    for mname in st.methods.keys() {
                                        let disp_sym = format!("{m_prefix}_disp_{mname}");
                                        if asm_sym_matches(sym, &disp_sym, None, symbol_prefix) {
                                            mark_dispatch_method(
                                                program,
                                                m.id,
                                                mname,
                                                &mut live_dispatch_methods,
                                                &mut reachable,
                                                &mut work,
                                            );
                                        }
                                    }
                                }
                            }
                        });
                    }
                    _ => {}
                }
            }
        }
    }

    // Prune unreachable machine dispatch methods from every state so backends omit their
    // patch stubs, jump-table entries, and dead state overrides (#765).
    for m in &mut program.machines {
        let mid = m.id;
        for st in &mut m.states {
            st.methods
                .retain(|mname, _| live_dispatch_methods.contains(&(mid, mname.clone())));
        }
    }

    let mut eliminated: Vec<EliminatedItem> = Vec::new();
    for (i, f) in program.functions.iter_mut().enumerate() {
        if !f.is_test && !f.blocks.is_empty() && !reachable[i] {
            if !f.name.starts_with("__") {
                eliminated.push(EliminatedItem {
                    kind: "function",
                    name: f.name.clone(),
                    est_bytes: 0,
                });
            }
            f.blocks.clear();
            f.locals.clear();
            f.param_count = 0;
            f.next_val = 0;
        }
    }

    // Collect referenced globals from all remaining live functions.
    let ng = program.globals.len();
    let mut live_global = vec![false; ng];
    for (gid, g) in program.globals.iter().enumerate() {
        if g.is_extern
            || g.export_name.is_some()
            || g.fixed_addr.is_some()
            || g.export_asm_layout.is_some()
            || sym_referenced(&g.name, g.export_name.as_deref())
        {
            live_global[gid] = true;
        }
    }
    for naked in program.naked_bodies.values() {
        for_each_asm_sym(&naked.template, |sym| {
            for (gi, g) in program.globals.iter().enumerate() {
                if asm_sym_matches(sym, &g.name, g.export_name.as_deref(), symbol_prefix) {
                    live_global[gi] = true;
                }
            }
        });
    }
    // #831 / #1072: Treat symbols referenced in `target` bank switches and interrupt controller
    // hooks (`disable`/`enable`/`rearm`) as GC roots so DCE does not drop them.
    // `disable_asm`/`enable_asm` are assembly templates (`for_each_asm_sym`), whereas `val_expr`
    // in `PortWriteOp` is a bare value expression (`G_IRQ_LEVEL`, `G_BANK | 0x80`) with no
    // leading instruction mnemonic (`for_each_expr_sym`).
    if let Some(target) = &program.target {
        let mut mark_sym = |sym: &str| {
            for (gi, g) in program.globals.iter().enumerate() {
                if asm_sym_matches(sym, &g.name, g.export_name.as_deref(), symbol_prefix) {
                    live_global[gi] = true;
                }
            }
        };
        for bg in &target.bank_groups {
            for (_, ops) in &bg.switches {
                for op in ops {
                    for_each_expr_sym(&op.val_expr, &mut mark_sym);
                }
            }
        }
        for ic in &target.interrupt_controllers {
            for_each_asm_sym(&ic.disable_asm, &mut mark_sym);
            for_each_asm_sym(&ic.enable_asm, &mut mark_sym);
            for op in &ic.default_rearm {
                for_each_expr_sym(&op.val_expr, &mut mark_sym);
            }
            for src in &ic.sources {
                for op in &src.rearm {
                    for_each_expr_sym(&op.val_expr, &mut mark_sym);
                }
            }
        }
    }
    for f in &program.functions {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrGlobal { global, .. } => {
                        let gi = *global as usize;
                        if gi < ng {
                            live_global[gi] = true;
                        }
                    }
                    IrInst::InlineAsm(asm) => {
                        for_each_asm_sym(&asm.template, |sym| {
                            for (gi, g) in program.globals.iter().enumerate() {
                                if asm_sym_matches(
                                    sym,
                                    &g.name,
                                    g.export_name.as_deref(),
                                    symbol_prefix,
                                ) {
                                    live_global[gi] = true;
                                }
                            }
                        });
                    }
                    _ => {}
                }
            }
        }
    }

    if live_global.iter().any(|&live| !live) {
        let mut remap: Vec<u32> = vec![0; ng];
        let mut new_globals = Vec::with_capacity(ng);
        for (old_id, g) in program.globals.iter().enumerate() {
            if live_global[old_id] {
                remap[old_id] = new_globals.len() as u32;
                new_globals.push(g.clone());
            } else if !g.name.starts_with("__") {
                let sz = if g.in_rom && !g.init.is_empty() {
                    g.init.len()
                } else {
                    program.type_size(&g.ty) as usize
                };
                eliminated.push(EliminatedItem {
                    kind: if g.in_rom { "const" } else { "static" },
                    name: g.name.clone(),
                    est_bytes: sz,
                });
            }
        }
        program.globals = new_globals;
        for f in &mut program.functions {
            for bb in &mut f.blocks {
                for inst in &mut bb.insts {
                    if let IrInst::AddrGlobal { global, .. } = inst {
                        *global = remap[*global as usize];
                    }
                }
            }
        }
    }

    eliminated
}

/// In whole-program binary builds (not relocatable library/object builds such as `--format sdasz80`),
/// internalizes unexported `pub fn` helpers that are called internally, not referenced by external
/// assembly / `asm!` / `#[naked]` / function pointers / overlay hooks, and take either `>= 3`
/// parameters or a slice parameter, so `split_slice_params`, register ABI, and overlay helper
/// cloning apply before loop optimization (#404, #972).
pub fn internalize_whole_program_pub_fns(prog: &mut IrProgram, excluded: &[u32]) -> bool {
    let has_main = prog
        .functions
        .iter()
        .any(|f| f.name == "main" && !f.blocks.is_empty());
    if !has_main {
        return false;
    }
    let mut called: HashSet<u32> = HashSet::new();
    let mut addr_taken: HashSet<u32> = HashSet::new();
    let mut asm_syms: HashSet<String> = HashSet::new();
    let mut record_asm_tokens = |template: &str| {
        for tok in template.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
            if !tok.is_empty() {
                asm_syms.insert(tok.to_string());
            }
        }
    };
    for f in &prog.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::Call { func, .. } => {
                        called.insert(*func);
                    }
                    IrInst::AddrFn {
                        target: IrFnTarget::Fn(fid),
                        ..
                    } => {
                        addr_taken.insert(*fid);
                    }
                    IrInst::InlineAsm(asm) => record_asm_tokens(&asm.template),
                    _ => {}
                }
            }
        }
    }
    for body in prog.naked_bodies.values() {
        record_asm_tokens(&body.template);
    }
    let mut hooks: HashSet<String> = HashSet::new();
    if let Some(t) = &prog.target {
        if let Some(ref s) = t.on_swap_fn {
            hooks.insert(s.clone());
        }
        for slot in &t.overlay_slots {
            if let Some(ref l) = slot.load_fn {
                hooks.insert(l.clone());
            }
        }
    }
    let mut changed = false;
    for f in &mut prog.functions {
        if !f.is_pub
            || f.export_name.is_some()
            || f.is_fixed_abi
            || f.name == "main"
            || prog.entry_fn == Some(f.id)
            || f.is_test
            || f.interrupt_source.is_some()
            || f.blocks.is_empty()
            || excluded.contains(&f.id)
            || !called.contains(&f.id)
            || addr_taken.contains(&f.id)
            || hooks.contains(&f.name)
            || asm_syms.contains(&f.name)
            || asm_syms.contains(&f.name.replace("::", "__"))
        {
            continue;
        }
        let has_slice_param = f
            .locals
            .iter()
            .take(f.param_count)
            .any(|l| matches!(l.ty, IrType::Slice { .. } | IrType::ConstSlice(_)));
        if f.param_count >= 3 || has_slice_param {
            f.is_pub = false;
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_fn(id: u32, name: &str, blocks: Vec<BasicBlock>) -> IrFunction {
        IrFunction {
            id,
            name: name.into(),
            param_count: 0,
            is_pub: false,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            locals: vec![],
            ret_ty: IrType::Unit,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks,
            next_val: 0,
            ..Default::default()
        }
    }

    #[test]
    fn issue273_preserves_globals_and_fns_referenced_only_in_asm_templates() {
        let mut prog = IrProgram::default();
        let make_global = |name: &str| IrGlobal {
            name: name.into(),
            ty: IrType::Int(IntType::U8),
            is_pub: false,
            mutable: true,
            in_rom: false,
            volatile: false,
            fixed_addr: None,
            is_extern: false,
            align: 1,
            soa: false,
            space: None,
            owner_state: None,
            owned_by_irq: None,
            export_name: None,
            zero_on_enter: false,
            export_asm_layout: None,
            init: vec![0],
        };
        prog.globals.push(make_global("G_VRTC"));
        prog.globals.push(make_global("G_DEAD"));
        prog.functions.push(empty_fn(
            0,
            "main",
            vec![BasicBlock {
                id: 0,
                insts: vec![IrInst::InlineAsm(Box::new(InlineAsmInst {
                    template: "ld a, (@aun_sym(G_VRTC))\ncall @aun_sym(asm_helper)".into(),
                    inputs: vec![],
                    outputs: vec![],
                    dst: None,
                    clobbers: Some(vec!["A".into()]),
                }))],
                term: Terminator::Return(None),
            }],
        ));
        prog.functions.push(empty_fn(
            1,
            "asm_helper",
            vec![BasicBlock {
                id: 0,
                insts: vec![],
                term: Terminator::Return(None),
            }],
        ));
        prog.functions.push(empty_fn(
            2,
            "dead_helper",
            vec![BasicBlock {
                id: 0,
                insts: vec![],
                term: Terminator::Return(None),
            }],
        ));
        prog.entry_fn = Some(0);

        let eliminated = eliminate_dead_whole_program_bin(&mut prog, &HashSet::new(), None);
        assert!(prog.globals.iter().any(|g| g.name == "G_VRTC"));
        assert!(!prog.globals.iter().any(|g| g.name == "G_DEAD"));
        assert!(!prog.functions[1].blocks.is_empty());
        assert!(prog.functions[2].blocks.is_empty());
        assert!(eliminated.iter().any(|e| e.name == "G_DEAD"));
        assert!(eliminated.iter().any(|e| e.name == "dead_helper"));
        assert!(!eliminated.iter().any(|e| e.name == "G_VRTC"));
        assert!(!eliminated.iter().any(|e| e.name == "asm_helper"));
    }

    #[test]
    fn issue290_preserves_underscore_prefixed_fns_and_globals_in_naked_and_asm() {
        let mut prog = IrProgram::default();
        prog.functions.push(empty_fn(
            0,
            "main",
            vec![BasicBlock {
                id: 0,
                insts: vec![IrInst::InlineAsm(Box::new(InlineAsmInst {
                    template: "call @aun_sym(_asm_target)".into(),
                    inputs: vec![],
                    outputs: vec![],
                    dst: None,
                    clobbers: Some(vec![]),
                }))],
                term: Terminator::Return(None),
            }],
        ));
        prog.functions.push(empty_fn(
            1,
            "stage1_on_target_hit",
            vec![BasicBlock {
                id: 0,
                insts: vec![],
                term: Terminator::Return(None),
            }],
        ));
        prog.functions.push(empty_fn(
            2,
            "asm_target",
            vec![BasicBlock {
                id: 0,
                insts: vec![],
                term: Terminator::Return(None),
            }],
        ));
        prog.functions.push(empty_fn(
            3,
            "dead_fn",
            vec![BasicBlock {
                id: 0,
                insts: vec![],
                term: Terminator::Return(None),
            }],
        ));
        prog.naked_bodies.insert(
            0,
            NakedAsmBody {
                template: "    call _stage1_on_target_hit\n    ret\n".into(),
                is_pub: false,
                export_name: None,
            },
        );
        prog.entry_fn = Some(0);

        let eliminated = eliminate_dead_whole_program_bin(&mut prog, &HashSet::new(), None);
        assert!(
            !prog.functions[1].blocks.is_empty(),
            "issue #290: _stage1_on_target_hit called from #[naked] must survive DCE"
        );
        assert!(
            !prog.functions[2].blocks.is_empty(),
            "issue #290: _asm_target called from asm! must survive DCE"
        );
        assert!(
            prog.functions[3].blocks.is_empty(),
            "unreferenced dead_fn must still be eliminated"
        );
        assert!(eliminated.iter().any(|e| e.name == "dead_fn"));
        assert!(!eliminated.iter().any(|e| e.name == "stage1_on_target_hit"));
    }

    #[test]
    fn issue1072_preserves_globals_referenced_only_in_rearm_and_bank_switch_val_exprs() {
        let mut prog = IrProgram::default();
        let make_global = |name: &str| IrGlobal {
            name: name.into(),
            ty: IrType::Int(IntType::U8),
            mutable: true,
            is_pub: false,
            volatile: false,
            in_rom: false,
            fixed_addr: None,
            is_extern: false,
            align: 1,
            soa: false,
            space: None,
            owner_state: None,
            owned_by_irq: None,
            export_name: None,
            zero_on_enter: false,
            export_asm_layout: None,
            init: vec![0x08],
        };
        for name in ["G_IRQ_LEVEL", "hw::G_SRC_REARM", "G_BANK_SHADOW", "G_DEAD"] {
            prog.globals.push(make_global(name));
        }
        prog.target = Some(TargetDef {
            name: "pc88sr".into(),
            arch: "z80".into(),
            variant: None,
            spaces: vec![SpaceDef {
                name: "MainRam".into(),
                kind: IrAddrSpace::Ram,
                start: 0x0100,
                end: 0xBFFF,
            }],
            stacks: Vec::new(),
            bank_groups: vec![BankGroupDef {
                name: "Vram".into(),
                start: 0xC000,
                end: 0xFFFF,
                banks: vec![BankDef {
                    name: "Main".into(),
                    start: 0xC000,
                    end: 0xFFFF,
                    requires_di: false,
                }],
                default_banks: vec!["Main".into()],
                switches: vec![(
                    vec!["Main".into()],
                    vec![PortWriteOp {
                        port: 0x31,
                        val_expr: "G_BANK_SHADOW | 0x01".into(),
                    }],
                )],
            }],
            interrupt_controllers: vec![IntCtrlDef {
                name: "IrqCtrl".into(),
                disable_asm: "di".into(),
                enable_asm: "ei".into(),
                vector_table: Some((0x0200, 8)),
                default_rearm: vec![PortWriteOp {
                    port: 0xE4,
                    val_expr: "G_IRQ_LEVEL".into(),
                }],
                sources: vec![IntSourceDef {
                    name: "Vrtc".into(),
                    mode: "im2".into(),
                    vector_addr: 2,
                    rearm: vec![PortWriteOp {
                        port: 0xE6,
                        val_expr: "hw::G_SRC_REARM & 0x7F".into(),
                    }],
                }],
            }],
            overlay_slots: Vec::new(),
            on_swap_fn: None,
            reserved_regs: Vec::new(),
            allow_regs: Vec::new(),
        });
        prog.functions.push(empty_fn(
            0,
            "main",
            vec![BasicBlock {
                id: 0,
                insts: vec![],
                term: Terminator::Return(None),
            }],
        ));
        prog.entry_fn = Some(0);

        let eliminated = eliminate_dead_whole_program_bin(&mut prog, &HashSet::new(), None);
        for kept in ["G_IRQ_LEVEL", "hw::G_SRC_REARM", "G_BANK_SHADOW"] {
            assert!(
                prog.globals.iter().any(|g| g.name == kept),
                "issue #1072: {kept} referenced in target port write val_expr must survive DCE"
            );
        }
        assert!(!prog.globals.iter().any(|g| g.name == "G_DEAD"));
        assert!(eliminated.iter().any(|e| e.name == "G_DEAD"));
    }
}
