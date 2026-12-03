use crate::*;
use std::collections::{HashSet, VecDeque};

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
    for m in &program.machines {
        for st in &m.states {
            if let Some(fid) = st.on_enter {
                mark(fid as usize, &mut reachable, &mut work);
            }
            if let Some(fid) = st.on_exit {
                mark(fid as usize, &mut reachable, &mut work);
            }
            for &fid in st.methods.values() {
                mark(fid as usize, &mut reachable, &mut work);
            }
        }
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
                    _ => {}
                }
            }
        }
    }

    let mut changed = false;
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
/// true entry root (`main`, `#[export_name]`, ISR, `on_swap`, `overlay_slot.load_fn`,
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
    for m in &program.machines {
        for st in &m.states {
            if let Some(fid) = st.on_enter {
                mark(fid as usize, &mut reachable, &mut work);
            }
            if let Some(fid) = st.on_exit {
                mark(fid as usize, &mut reachable, &mut work);
            }
            for &fid in st.methods.values() {
                mark(fid as usize, &mut reachable, &mut work);
            }
        }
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
                    _ => {}
                }
            }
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
    for f in &program.functions {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::AddrGlobal { global, .. } = inst {
                    let gi = *global as usize;
                    if gi < ng {
                        live_global[gi] = true;
                    }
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
