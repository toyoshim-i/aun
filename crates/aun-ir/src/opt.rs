//! Layer 2: Target-independent MIR optimization passes (`aun-ir::opt`).
//!
//! Runs before backend allocation (*Uchiguri*) and code generation so that both
//! RAM overlay planning and Z80 instruction selection see a single clean,
//! canonical IR:
//! - CFG simplification (constant branch folding, empty `Goto` threading,
//!   unreachable block removal, single-predecessor `Goto` block merging).
//! - Local-to-SSA forwarding (`StoreLocal` -> `LoadLocal` within a basic block),
//!   dead local store elimination, and transitive copy coalescing (`tmp -> dst`).
//! - Constant folding (wrapping/bitwise/comparison `BinOp`, `UnOp::Not`, `Cast`).
//! - Pure SSA dead-code elimination (DCE).

use crate::*;
use std::collections::{HashMap, HashSet, VecDeque};

/// Target-configurable profitability thresholds for the MIR function inliner.
///
/// Backends supply these thresholds through [`OptConfig::inline_policy`] so
/// target-sensitive code-size / call-overhead / register-pressure tradeoffs live
/// in backend policy rather than hardcoded constants inside generic MIR passes (#107).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InlinePolicy {
    pub max_single_caller_insts: usize,
    pub max_hot_single_caller_insts: usize,
    pub max_tiny_leaf_insts: usize,
    pub max_hot_leaf_helper_insts: usize,
    pub max_hot_nonleaf_helper_insts: usize,
    pub max_hot_leaf_total_dup_insts: usize,
    pub max_hot_nonleaf_total_dup_insts: usize,
    pub max_small_hot_leaf_partial_insts: usize,
    pub max_ref_mismatch_insts: usize,
    pub max_caller_insts_after_inline: usize,
    pub max_hot_caller_insts_after_inline: usize,
    pub max_inline_rounds: usize,
}

impl InlinePolicy {
    pub const fn default_8bit() -> Self {
        Self {
            max_single_caller_insts: 64,
            max_hot_single_caller_insts: 140,
            max_tiny_leaf_insts: 6,
            max_hot_leaf_helper_insts: 72,
            max_hot_nonleaf_helper_insts: 36,
            max_hot_leaf_total_dup_insts: 280,
            max_hot_nonleaf_total_dup_insts: 120,
            max_small_hot_leaf_partial_insts: 64,
            max_ref_mismatch_insts: 20,
            max_caller_insts_after_inline: 600,
            max_hot_caller_insts_after_inline: 800,
            max_inline_rounds: 4,
        }
    }
}

impl Default for InlinePolicy {
    fn default() -> Self {
        Self::default_8bit()
    }
}

/// Target optimization configuration controlling target-biased MIR passes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptConfig {
    pub rematerialize_local_loads: bool,
    pub demote_cross_block_ssa: bool,
    pub reduce_u8_pow2_mul_div: bool,
    pub enable_osr_u8: bool,
    pub inline_policy: InlinePolicy,
    pub keep_test_roots: bool,
    /// False when linked assembly may write private RAM outside the IR.
    pub prove_private_globals: bool,
    /// Specific global IDs referenced by linked external assembly that must not
    /// be treated as private-only during finite-value proofs.
    pub excluded_private_globals: Vec<u32>,
    /// Specific function IDs referenced by linked external assembly that must not
    /// have their parameters proven solely from IR call sites.
    pub excluded_private_fns: Vec<u32>,
    /// Use `assert!` conditions as VRP optimization assumptions (trapping in debug/test).
    pub assertions_enabled: bool,
}

impl OptConfig {
    pub const fn z80() -> Self {
        Self {
            rematerialize_local_loads: true,
            demote_cross_block_ssa: true,
            reduce_u8_pow2_mul_div: true,
            enable_osr_u8: true,
            inline_policy: InlinePolicy::default_8bit(),
            keep_test_roots: false,
            prove_private_globals: true,
            excluded_private_globals: Vec::new(),
            excluded_private_fns: Vec::new(),
            assertions_enabled: true,
        }
    }

    pub const fn mcs51() -> Self {
        Self {
            rematerialize_local_loads: false,
            demote_cross_block_ssa: false,
            reduce_u8_pow2_mul_div: false,
            enable_osr_u8: false,
            inline_policy: InlinePolicy::default_8bit(),
            keep_test_roots: false,
            prove_private_globals: true,
            excluded_private_globals: Vec::new(),
            excluded_private_fns: Vec::new(),
            assertions_enabled: true,
        }
    }

    pub const fn for_arch(arch: TargetArch) -> Self {
        match arch {
            TargetArch::Z80 => Self::z80(),
            TargetArch::Mcs51 => Self::mcs51(),
        }
    }

    /// Resolves `OptConfig` from an optional [`TargetDef`], rejecting unknown explicit ISAs.
    pub fn try_for_target(target: Option<&TargetDef>) -> Result<Self, String> {
        match target {
            Some(t) => Ok(Self::for_arch(t.resolved_arch()?)),
            None => Ok(Self::z80()),
        }
    }

    pub fn for_target(target: Option<&TargetDef>) -> Self {
        match target.and_then(|t| TargetArch::parse(&t.arch)) {
            Some(arch) => Self::for_arch(arch),
            None => Self::z80(),
        }
    }
}

impl Default for OptConfig {
    fn default() -> Self {
        Self::z80()
    }
}

/// Optimizes all functions in `program` in-place until fixed point using target defaults.
pub fn optimize_program(program: &mut IrProgram) {
    let cfg = OptConfig::for_target(program.target.as_ref());
    optimize_program_with_config(program, &cfg);
}

/// Optimizes all functions in `program` in-place with an explicit `OptConfig`.
pub fn optimize_program_with_config(program: &mut IrProgram, cfg: &OptConfig) {
    for func in &mut program.functions {
        optimize_function_with_config(func, cfg);
    }
    elide_bcd_operand_snapshots(program);
    optimize_bcd_chains(program);
    crate::inline::inline_functions(program, cfg);
    crate::specialize::specialize_call_contexts(program, cfg);
    crate::tabulate::tabulate_pure_functions(program);
    if elide_bcd_operand_snapshots(program) | optimize_bcd_chains(program) {
        for func in &mut program.functions {
            run_cleanup_loop(func, cfg);
        }
    }
    if crate::finite::fold_proven_branches(program, cfg) {
        for func in &mut program.functions {
            run_cleanup_loop(func, cfg);
        }
    }
    let fn_goals: Vec<crate::OptGoal> = program
        .functions
        .iter()
        .map(|f| program.fn_opt_goal(f.id))
        .collect();
    for (func, goal) in program.functions.iter_mut().zip(fn_goals) {
        if goal == crate::OptGoal::Speed && thread_correlated_branches(func) {
            run_cleanup_loop(func, cfg);
        }
    }
    crate::outline::outline_semantic_mir(program);
    eliminate_unreachable_functions_with_options(program, cfg.keep_test_roots);
}

/// Strips `IrInst::Assert` instructions whose [`crate::AssertKind`] is not retained by
/// `keep` after VRP has already harvested their range facts, then runs cleanup/DCE so the
/// dead comparison expressions and any parameter loads used only by those checks are
/// eliminated before codegen.
pub fn strip_disabled_asserts<F>(program: &mut IrProgram, cfg: &OptConfig, keep: F)
where
    F: Fn(crate::AssertKind) -> bool,
{
    for func in &mut program.functions {
        let mut stripped = false;
        for bb in &mut func.blocks {
            let before = bb.insts.len();
            bb.insts.retain(|inst| match inst {
                IrInst::Assert { kind, .. } => keep(*kind),
                _ => true,
            });
            if bb.insts.len() != before {
                stripped = true;
            }
        }
        if stripped {
            run_cleanup_loop(func, cfg);
        }
    }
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

/// Optimizes a single `IrFunction` in-place until fixed point with Z80-default config.
pub fn optimize_function(func: &mut IrFunction) {
    optimize_function_with_config(func, &OptConfig::default());
}

/// Optimizes a single `IrFunction` in-place until fixed point with `cfg`.
pub fn optimize_function_with_config(func: &mut IrFunction, cfg: &OptConfig) {
    if func.blocks.is_empty() || func.blocks.iter().all(|b| b.insts.is_empty()) {
        return;
    }
    run_cleanup_loop(func, cfg);
    optimize_function_ssa_with_config(func, cfg);
    run_cleanup_loop(func, cfg);
    if pack_bool_locals(func) {
        run_cleanup_loop(func, cfg);
    }
}

pub(crate) fn run_cleanup_loop(func: &mut IrFunction, cfg: &OptConfig) {
    for _ in 0..8 {
        let mut changed = false;
        changed |= lower_non_escaping_scalar_addr_locals(func);
        changed |= fold_constants(func, cfg);
        changed |= simplify_insts_and_branches(func);
        changed |= narrow_truncating_binops(func);
        changed |= narrow_zero_extended_locals(func);
        changed |= simplify_cfg(func);
        changed |= forward_and_coalesce_locals(func);
        changed |= forward_memory_loads(func);
        changed |= dce(func);
        if !changed {
            break;
        }
    }
}

/// Converts `AddrLocal(slot)` + `LoadPtr`/`StorePtr` pairs on non-escaping local
/// references bound exclusively to static addresses (e.g. `let ids: &[u8; 4] = &G.hand_id;`)
/// into direct `LoadLocal`/`StoreLocal` instructions so `mem2reg` and local forwarding
/// fold every use to a compile-time fixed address without disturbing runtime IX alias slots.
fn lower_non_escaping_scalar_addr_locals(func: &mut IrFunction) -> bool {
    // First collect ValueIds known to be compile-time static addresses.
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut static_addrs: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                const_ints.insert(*dst, *val);
            }
        }
    }
    loop {
        let before = static_addrs.len();
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrGlobal { dst, .. } | IrInst::AddrLocal { dst, .. } => {
                        static_addrs.insert(*dst);
                    }
                    IrInst::FieldAddr { dst, base, .. } if static_addrs.contains(base) => {
                        static_addrs.insert(*dst);
                    }
                    IrInst::IndexAddr {
                        dst, base, index, ..
                    } if static_addrs.contains(base) && const_ints.contains_key(index) => {
                        static_addrs.insert(*dst);
                    }
                    _ => {}
                }
            }
        }
        if static_addrs.len() == before {
            break;
        }
    }

    // Track which non-param Ref local slots only ever receive static addresses.
    let mut has_static_store: HashSet<SlotId> = HashSet::new();
    let mut non_static_slot: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::StoreLocal { slot, val, .. } = inst {
                if static_addrs.contains(val) {
                    has_static_store.insert(*slot);
                } else {
                    non_static_slot.insert(*slot);
                }
            }
        }
    }

    let mut addr_defs: HashMap<ValueId, (SlotId, IrType)> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { dst, slot } = inst
                && (*slot as usize) >= func.param_count
                && has_static_store.contains(slot)
                && !non_static_slot.contains(slot)
                && let Some(local) = func.locals.get(*slot as usize)
                && matches!(local.ty, IrType::Ref { .. })
            {
                addr_defs.insert(*dst, (*slot, local.ty.clone()));
            }
        }
    }
    if addr_defs.is_empty() {
        return false;
    }

    // Disqualify any AddrLocal value that is used as anything other than a non-volatile
    // LoadPtr (or static-address StorePtr) matching the local's exact type.
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::LoadPtr {
                    addr,
                    ty,
                    volatile: false,
                    ..
                } => {
                    if let Some((_, lty)) = addr_defs.get(addr)
                        && ty != lty
                    {
                        addr_defs.remove(addr);
                    }
                }
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile: false,
                } => {
                    addr_defs.remove(val);
                    if let Some((_, lty)) = addr_defs.get(addr)
                        && (ty != lty || !static_addrs.contains(val))
                    {
                        addr_defs.remove(addr);
                    }
                }
                _ => {
                    inst.for_each_use(|v| {
                        addr_defs.remove(&v);
                    });
                }
            }
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                addr_defs.remove(&v);
            }
            _ => {}
        }
    }
    if addr_defs.is_empty() {
        return false;
    }

    let mut changed = false;
    for bb in &mut func.blocks {
        let mut drop = vec![false; bb.insts.len()];
        for (ii, inst) in bb.insts.iter_mut().enumerate() {
            match inst {
                IrInst::AddrLocal { dst, .. } if addr_defs.contains_key(dst) => {
                    drop[ii] = true;
                    changed = true;
                }
                IrInst::LoadPtr {
                    dst,
                    addr,
                    volatile: false,
                    ..
                } => {
                    if let Some((slot, ty)) = addr_defs.get(addr) {
                        *inst = IrInst::LoadLocal {
                            dst: *dst,
                            slot: *slot,
                            ty: ty.clone(),
                        };
                        changed = true;
                    }
                }
                IrInst::StorePtr {
                    addr,
                    val,
                    volatile: false,
                    ..
                } => {
                    if let Some((slot, ty)) = addr_defs.get(addr) {
                        *inst = IrInst::StoreLocal {
                            slot: *slot,
                            val: *val,
                            ty: ty.clone(),
                        };
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        if drop.iter().any(|&d| d) {
            let mut keep = drop.into_iter();
            bb.insts.retain(|_| !keep.next().unwrap_or(false));
        }
    }
    changed
}

/// Retypes a `u16` local to `u8` when every value stored to it is a zero-extended byte and
/// every read only feeds a truncation back to `u8` or an unsigned comparison with another
/// zero-extended byte. Typical source: `let n: u16 = s.len();` with a byte-sized length.
pub fn narrow_zero_extended_locals(func: &mut IrFunction) -> bool {
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    let n_slots = func.locals.len();
    let mut defs: HashMap<ValueId, IrInst> = HashMap::new();
    let mut ok: Vec<bool> = (0..n_slots)
        .map(|s| s >= func.param_count && func.locals[s].ty == u16t)
        .collect();
    let mut loads: HashMap<ValueId, usize> = HashMap::new();
    for inst in func.blocks.iter().flat_map(|b| &b.insts) {
        if let Some(d) = inst.dst() {
            defs.insert(d, inst.clone());
        }
        match inst {
            IrInst::AddrLocal { slot, .. } => ok[*slot as usize] = false,
            IrInst::LoadLocal { dst, slot, .. } => {
                loads.insert(*dst, *slot as usize);
            }
            _ => {}
        }
    }
    // The byte a 16-bit value is known to zero-extend: a `u8` value or a small constant.
    let byte_of = |v: ValueId| -> Option<Result<ValueId, i64>> {
        match defs.get(&v)? {
            IrInst::Cast {
                val, from_ty, to_ty, ..
            } if *from_ty == u8t && *to_ty == u16t => Some(Ok(*val)),
            IrInst::ConstInt { val, .. } if (0..=255).contains(val) => Some(Err(*val)),
            _ => None,
        }
    };
    let narrowable_operand = |v: ValueId| byte_of(v).is_some() || loads.contains_key(&v);
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::StoreLocal { slot, val, .. } => {
                    if byte_of(*val).is_none() {
                        ok[*slot as usize] = false;
                    }
                    if let Some(&s) = loads.get(val) {
                        ok[s] = false;
                    }
                }
                IrInst::Cast {
                    val, from_ty, to_ty, ..
                } if *from_ty == u16t && *to_ty == u8t => {}
                IrInst::BinOp {
                    op: IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge,
                    ty,
                    lhs,
                    rhs,
                    ..
                } if *ty == u16t && narrowable_operand(*lhs) && narrowable_operand(*rhs) => {
                    // A load compared with another load needs both slots narrowed.
                    if let (Some(&a), Some(&b)) = (loads.get(lhs), loads.get(rhs))
                        && ok[a] != ok[b]
                    {
                        ok[a] = false;
                        ok[b] = false;
                    }
                }
                _ => inst.for_each_use(|v| {
                    if let Some(&s) = loads.get(&v) {
                        ok[s] = false;
                    }
                }),
            }
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && let Some(&s) = loads.get(&v)
        {
            ok[s] = false;
        }
    }
    // Comparisons of two loads: settle the pairing after the demotions above.
    loop {
        let mut again = false;
        for inst in func.blocks.iter().flat_map(|b| &b.insts) {
            if let IrInst::BinOp { ty, lhs, rhs, .. } = inst
                && *ty == u16t
                && let (Some(&a), Some(&b)) = (loads.get(lhs), loads.get(rhs))
                && ok[a] != ok[b]
            {
                ok[a] = false;
                ok[b] = false;
                again = true;
            }
        }
        if !again {
            break;
        }
    }
    if !ok.iter().any(|&f| f) {
        return false;
    }
    let narrowed_load = |v: ValueId| loads.get(&v).is_some_and(|&s| ok[s]);

    let mut next_val = func.next_val;
    let mut remap: HashMap<ValueId, ValueId> = HashMap::new();
    for bb in &mut func.blocks {
        let mut out = Vec::with_capacity(bb.insts.len());
        for mut inst in std::mem::take(&mut bb.insts) {
            let mut byte = |v: ValueId, out: &mut Vec<IrInst>| -> ValueId {
                match byte_of(v) {
                    Some(Ok(b)) => b,
                    Some(Err(c)) => {
                        let d = next_val;
                        next_val += 1;
                        out.push(IrInst::ConstInt {
                            dst: d,
                            ty: u8t.clone(),
                            val: c,
                        });
                        d
                    }
                    None => v,
                }
            };
            match &mut inst {
                IrInst::StoreLocal { slot, val, ty } if ok[*slot as usize] => {
                    *val = byte(*val, &mut out);
                    *ty = u8t.clone();
                }
                IrInst::LoadLocal { slot, ty, .. } if ok[*slot as usize] => *ty = u8t.clone(),
                IrInst::Cast { dst, val, from_ty, .. }
                    if *from_ty == u16t && narrowed_load(*val) =>
                {
                    remap.insert(*dst, *val);
                    continue;
                }
                IrInst::BinOp { ty, lhs, rhs, .. }
                    if *ty == u16t && (narrowed_load(*lhs) || narrowed_load(*rhs)) =>
                {
                    if !narrowed_load(*lhs) {
                        *lhs = byte(*lhs, &mut out);
                    }
                    if !narrowed_load(*rhs) {
                        *rhs = byte(*rhs, &mut out);
                    }
                    *ty = u8t.clone();
                }
                _ => {}
            }
            out.push(inst);
        }
        bb.insts = out;
    }
    func.next_val = next_val;
    for (s, local) in func.locals.iter_mut().enumerate() {
        if ok[s] {
            local.ty = u8t.clone();
        }
    }
    if !remap.is_empty() {
        apply_val_remap(func, &remap);
    }
    true
}

/// Demand-narrows 16-bit bitwise/wrapping add/sub expressions whose sole consumer is a
/// truncating cast to `u8`/`i8`, and collapses round-trip `u8/i8 -> u16/i16 -> u8/i8` casts.
fn narrow_truncating_binops(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| *use_counts.entry(v).or_insert(0) += 1);
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                *use_counts.entry(v).or_insert(0) += 1;
            }
            _ => {}
        }
    }

    let mut changed = false;
    let mut next_val = func.next_val;
    for bb in &mut func.blocks {
        // Map ValueId -> Cast source within this block to collapse widening->narrowing round trips.
        let mut blk_casts: HashMap<ValueId, (IrType, ValueId)> = HashMap::new();
        let mut blk_narrowable: HashMap<ValueId, (usize, IrBinOp, IrType, ValueId, ValueId, u16)> =
            HashMap::new();

        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty,
                } if matches!(from_ty, IrType::Int(IntType::U8 | IntType::I8))
                    && matches!(to_ty, IrType::Int(IntType::U16 | IntType::I16)) =>
                {
                    blk_casts.insert(*dst, (from_ty.clone(), *val));
                }
                IrInst::BinOp {
                    dst,
                    op: op @ (IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor | IrBinOp::Add | IrBinOp::Sub),
                    mode,
                    ty: ty @ IrType::Int(IntType::U16 | IntType::I16),
                    lhs,
                    rhs,
                    site_id,
                } if (matches!(op, IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor)
                    || *mode == ArithMode::Wrapping)
                    && use_counts.get(dst).copied().unwrap_or(0) == 1 =>
                {
                    blk_narrowable.insert(*dst, (ii, *op, ty.clone(), *lhs, *rhs, *site_id));
                }
                _ => {}
            }
        }

        let mut i = 0;
        while i < bb.insts.len() {
            let mut handled_roundtrip = false;
            if let IrInst::Cast {
                dst,
                val,
                from_ty: IrType::Int(IntType::U16 | IntType::I16),
                to_ty: to_ty @ IrType::Int(IntType::U8 | IntType::I8),
            } = &bb.insts[i]
                && let Some((orig_ty, orig_val)) = blk_casts.get(val).cloned()
            {
                let d = *dst;
                let t = to_ty.clone();
                bb.insts[i] = IrInst::Cast {
                    dst: d,
                    val: orig_val,
                    from_ty: orig_ty,
                    to_ty: t,
                };
                changed = true;
                handled_roundtrip = true;
            }
            if handled_roundtrip {
                i += 1;
                continue;
            }

            if let IrInst::Cast {
                dst,
                val,
                from_ty: IrType::Int(IntType::U16 | IntType::I16),
                to_ty: to_ty @ IrType::Int(IntType::U8 | IntType::I8),
            } = &bb.insts[i]
                && let Some((b_ii, op, from_ty, lhs, rhs, site_id)) = blk_narrowable.remove(val)
            {
                let d = *dst;
                let t = to_ty.clone();
                let c_lhs = next_val;
                next_val += 1;
                let c_rhs = next_val;
                next_val += 1;
                // Place narrowed BinOp in-place at `i` (where `Cast` was), with `c_lhs`/`c_rhs` right before it.
                // Mark old 16-bit BinOp as a self-identity Cast or replace directly? Replacing `b_ii` with
                // `ConstInt(0)` / noop isn't clean; remove `b_ii` if earlier than `i` and adjust `i`.
                let mut replacement = vec![
                    IrInst::Cast {
                        dst: c_lhs,
                        val: lhs,
                        from_ty: from_ty.clone(),
                        to_ty: t.clone(),
                    },
                    IrInst::Cast {
                        dst: c_rhs,
                        val: rhs,
                        from_ty,
                        to_ty: t.clone(),
                    },
                    IrInst::BinOp {
                        dst: d,
                        op,
                        mode: ArithMode::Wrapping,
                        ty: t,
                        lhs: c_lhs,
                        rhs: c_rhs,
                        site_id,
                    },
                ];
                bb.insts.splice(i..=i, replacement.drain(..));
                if b_ii < i {
                    bb.insts.remove(b_ii);
                    // Adjust remaining indices in `blk_narrowable`? Break & let outer loop re-run!
                    changed = true;
                    break;
                }
                changed = true;
                i += 3;
                continue;
            }
            i += 1;
        }
    }
    func.next_val = next_val;
    changed
}

/// Promotes promotable locals to Pruned SSA, runs SCCP + GVN + LICM + OSR + DCE to
/// fixed point, and destructs SSA form back to non-`Phi` MIR.
pub fn optimize_function_ssa(func: &mut IrFunction) {
    optimize_function_ssa_with_config(func, &OptConfig::default());
}

/// Target-configurable variant of `optimize_function_ssa`.
pub fn optimize_function_ssa_with_config(func: &mut IrFunction, cfg: &OptConfig) {
    if func.blocks.is_empty() || func.blocks.iter().all(|b| b.insts.is_empty()) {
        return;
    }
    crate::ssa::mem2reg(func);
    for _ in 0..4 {
        let mut changed = false;
        changed |= crate::sccp::sccp(func);
        changed |= crate::vrp::vrp_with_assertions(func, cfg.assertions_enabled);
        changed |= thread_phi_branches(func);
        changed |= narrow_index_addr_u8_casts(func);
        changed |= crate::gvn::gvn(func);
        changed |= crate::licm::licm(func);
        changed |= crate::osr::osr_with_config(func, cfg.enable_osr_u8);
        changed |= dce(func);
        if !changed {
            break;
        }
    }
    crate::ssa::destruct_ssa_with_options(
        func,
        cfg.rematerialize_local_loads,
        cfg.demote_cross_block_ssa,
    );
}

/// B2c (#97): threads `Bool` `Phi` nodes whose sole use is a conditional branch at the end
/// of the same block directly back into each predecessor's terminator, allowing Z80 codegen
/// to fuse comparisons into direct conditional branches without materializing 0/1 bytes.
fn thread_phi_branches(func: &mut IrFunction) -> bool {
    let mut any_changed = false;
    loop {
        if !thread_phi_branches_once(func) {
            break;
        }
        any_changed = true;
    }
    any_changed
}

fn thread_phi_branches_once(func: &mut IrFunction) -> bool {
    let mut const_bools: HashMap<ValueId, bool> = HashMap::new();
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    let mut bb_idx_map: HashMap<BlockId, usize> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        bb_idx_map.insert(bb.id, bi);
        for inst in &bb.insts {
            if let IrInst::ConstBool { dst, val } = inst {
                const_bools.insert(*dst, *val);
            }
            inst.for_each_use(|v| *use_counts.entry(v).or_insert(0) += 1);
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                *use_counts.entry(v).or_insert(0) += 1;
            }
            _ => {}
        }
    }

    let mut changed = false;
    let num_blocks = func.blocks.len();
    for join_idx in 1..num_blocks {
        let join_id = func.blocks[join_idx].id;
        let (phi_dst, incoming, then_bb, else_bb) = {
            let bb = &func.blocks[join_idx];
            if bb.insts.len() != 1 {
                continue;
            }
            let IrInst::Phi {
                dst,
                ty: IrType::Bool,
                incoming,
            } = &bb.insts[0]
            else {
                continue;
            };
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = bb.term
            else {
                continue;
            };
            if cond != *dst
                || then_bb == join_id
                || else_bb == join_id
                || use_counts.get(dst).copied().unwrap_or(0) != 1
            {
                continue;
            }
            (*dst, incoming.clone(), then_bb, else_bb)
        };

        // Do not redirect edges into a target that has `Phi` nodes referencing `join_id`.
        let target_has_phi_from_join = |tid: BlockId| {
            bb_idx_map.get(&tid).is_some_and(|&ti| {
                func.blocks[ti].insts.iter().any(|inst| {
                    matches!(
                        inst,
                        IrInst::Phi { incoming, .. }
                            if incoming.iter().any(|(pred, _)| *pred == join_id)
                    )
                })
            })
        };
        if target_has_phi_from_join(then_bb) || target_has_phi_from_join(else_bb) {
            continue;
        }

        let mut remaining: Vec<(BlockId, ValueId)> = Vec::with_capacity(incoming.len());
        let mut local_changed = false;
        for (pred_id, val_in) in incoming {
            let Some(&pred_idx) = bb_idx_map.get(&pred_id) else {
                remaining.push((pred_id, val_in));
                continue;
            };
            if pred_id == join_id || val_in == phi_dst {
                remaining.push((pred_id, val_in));
                continue;
            }
            if let Some(&b) = const_bools.get(&val_in) {
                let target = if b { then_bb } else { else_bb };
                match &mut func.blocks[pred_idx].term {
                    Terminator::Goto(t) if *t == join_id => {
                        *t = target;
                        local_changed = true;
                        continue;
                    }
                    Terminator::Branch {
                        then_bb: pt,
                        else_bb: pe,
                        ..
                    } if *pt == join_id || *pe == join_id => {
                        if *pt == join_id {
                            *pt = target;
                        }
                        if *pe == join_id {
                            *pe = target;
                        }
                        local_changed = true;
                        continue;
                    }
                    _ => {}
                }
            } else if matches!(func.blocks[pred_idx].term, Terminator::Goto(t) if t == join_id) {
                func.blocks[pred_idx].term = Terminator::Branch {
                    cond: val_in,
                    then_bb,
                    else_bb,
                };
                local_changed = true;
                continue;
            } else if let Terminator::Branch {
                cond: pcond,
                then_bb: pt,
                else_bb: pe,
            } = &mut func.blocks[pred_idx].term
                && *pcond == val_in
                && (*pt == join_id || *pe == join_id)
            {
                if *pt == join_id {
                    *pt = then_bb;
                }
                if *pe == join_id {
                    *pe = else_bb;
                }
                local_changed = true;
                continue;
            }
            remaining.push((pred_id, val_in));
        }

        if local_changed {
            changed = true;
            if remaining.is_empty() {
                func.blocks[join_idx].insts.clear();
                func.blocks[join_idx].term = Terminator::Unreachable;
            } else if remaining.len() == 1 {
                let sole_val = remaining[0].1;
                func.blocks[join_idx].insts.clear();
                func.blocks[join_idx].term = Terminator::Branch {
                    cond: sole_val,
                    then_bb,
                    else_bb,
                };
            } else if let IrInst::Phi { incoming, .. } = &mut func.blocks[join_idx].insts[0] {
                *incoming = remaining;
            }
        }
    }
    changed
}

/// B2b (#97): packs 2..=8 non-escaped `Bool` flag locals (whose stores are constant
/// booleans) into a single `u8` bitfield local slot, reducing RAM/register pressure and
/// letting consecutive flag initializations fold into a single `u8` mask write.
pub fn pack_bool_locals(func: &mut IrFunction) -> bool {
    let n_slots = func.locals.len();
    let mut const_bools: HashMap<ValueId, bool> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstBool { dst, val } = inst {
                const_bools.insert(*dst, *val);
            }
        }
    }

    let mut eligible: Vec<bool> = (0..n_slots)
        .map(|s| s >= func.param_count && func.locals[s].ty == IrType::Bool)
        .collect();
    let mut has_load = vec![false; n_slots];
    let mut has_store = vec![false; n_slots];

    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    if let Some(e) = eligible.get_mut(*slot as usize) {
                        *e = false;
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    if let Some(l) = has_load.get_mut(*slot as usize) {
                        *l = true;
                    }
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    let s = *slot as usize;
                    if s < n_slots {
                        has_store[s] = true;
                        if !const_bools.contains_key(val) {
                            eligible[s] = false;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let cands: Vec<u32> = (0..n_slots)
        .filter(|&s| eligible[s] && has_load[s] && has_store[s])
        .map(|s| s as u32)
        .take(64)
        .collect();
    if cands.len() < 2 {
        return false;
    }

    // Compute exact slot-level liveness over candidate bools so we only pack flags whose
    // live ranges actually overlap. Packing disjoint if/else flags (e.g. `applied` in `if`
    // and `done` in `else`, #138) saves zero RAM (Uchiguri already overlaps them), extends
    // live ranges across unrelated calls, and steals a register from hotter values.
    let mut slot_to_ci: HashMap<u32, usize> = HashMap::with_capacity(cands.len());
    for (ci, &s) in cands.iter().enumerate() {
        slot_to_ci.insert(s, ci);
    }
    let cfg = crate::cfg::Cfg::build(func);
    let n_bbs = func.blocks.len();
    let mut bb_id_to_idx: HashMap<BlockId, usize> = HashMap::with_capacity(n_bbs);
    for (bi, bb) in func.blocks.iter().enumerate() {
        bb_id_to_idx.insert(bb.id, bi);
    }
    let mut bb_use = vec![0u64; n_bbs];
    let mut bb_def = vec![0u64; n_bbs];
    let mut cand_touch_bbs: Vec<Vec<usize>> = vec![Vec::new(); cands.len()];
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut defined = 0u64;
        let mut used = 0u64;
        let mut touched = 0u64;
        for inst in &bb.insts {
            match inst {
                IrInst::LoadLocal { slot, .. } => {
                    if let Some(&ci) = slot_to_ci.get(slot) {
                        let bit = 1u64 << ci;
                        if (defined & bit) == 0 {
                            used |= bit;
                        }
                        touched |= bit;
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    if let Some(&ci) = slot_to_ci.get(slot) {
                        let bit = 1u64 << ci;
                        defined |= bit;
                        touched |= bit;
                    }
                }
                _ => {}
            }
        }
        bb_use[bi] = used;
        bb_def[bi] = defined;
        for ci in 0..cands.len() {
            if (touched & (1u64 << ci)) != 0 {
                cand_touch_bbs[ci].push(bi);
            }
        }
    }

    let mut live_in = vec![0u64; n_bbs];
    let mut live_out = vec![0u64; n_bbs];
    loop {
        let mut changed = false;
        for bi in (0..n_bbs).rev() {
            let mut out_mask = 0u64;
            for &succ_id in cfg.succs(func.blocks[bi].id) {
                if let Some(&si) = bb_id_to_idx.get(&succ_id) {
                    out_mask |= live_in[si];
                }
            }
            let in_mask = bb_use[bi] | (out_mask & !bb_def[bi]);
            if out_mask != live_out[bi] || in_mask != live_in[bi] {
                live_out[bi] = out_mask;
                live_in[bi] = in_mask;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Build interference adjacency matrix over `cands`.
    let mut adj = vec![0u64; cands.len()];
    let add_clique = |adj: &mut [u64], mask: u64| {
        if mask.count_ones() < 2 {
            return;
        }
        let mut m = mask;
        while m != 0 {
            let ci = m.trailing_zeros() as usize;
            adj[ci] |= mask & !(1u64 << ci);
            m &= m - 1;
        }
    };
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut live = live_out[bi];
        add_clique(&mut adj, live);
        for inst in bb.insts.iter().rev() {
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    if let Some(&ci) = slot_to_ci.get(slot) {
                        let bit = 1u64 << ci;
                        let others = live & !bit;
                        if others != 0 {
                            adj[ci] |= others;
                            let mut m = others;
                            while m != 0 {
                                let o = m.trailing_zeros() as usize;
                                adj[o] |= bit;
                                m &= m - 1;
                            }
                        }
                        live &= !bit;
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    if let Some(&ci) = slot_to_ci.get(slot) {
                        let bit = 1u64 << ci;
                        let others = live & !bit;
                        if others != 0 {
                            adj[ci] |= others;
                            let mut m = others;
                            while m != 0 {
                                let o = m.trailing_zeros() as usize;
                                adj[o] |= bit;
                                m &= m - 1;
                            }
                        }
                        live |= bit;
                    }
                }
                _ => {}
            }
        }
        add_clique(&mut adj, live);
    }

    // Extract connected components of size >= 2 (disjoint bools are left unpacked).
    let mut visited = vec![false; cands.len()];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for start in 0..cands.len() {
        if visited[start] || adj[start] == 0 {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(u) = stack.pop() {
            comp.push(u);
            let mut nbrs = adj[u];
            while nbrs != 0 {
                let v = nbrs.trailing_zeros() as usize;
                nbrs &= nbrs - 1;
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        comp.sort_unstable();
        for chunk in comp.chunks(8) {
            if chunk.len() >= 2 {
                groups.push(chunk.to_vec());
            }
        }
    }
    if groups.is_empty() {
        return false;
    }

    let mut in_any_loop: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_any_loop.extend(lp.body.iter().copied());
    }

    let u8_ty = IrType::Int(IntType::U8);
    let mut slot_to_pack: HashMap<u32, (u32, u8)> = HashMap::new();
    let mut pack_inits_by_bb: HashMap<usize, Vec<u32>> = HashMap::new();
    for (gi, group) in groups.iter().enumerate() {
        let pack_slot = func.locals.len() as u32;
        func.locals.push(LocalSlot {
            id: pack_slot,
            name: format!("__aun_bool_pack_{gi}"),
            ty: u8_ty.clone(),
            mutable: true,
        });
        // Place the packed byte's zero-init at the lowest common dominator of all blocks
        // touching this group (hoisted out of any natural loop so loop-carried flags aren't reset).
        let mut common_dom: Option<BlockId> = None;
        for &ci in group {
            for &bi in &cand_touch_bbs[ci] {
                let bid = func.blocks[bi].id;
                common_dom = Some(match common_dom {
                    None => bid,
                    Some(mut cur) => {
                        while !cfg.dominates(cur, bid) {
                            let Some(parent) = cfg.idom(cur) else {
                                break;
                            };
                            if parent == cur {
                                break;
                            }
                            cur = parent;
                        }
                        cur
                    }
                });
            }
        }
        let mut init_bid = common_dom.unwrap_or_else(|| func.blocks[0].id);
        while in_any_loop.contains(&init_bid) {
            let Some(parent) = cfg.idom(init_bid) else {
                break;
            };
            if parent == init_bid {
                break;
            }
            init_bid = parent;
        }
        let init_bi = bb_id_to_idx.get(&init_bid).copied().unwrap_or(0);
        pack_inits_by_bb.entry(init_bi).or_default().push(pack_slot);
        for (bit, &ci) in group.iter().enumerate() {
            slot_to_pack.insert(cands[ci], (pack_slot, bit as u8));
        }
    }
    if slot_to_pack.is_empty() {
        return false;
    }

    let mut next_val = func.next_val;
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let old = std::mem::take(&mut bb.insts);
        let init_slots = pack_inits_by_bb.get(&bi);
        let extra = init_slots.map(|v| v.len() * 2).unwrap_or(0);
        let mut out = Vec::with_capacity(old.len() + extra);
        if let Some(ps_list) = init_slots {
            for &ps in ps_list {
                let z = next_val;
                next_val += 1;
                out.push(IrInst::ConstInt {
                    dst: z,
                    ty: u8_ty.clone(),
                    val: 0,
                });
                out.push(IrInst::StoreLocal {
                    slot: ps,
                    val: z,
                    ty: u8_ty.clone(),
                });
            }
        }
        for inst in old {
            match inst {
                IrInst::StoreLocal { slot, val, .. } if slot_to_pack.contains_key(&slot) => {
                    let (ps, bit) = slot_to_pack[&slot];
                    let b = const_bools[&val];
                    let mask = 1i64 << bit;
                    let cur = next_val;
                    let m = next_val + 1;
                    let upd = next_val + 2;
                    next_val += 3;
                    out.push(IrInst::LoadLocal {
                        dst: cur,
                        slot: ps,
                        ty: u8_ty.clone(),
                    });
                    out.push(IrInst::ConstInt {
                        dst: m,
                        ty: u8_ty.clone(),
                        val: if b { mask } else { (!mask) & 0xFF },
                    });
                    out.push(IrInst::BinOp {
                        dst: upd,
                        op: if b { IrBinOp::BitOr } else { IrBinOp::BitAnd },
                        mode: ArithMode::Wrapping,
                        ty: u8_ty.clone(),
                        lhs: cur,
                        rhs: m,
                        site_id: 0,
                    });
                    out.push(IrInst::StoreLocal {
                        slot: ps,
                        val: upd,
                        ty: u8_ty.clone(),
                    });
                }
                IrInst::LoadLocal { dst, slot, .. } if slot_to_pack.contains_key(&slot) => {
                    let (ps, bit) = slot_to_pack[&slot];
                    let mask = 1i64 << bit;
                    let cur = next_val;
                    let m = next_val + 1;
                    let masked = next_val + 2;
                    let z = next_val + 3;
                    next_val += 4;
                    out.push(IrInst::LoadLocal {
                        dst: cur,
                        slot: ps,
                        ty: u8_ty.clone(),
                    });
                    out.push(IrInst::ConstInt {
                        dst: m,
                        ty: u8_ty.clone(),
                        val: mask,
                    });
                    out.push(IrInst::BinOp {
                        dst: masked,
                        op: IrBinOp::BitAnd,
                        mode: ArithMode::Wrapping,
                        ty: u8_ty.clone(),
                        lhs: cur,
                        rhs: m,
                        site_id: 0,
                    });
                    out.push(IrInst::ConstInt {
                        dst: z,
                        ty: u8_ty.clone(),
                        val: 0,
                    });
                    out.push(IrInst::BinOp {
                        dst,
                        op: IrBinOp::Ne,
                        mode: ArithMode::Wrapping,
                        ty: u8_ty.clone(),
                        lhs: masked,
                        rhs: z,
                        site_id: 0,
                    });
                }
                other => out.push(other),
            }
        }
        bb.insts = out;
    }
    func.next_val = next_val;
    true
}

pub(crate) fn apply_val_remap(func: &mut IrFunction, remap: &HashMap<ValueId, ValueId>) {
    if remap.is_empty() {
        return;
    }
    let resolve = |mut v: ValueId| -> ValueId {
        let mut hops = 0;
        while let Some(&next) = remap.get(&v) {
            if next == v || hops > 16 {
                break;
            }
            v = next;
            hops += 1;
        }
        v
    };
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            inst.for_each_use_mut(|v| *v = resolve(*v));
        }
        match &mut bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                *v = resolve(*v);
            }
            _ => {}
        }
    }
}

pub(crate) fn truncate_int(val: i64, it: IntType) -> i64 {
    match it {
        IntType::U8 => (val as u8) as i64,
        IntType::I8 => (val as i8) as i64,
        IntType::U16 => (val as u16) as i64,
        IntType::I16 => (val as i16) as i64,
        IntType::U32 => (val as u32) as i64,
        IntType::I32 => (val as i32) as i64,
    }
}

fn fold_constants(func: &mut IrFunction, cfg: &OptConfig) -> bool {
    let mut const_ints: HashMap<ValueId, (IntType, i64)> = HashMap::new();
    let mut const_fixed: HashMap<ValueId, (IntType, u8, i64)> = HashMap::new();
    let mut const_bools: HashMap<ValueId, bool> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt {
                    dst,
                    ty: IrType::Int(it),
                    val,
                } => {
                    const_ints.insert(*dst, (*it, truncate_int(*val, *it)));
                }
                IrInst::ConstInt {
                    dst,
                    ty: IrType::Fixed { base, frac_bits },
                    val,
                } => {
                    const_fixed.insert(*dst, (*base, *frac_bits, truncate_int(*val, *base)));
                }
                IrInst::ConstBool { dst, val } => {
                    const_bools.insert(*dst, *val);
                }
                _ => {}
            }
        }
    }

    let mut changed = false;
    let mut next_val = func.next_val;
    for bb in &mut func.blocks {
        let mut new_insts: Option<Vec<IrInst>> = None;
        let orig_len = bb.insts.len();
        for idx in 0..orig_len {
            let mut pre_insert: Option<IrInst> = None;
            {
                let inst = &mut bb.insts[idx];
                let replacement = match inst {
                    IrInst::BcdByte {
                        dst,
                        lhs,
                        rhs,
                        carry,
                        subtract,
                    } => {
                        match (
                            const_ints.get(lhs),
                            const_ints.get(rhs),
                            const_ints.get(carry),
                        ) {
                            (Some((_, l)), Some((_, r)), Some((_, c))) => {
                                crate::bcd::byte_arithmetic(*l as u8, *r as u8, *c as u8, *subtract).map(|v| {
                                    IrInst::ConstInt {
                                        dst: *dst,
                                        ty: IrType::Int(IntType::U16),
                                        val: i64::from(v),
                                    }
                                })
                            }
                            _ => None,
                        }
                    }
                    IrInst::UnOp {
                        dst,
                        op: IrUnOp::Not,
                        ty: IrType::Bool,
                        val,
                        ..
                    } => const_bools.get(val).map(|&b| IrInst::ConstBool {
                        dst: *dst,
                        val: !b,
                    }),
                    IrInst::UnOp {
                        dst,
                        op: IrUnOp::Not,
                        ty: IrType::Int(it),
                        val,
                        ..
                    } => const_ints.get(val).map(|&(_, v)| IrInst::ConstInt {
                        dst: *dst,
                        ty: IrType::Int(*it),
                        val: truncate_int(!v, *it),
                    }),
                    IrInst::UnOp {
                        dst,
                        op: IrUnOp::Neg,
                        mode,
                        ty: IrType::Int(it),
                        val,
                        ..
                    } => const_ints.get(val).and_then(|&(_, v)| {
                        let raw = -(v as i128);
                        let min = it.min_i64() as i128;
                        let max = it.max_i64() as i128;
                        let folded = match *mode {
                            ArithMode::Wrapping => Some(truncate_int(raw as i64, *it)),
                            ArithMode::Saturating => {
                                Some(truncate_int(raw.clamp(min, max) as i64, *it))
                            }
                            ArithMode::Checked => {
                                (raw >= min && raw <= max).then(|| truncate_int(raw as i64, *it))
                            }
                        };
                        folded.map(|fv| IrInst::ConstInt {
                            dst: *dst,
                            ty: IrType::Int(*it),
                            val: fv,
                        })
                    }),
                    IrInst::UnOp {
                        dst,
                        op: IrUnOp::Neg,
                        mode,
                        ty: IrType::Fixed { base, frac_bits },
                        val,
                        ..
                    } => const_fixed.get(val).and_then(|&(_, _, v)| {
                        let raw = -(v as i128);
                        let min = base.min_i64() as i128;
                        let max = base.max_i64() as i128;
                        let folded = match *mode {
                            ArithMode::Wrapping => Some(truncate_int(raw as i64, *base)),
                            ArithMode::Saturating => {
                                Some(truncate_int(raw.clamp(min, max) as i64, *base))
                            }
                            ArithMode::Checked => {
                                (raw >= min && raw <= max).then(|| truncate_int(raw as i64, *base))
                            }
                        };
                        folded.map(|fv| IrInst::ConstInt {
                            dst: *dst,
                            ty: IrType::Fixed {
                                base: *base,
                                frac_bits: *frac_bits,
                            },
                            val: fv,
                        })
                    }),
                    IrInst::Cast {
                        dst,
                        from_ty,
                        to_ty: IrType::Int(to_it),
                        val,
                    } if !matches!(from_ty, IrType::Fixed { .. }) => {
                        if let Some(&(_, v)) = const_ints.get(val) {
                            Some(IrInst::ConstInt {
                                dst: *dst,
                                ty: IrType::Int(*to_it),
                                val: truncate_int(v, *to_it),
                            })
                        } else if *from_ty == IrType::Bool
                            && let Some(&b) = const_bools.get(val)
                        {
                            Some(IrInst::ConstInt {
                                dst: *dst,
                                ty: IrType::Int(*to_it),
                                val: if b { 1 } else { 0 },
                            })
                        } else {
                            None
                        }
                    }
                    IrInst::Cast {
                        dst,
                        to_ty: IrType::Bool,
                        val,
                        ..
                    } => {
                        if let Some(&b) = const_bools.get(val) {
                            Some(IrInst::ConstBool { dst: *dst, val: b })
                        } else {
                            const_ints.get(val).map(|&(_, v)| IrInst::ConstBool {
                                dst: *dst,
                                val: v != 0,
                            })
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op,
                        mode,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } => {
                        let l_cv = const_ints
                            .get(lhs)
                            .map(|&(it, v)| crate::sccp::ConstVal::Int(it, v))
                            .or_else(|| const_bools.get(lhs).map(|&b| crate::sccp::ConstVal::Bool(b)));
                        let r_cv = const_ints
                            .get(rhs)
                            .map(|&(it, v)| crate::sccp::ConstVal::Int(it, v))
                            .or_else(|| const_bools.get(rhs).map(|&b| crate::sccp::ConstVal::Bool(b)));
                        if let (Some(lc), Some(rc)) = (l_cv, r_cv) {
                            crate::sccp::eval_binop(*op, *mode, ty, lc, rc).map(|cv| match cv {
                                crate::sccp::ConstVal::Int(it, val) => IrInst::ConstInt {
                                    dst: *dst,
                                    ty: IrType::Int(it),
                                    val,
                                },
                                crate::sccp::ConstVal::Bool(val) => {
                                    IrInst::ConstBool { dst: *dst, val }
                                }
                            })
                        } else {
                            None
                        }
                    }
                    _ => None,
                };

                if let Some(new_inst) = replacement {
                    match &new_inst {
                        IrInst::ConstInt {
                            dst,
                            ty: IrType::Int(it),
                            val,
                        } => {
                            const_ints.insert(*dst, (*it, *val));
                        }
                        IrInst::ConstBool { dst, val } => {
                            const_bools.insert(*dst, *val);
                        }
                        _ => {}
                    }
                    *inst = new_inst;
                    changed = true;
                } else if let IrInst::BinOp {
                    op,
                    mode,
                    ty: IrType::Int(it),
                    lhs,
                    rhs,
                    ..
                } = inst
                {
                    if const_ints.contains_key(lhs) && !const_ints.contains_key(rhs) {
                        match op {
                            IrBinOp::Add
                            | IrBinOp::Mul
                            | IrBinOp::MulFixedTrunc
                            | IrBinOp::BitAnd
                            | IrBinOp::BitOr
                            | IrBinOp::BitXor
                            | IrBinOp::Eq
                            | IrBinOp::Ne => {
                                std::mem::swap(lhs, rhs);
                                changed = true;
                            }
                            IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
                                std::mem::swap(lhs, rhs);
                                *op = match *op {
                                    IrBinOp::Lt => IrBinOp::Gt,
                                    IrBinOp::Le => IrBinOp::Ge,
                                    IrBinOp::Gt => IrBinOp::Lt,
                                    IrBinOp::Ge => IrBinOp::Le,
                                    _ => unreachable!(),
                                };
                                changed = true;
                            }
                            _ => {}
                        }
                    }
                    // Unsigned power-of-two strength reduction: x *% 2^k -> x <<% k,
                    // x / 2^k -> x >> k, x % 2^k -> x & (2^k - 1).
                    if !it.is_signed()
                        && let Some(&(_, c)) = const_ints.get(rhs)
                        && c > 0
                        && (c as u64).is_power_of_two()
                    {
                        let shift = (c as u64).trailing_zeros() as i64;
                        if shift > 0 && shift < it.bit_width() as i64 {
                            match *op {
                                IrBinOp::Mul
                                    if *mode == ArithMode::Wrapping
                                        && (cfg.reduce_u8_pow2_mul_div || *it != IntType::U8) =>
                                {
                                    let k_val = next_val;
                                    next_val += 1;
                                    const_ints.insert(k_val, (*it, shift));
                                    pre_insert = Some(IrInst::ConstInt {
                                        dst: k_val,
                                        ty: IrType::Int(*it),
                                        val: shift,
                                    });
                                    *op = IrBinOp::Shl;
                                    *rhs = k_val;
                                    changed = true;
                                }
                                IrBinOp::Div
                                    if cfg.reduce_u8_pow2_mul_div || *it != IntType::U8 =>
                                {
                                    let k_val = next_val;
                                    next_val += 1;
                                    const_ints.insert(k_val, (*it, shift));
                                    pre_insert = Some(IrInst::ConstInt {
                                        dst: k_val,
                                        ty: IrType::Int(*it),
                                        val: shift,
                                    });
                                    *op = IrBinOp::Shr;
                                    *mode = ArithMode::Wrapping;
                                    *rhs = k_val;
                                    changed = true;
                                }
                                IrBinOp::Rem => {
                                    let mask = c - 1;
                                    let k_val = next_val;
                                    next_val += 1;
                                    const_ints.insert(k_val, (*it, mask));
                                    pre_insert = Some(IrInst::ConstInt {
                                        dst: k_val,
                                        ty: IrType::Int(*it),
                                        val: mask,
                                    });
                                    *op = IrBinOp::BitAnd;
                                    *mode = ArithMode::Wrapping;
                                    *rhs = k_val;
                                    changed = true;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }

            if let Some(pre) = pre_insert {
                let vec = new_insts.get_or_insert_with(|| bb.insts[..idx].to_vec());
                vec.push(pre);
                vec.push(bb.insts[idx].clone());
            } else if let Some(ref mut vec) = new_insts {
                vec.push(bb.insts[idx].clone());
            }
        }
        if let Some(vec) = new_insts {
            bb.insts = vec;
        }
    }
    for bb in &mut func.blocks {
        let before=bb.insts.len();
        bb.insts.retain(|i|!matches!(i,IrInst::Check{cond,..} if const_bools.get(cond)==Some(&true)));
        changed |= before!=bb.insts.len();
    }
    func.next_val = next_val;
    changed
}

fn invert_cmp_op(op: IrBinOp) -> Option<IrBinOp> {
    match op {
        IrBinOp::Eq => Some(IrBinOp::Ne),
        IrBinOp::Ne => Some(IrBinOp::Eq),
        IrBinOp::Lt => Some(IrBinOp::Ge),
        IrBinOp::Ge => Some(IrBinOp::Lt),
        IrBinOp::Le => Some(IrBinOp::Gt),
        IrBinOp::Gt => Some(IrBinOp::Le),
        _ => None,
    }
}

/// Narrows `IndexAddr { index: Cast(u8 -> u16) }` directly to the underlying `u8` index.
/// Running this in SSA before `gvn` ensures that sibling `IndexAddr`s exposed by `mem2reg`
/// (e.g. `let bi = i as u16; if A[bi].f != 0 { A[bi].g = ... }`) share the same narrowed index
/// and CSE together instead of diverging and spilling `bi`.
fn narrow_index_addr_u8_casts(func: &mut IrFunction) -> bool {
    let mut u8_zext_vals: HashMap<ValueId, ValueId> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::Cast {
                dst,
                val,
                from_ty: IrType::Int(IntType::U8),
                to_ty: IrType::Int(IntType::U16),
            } = inst
            {
                u8_zext_vals.insert(*dst, *val);
            }
        }
    }
    if u8_zext_vals.is_empty() {
        return false;
    }
    let mut changed = false;
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            if let IrInst::IndexAddr { index, .. } = inst
                && let Some(&u8_v) = u8_zext_vals.get(index)
            {
                *index = u8_v;
                changed = true;
            }
        }
    }
    changed
}

fn simplify_insts_and_branches(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = crate::cfg::Cfg::build(func);
    let mut field_addrs: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
    let mut slices: HashMap<ValueId, (ValueId, ValueId)> = HashMap::new();
    let mut not_vals: HashMap<ValueId, ValueId> = HashMap::new();
    let mut neg_wrapping_vals: HashMap<ValueId, ValueId> = HashMap::new();
    let mut cmp_defs: HashMap<ValueId, (IrBinOp, ArithMode, IrType, ValueId, ValueId, u16)> =
        HashMap::new();
    let mut const_bools: HashMap<ValueId, bool> = HashMap::new();
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut u8_zext_vals: HashMap<ValueId, ValueId> = HashMap::new();

    for &bi in cfg.rpo_indices() {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::Cast {
                    dst,
                    val,
                    from_ty: IrType::Int(IntType::U8),
                    to_ty: IrType::Int(IntType::U16),
                } => {
                    u8_zext_vals.insert(*dst, *val);
                }
                IrInst::ConstBool { dst, val } => {
                    const_bools.insert(*dst, *val);
                }
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::MakeSlice { dst, ptr, len, .. } => {
                    slices.insert(*dst, (*ptr, *len));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(root, off1)) = field_addrs.get(base)
                        && let Some(sum) = off1.checked_add(*byte_offset)
                    {
                        field_addrs.insert(*dst, (root, sum));
                    } else {
                        field_addrs.insert(*dst, (*base, *byte_offset));
                    }
                }
                IrInst::UnOp {
                    dst,
                    op: IrUnOp::Not,
                    ty: IrType::Bool,
                    val,
                    ..
                } => {
                    not_vals.insert(*dst, *val);
                }
                IrInst::UnOp {
                    dst,
                    op: IrUnOp::Neg,
                    mode: ArithMode::Wrapping,
                    val,
                    ..
                } => {
                    neg_wrapping_vals.insert(*dst, *val);
                }
                IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    ty,
                    lhs,
                    rhs,
                    site_id,
                } if invert_cmp_op(*op).is_some() => {
                    cmp_defs.insert(*dst, (*op, *mode, ty.clone(), *lhs, *rhs, *site_id));
                }
                _ => {}
            }
        }
    }

    let mut changed = false;
    let mut remap: HashMap<ValueId, ValueId> = HashMap::new();
    for bb in &mut func.blocks {
        let mut drop = vec![false; bb.insts.len()];
        for (ii, inst) in bb.insts.iter_mut().enumerate() {
            match inst {
                IrInst::FieldAddr {
                    base, byte_offset, ..
                } => {
                    if let Some(&(root, sum)) = field_addrs.get(base)
                        && let Some(total) = sum.checked_add(*byte_offset)
                    {
                        *base = root;
                        *byte_offset = total;
                        changed = true;
                    }
                }
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    len,
                    ..
                } => {
                    if let Some(&u8_v) = u8_zext_vals.get(index) {
                        *index = u8_v;
                        changed = true;
                    }
                    if let Some(&c_idx) = const_ints.get(index)
                        && c_idx >= 0
                        && (*len == 0 || (c_idx as u64) < (*len as u64))
                        && let Some(off) = (c_idx as u64)
                            .checked_mul(*elem_size as u64)
                            .and_then(|o| u16::try_from(o).ok())
                    {
                        let (new_base, new_off) = if let Some(&(root, off1)) = field_addrs.get(base)
                            && let Some(sum) = off1.checked_add(off)
                        {
                            (root, sum)
                        } else {
                            (*base, off)
                        };
                        *inst = IrInst::FieldAddr {
                            dst: *dst,
                            base: new_base,
                            byte_offset: new_off,
                        };
                        changed = true;
                    }
                }
                IrInst::UnOp {
                    dst,
                    op: IrUnOp::Not,
                    ty: IrType::Bool,
                    val,
                    ..
                } => {
                    if let Some(&orig) = not_vals.get(val) {
                        remap.insert(*dst, orig);
                        drop[ii] = true;
                        changed = true;
                    } else if let Some(&(cop, cmode, ref cty, clhs, crhs, csite)) =
                        cmp_defs.get(val)
                        && let Some(inv_op) = invert_cmp_op(cop)
                    {
                        *inst = IrInst::BinOp {
                            dst: *dst,
                            op: inv_op,
                            mode: cmode,
                            ty: cty.clone(),
                            lhs: clhs,
                            rhs: crhs,
                            site_id: csite,
                        };
                        changed = true;
                    }
                }
                IrInst::UnOp {
                    dst,
                    op: IrUnOp::Neg,
                    mode: ArithMode::Wrapping,
                    val,
                    ..
                } => {
                    if let Some(&orig) = neg_wrapping_vals.get(val) {
                        remap.insert(*dst, orig);
                        drop[ii] = true;
                        changed = true;
                    }
                }
                IrInst::SlicePtr { dst, slice, .. } => {
                    if let Some(&(ptr, _)) = slices.get(slice) {
                        remap.insert(*dst, ptr);
                        drop[ii] = true;
                        changed = true;
                    }
                }
                IrInst::SliceLen { dst, slice } => {
                    if let Some(&(_, len)) = slices.get(slice) {
                        remap.insert(*dst, len);
                        drop[ii] = true;
                        changed = true;
                    }
                }
                IrInst::Cast {
                    dst,
                    from_ty: IrType::Bool,
                    to_ty: IrType::Bool,
                    val,
                } => {
                    remap.insert(*dst, *val);
                    drop[ii] = true;
                    changed = true;
                }
                IrInst::BinOp {
                    dst,
                    op,
                    ty: IrType::Bool,
                    lhs,
                    rhs,
                    ..
                } => {
                    let cb_l = const_bools.get(lhs).copied();
                    let cb_r = const_bools.get(rhs).copied();
                    let var_const = match (cb_l, cb_r) {
                        (None, Some(c)) => Some((*lhs, c)),
                        (Some(c), None) => Some((*rhs, c)),
                        _ => None,
                    };
                    if let Some((v, c)) = var_const {
                        match (*op, c) {
                            (IrBinOp::Eq, true)
                            | (IrBinOp::Ne, false)
                            | (IrBinOp::BitAnd, true)
                            | (IrBinOp::BitOr, false)
                            | (IrBinOp::BitXor, false) => {
                                remap.insert(*dst, v);
                                drop[ii] = true;
                                changed = true;
                            }
                            (IrBinOp::Eq, false)
                            | (IrBinOp::Ne, true)
                            | (IrBinOp::BitXor, true) => {
                                *inst = IrInst::UnOp {
                                    dst: *dst,
                                    op: IrUnOp::Not,
                                    mode: ArithMode::Wrapping,
                                    ty: IrType::Bool,
                                    val: v,
                                    site_id: 0,
                                };
                                changed = true;
                            }
                            (IrBinOp::BitAnd, false) => {
                                *inst = IrInst::ConstBool {
                                    dst: *dst,
                                    val: false,
                                };
                                changed = true;
                            }
                            (IrBinOp::BitOr, true) => {
                                *inst = IrInst::ConstBool {
                                    dst: *dst,
                                    val: true,
                                };
                                changed = true;
                            }
                            _ => {}
                        }
                    } else if lhs == rhs {
                        match op {
                            IrBinOp::Eq => {
                                *inst = IrInst::ConstBool {
                                    dst: *dst,
                                    val: true,
                                };
                                changed = true;
                            }
                            IrBinOp::Ne | IrBinOp::BitXor => {
                                *inst = IrInst::ConstBool {
                                    dst: *dst,
                                    val: false,
                                };
                                changed = true;
                            }
                            IrBinOp::BitAnd | IrBinOp::BitOr => {
                                remap.insert(*dst, *lhs);
                                drop[ii] = true;
                                changed = true;
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        if drop.iter().any(|&d| d) {
            let mut idx = 0usize;
            bb.insts.retain(|_| {
                let keep = !drop[idx];
                idx += 1;
                keep
            });
        }
        if let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = &mut bb.term
            && let Some(&inner) = not_vals.get(cond)
        {
            *cond = inner;
            std::mem::swap(then_bb, else_bb);
            changed = true;
        }
    }
    if !remap.is_empty() {
        apply_val_remap(func, &remap);
    }
    changed
}

fn simplify_cfg(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut changed = false;

    // 1. Fold constant branches & identical-target branches
    let mut const_bools: HashMap<ValueId, bool> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstBool { dst, val } = inst {
                const_bools.insert(*dst, *val);
            }
        }
    }
    for bb in &mut func.blocks {
        if let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = bb.term
        {
            if then_bb == else_bb {
                bb.term = Terminator::Goto(then_bb);
                changed = true;
            } else if let Some(&b) = const_bools.get(&cond) {
                bb.term = Terminator::Goto(if b { then_bb } else { else_bb });
                changed = true;
            }
        }
    }

    // 2. Thread empty `Goto` trampoline blocks (never redirect away from entry block 0)
    let entry_id = func.blocks[0].id;
    let mut empty_goto: HashMap<BlockId, BlockId> = HashMap::new();
    for bb in &func.blocks {
        if bb.id != entry_id
            && bb.insts.is_empty()
            && let Terminator::Goto(t) = bb.term
            && t != bb.id
        {
            empty_goto.insert(bb.id, t);
        }
    }
    if !empty_goto.is_empty() {
        let resolve = |mut b: BlockId| -> BlockId {
            let mut seen = HashSet::new();
            while let Some(&next) = empty_goto.get(&b) {
                if !seen.insert(b) {
                    break;
                }
                b = next;
            }
            b
        };
        for bb in &mut func.blocks {
            match &mut bb.term {
                Terminator::Goto(t) => {
                    let nt = resolve(*t);
                    if nt != *t {
                        *t = nt;
                        changed = true;
                    }
                }
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    let nt = resolve(*then_bb);
                    let ne = resolve(*else_bb);
                    if nt != *then_bb {
                        *then_bb = nt;
                        changed = true;
                    }
                    if ne != *else_bb {
                        *else_bb = ne;
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        let updated_bounds: Vec<(BlockId, u32)> = empty_goto
            .keys()
            .filter_map(|&b| func.loop_bounds.remove(&b).map(|bound| (resolve(b), bound)))
            .collect();
        for (target, bound) in updated_bounds {
            func.loop_bounds.entry(target).or_insert(bound);
        }
    }

    // 3. Remove unreachable blocks (BFS from entry)
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut reachable: HashSet<BlockId> = HashSet::new();
    let mut q = VecDeque::new();
    reachable.insert(entry_id);
    q.push_back(entry_id);
    while let Some(bid) = q.pop_front() {
        let Some(&idx) = id_to_idx.get(&bid) else {
            continue;
        };
        match func.blocks[idx].term {
            Terminator::Goto(t) => {
                if reachable.insert(t) {
                    q.push_back(t);
                }
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if reachable.insert(then_bb) {
                    q.push_back(then_bb);
                }
                if reachable.insert(else_bb) {
                    q.push_back(else_bb);
                }
            }
            _ => {}
        }
    }
    if reachable.len() < func.blocks.len() {
        func.blocks.retain(|b| reachable.contains(&b.id));
        changed = true;
    }

    // 4. Merge single-predecessor `Goto` chains (`A -> B` where `in_deg(B) == 1 && B != entry`)
    let mut in_deg: HashMap<BlockId, usize> = HashMap::new();
    for bb in &func.blocks {
        match bb.term {
            Terminator::Goto(t) => *in_deg.entry(t).or_default() += 1,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                *in_deg.entry(then_bb).or_default() += 1;
                *in_deg.entry(else_bb).or_default() += 1;
            }
            _ => {}
        }
    }
    let mut merged = true;
    while merged {
        merged = false;
        for i in 0..func.blocks.len() {
            if let Terminator::Goto(target) = func.blocks[i].term
                && target != entry_id
                && target != func.blocks[i].id
                && in_deg.get(&target).copied() == Some(1)
                && let Some(tidx) = func.blocks.iter().position(|b| b.id == target)
            {
                let mut target_bb = func.blocks.remove(tidx);
                let src_idx = if tidx < i { i - 1 } else { i };
                let src_id = func.blocks[src_idx].id;
                func.blocks[src_idx].insts.append(&mut target_bb.insts);
                func.blocks[src_idx].term = target_bb.term;
                if let Some(bound) = func.loop_bounds.remove(&target) {
                    func.loop_bounds.entry(src_id).or_insert(bound);
                }
                in_deg.remove(&target);
                changed = true;
                merged = true;
                break;
            }
        }
    }

    changed
}

fn forward_and_coalesce_locals(func: &mut IrFunction) -> bool {
    let n_slots = func.locals.len();
    if n_slots == 0 {
        return false;
    }
    let mut changed = false;

    let mut addr_taken = vec![false; n_slots];
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst
                && let Some(f) = addr_taken.get_mut(*slot as usize)
            {
                *f = true;
            }
        }
    }

    // 1. Intra-BB `StoreLocal(s, v)` -> `LoadLocal(dst, s)` forwarding + same-BB dead overwrite
    let mut val_remap: HashMap<ValueId, ValueId> = HashMap::new();
    for bb in &mut func.blocks {
        let mut defined_in_bb: HashSet<ValueId> = HashSet::new();
        let mut last_val: HashMap<SlotId, ValueId> = HashMap::new();
        let mut last_store_idx: HashMap<SlotId, usize> = HashMap::new();
        let mut drop = vec![false; bb.insts.len()];

        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                defined_in_bb.insert(d);
            }
            match inst {
                IrInst::StoreLocal { slot, val, .. } => {
                    let s = *slot as usize;
                    if s < n_slots && !addr_taken[s] {
                        if last_val.get(slot) == Some(val) {
                            drop[ii] = true;
                            changed = true;
                            continue;
                        }
                        if let Some(prev_si) = last_store_idx.insert(*slot, ii) {
                            drop[prev_si] = true;
                            changed = true;
                        }
                        if defined_in_bb.contains(val) {
                            last_val.insert(*slot, *val);
                        } else {
                            last_val.remove(slot);
                        }
                    }
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    let s = *slot as usize;
                    if s < n_slots && !addr_taken[s] {
                        if let Some(&pv) = last_val.get(slot) {
                            val_remap.insert(*dst, pv);
                            drop[ii] = true;
                            changed = true;
                        } else {
                            // `slot` was read before any subsequent overwrite
                            last_store_idx.remove(slot);
                            last_val.insert(*slot, *dst);
                        }
                    }
                }
                _ => {}
            }
        }
        if drop.iter().any(|&d| d) {
            let mut keep_idx = 0usize;
            bb.insts.retain(|_| {
                let keep = !drop[keep_idx];
                keep_idx += 1;
                keep
            });
        }
    }
    if !val_remap.is_empty() {
        apply_val_remap(func, &val_remap);
    }

    // 2. Copy-coalesce single-read non-escaping temporaries (`tmp -> dst`) directly in MIR
    for _ in 0..n_slots {
        let mut read_locs: HashMap<SlotId, Vec<(usize, usize)>> = HashMap::new();
        let mut write_locs: HashMap<SlotId, Vec<(usize, usize)>> = HashMap::new();
        let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                inst.for_each_use(|v| *val_uses.entry(v).or_default() += 1);
                match inst {
                    IrInst::LoadLocal { slot, .. } => {
                        read_locs.entry(*slot).or_default().push((bi, ii));
                    }
                    IrInst::StoreLocal { slot, .. } => {
                        write_locs.entry(*slot).or_default().push((bi, ii));
                    }
                    _ => {}
                }
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
                *val_uses.entry(v).or_default() += 1;
            }
        }

        let mut coalesce_pair: Option<(SlotId, SlotId, usize, usize)> = None;
        for s in func.param_count..n_slots {
            let tmp = s as SlotId;
            if addr_taken[s] {
                continue;
            }
            let Some(rlocs) = read_locs.get(&tmp) else {
                continue;
            };
            if rlocs.len() != 1 {
                continue;
            }
            let (rb, ri) = rlocs[0];
            let bb = &func.blocks[rb];
            let IrInst::LoadLocal { dst: v, .. } = bb.insts[ri] else {
                continue;
            };
            let Some(IrInst::StoreLocal {
                slot: dst_slot,
                val: v2,
                ..
            }) = bb.insts.get(ri + 1)
            else {
                continue;
            };
            if *v2 != v
                || *dst_slot == tmp
                || (*dst_slot as usize) < func.param_count
                || addr_taken.get(*dst_slot as usize).copied().unwrap_or(true)
                || val_uses.get(&v).copied() != Some(1)
            {
                continue;
            }
            let dst_only_written_here = write_locs
                .get(dst_slot)
                .is_some_and(|wl| wl.len() == 1 && wl[0] == (rb, ri + 1));
            let dst_read_before = read_locs.get(dst_slot).is_some_and(|dlocs| {
                dlocs
                    .iter()
                    .any(|&(db, di)| db < rb || (db == rb && di <= ri))
            });
            // Soundness: ensure NO `StoreLocal(tmp, ...)` can execute while `dst_slot` is live!
            // Compute blocks from which a `LoadLocal(dst_slot)` is reachable without first passing
            // through `rb` (the unique write of `dst_slot`), and also check `rb` after `ri + 1`.
            let tmp_clobbers_live_dst = if dst_only_written_here && !dst_read_before {
                let id_to_idx: HashMap<BlockId, usize> = func
                    .blocks
                    .iter()
                    .enumerate()
                    .map(|(i, b)| (b.id, i))
                    .collect();
                let mut preds: Vec<Vec<usize>> = vec![Vec::new(); func.blocks.len()];
                for (bi, b) in func.blocks.iter().enumerate() {
                    match b.term {
                        Terminator::Goto(t) => {
                            if let Some(&ti) = id_to_idx.get(&t) {
                                preds[ti].push(bi);
                            }
                        }
                        Terminator::Branch {
                            then_bb, else_bb, ..
                        } => {
                            if let Some(&ti) = id_to_idx.get(&then_bb) {
                                preds[ti].push(bi);
                            }
                            if let Some(&ei) = id_to_idx.get(&else_bb) {
                                preds[ei].push(bi);
                            }
                        }
                        _ => {}
                    }
                }
                let mut dst_live_in = vec![false; func.blocks.len()];
                let mut dst_live_out = vec![false; func.blocks.len()];
                let mut q: VecDeque<usize> = VecDeque::new();
                if let Some(dlocs) = read_locs.get(dst_slot) {
                    for &(db, _) in dlocs {
                        if db != rb && !dst_live_in[db] {
                            dst_live_in[db] = true;
                            q.push_back(db);
                        }
                    }
                }
                while let Some(b) = q.pop_front() {
                    for &p in &preds[b] {
                        dst_live_out[p] = true;
                        if p != rb && !dst_live_in[p] {
                            dst_live_in[p] = true;
                            q.push_back(p);
                        }
                    }
                }
                write_locs.get(&tmp).is_some_and(|wlocs| {
                    wlocs.iter().any(|&(wb, wi)| {
                        if wb == rb {
                            wi > ri + 1
                                && (dst_live_out[rb]
                                    || read_locs
                                        .get(dst_slot)
                                        .is_some_and(|dl| dl.iter().any(|&(db, di)| db == rb && di > wi)))
                        } else {
                            dst_live_out[wb]
                                || read_locs
                                    .get(dst_slot)
                                    .is_some_and(|dl| dl.iter().any(|&(db, di)| db == wb && di > wi))
                        }
                    })
                })
            } else {
                true
            };
            if dst_only_written_here && !dst_read_before && !tmp_clobbers_live_dst {
                coalesce_pair = Some((tmp, *dst_slot, rb, ri));
                break;
            }
        }
        let Some((tmp, dst_slot, rb, ri)) = coalesce_pair else {
            break;
        };
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                if let IrInst::StoreLocal { slot, .. } = inst
                    && *slot == tmp
                {
                    *slot = dst_slot;
                }
            }
        }
        func.blocks[rb].insts.remove(ri + 1);
        func.blocks[rb].insts.remove(ri);
        changed = true;
    }

    // 2b. Tail-return forwarding: if non-entry `bb` is `[v = LoadLocal(tmp); Return(Some(v))]`
    //     and `tmp` is only read there, forward predecessor `StoreLocal(tmp, val); Goto(bb)`
    //     directly into `Return(Some(val))`. Unreachable `bb` is later removed by `simplify_cfg`.
    let mut read_counts = vec![0usize; n_slots];
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::LoadLocal { slot, .. } = inst
                && let Some(c) = read_counts.get_mut(*slot as usize)
            {
                *c += 1;
            }
        }
    }
    let mut tail_candidates: Vec<(BlockId, SlotId)> = Vec::new();
    for bb in func.blocks.iter().skip(1) {
        if bb.insts.len() != 1 {
            continue;
        }
        let IrInst::LoadLocal { dst: v, slot: tmp, .. } = bb.insts[0] else {
            continue;
        };
        let ts = tmp as usize;
        if ts >= func.param_count
            && ts < n_slots
            && !addr_taken[ts]
            && read_counts[ts] == 1
            && matches!(bb.term, Terminator::Return(Some(rv)) if rv == v)
        {
            tail_candidates.push((bb.id, tmp));
        }
    }
    for (target_bb, tmp) in tail_candidates {
        for pbb in &mut func.blocks {
            if matches!(pbb.term, Terminator::Goto(t) if t == target_bb)
                && matches!(pbb.insts.last(), Some(IrInst::StoreLocal { slot, .. }) if *slot == tmp)
                && let Some(IrInst::StoreLocal { val, .. }) = pbb.insts.pop()
            {
                pbb.term = Terminator::Return(Some(val));
                changed = true;
            }
        }
    }

    // 3. Exact CFG Global Local DSE: backward liveness over non-escaping locals across blocks.
    let cfg = crate::cfg::Cfg::build(func);
    let mut id_to_idx: HashMap<BlockId, usize> = HashMap::with_capacity(func.blocks.len());
    for (bi, bb) in func.blocks.iter().enumerate() {
        id_to_idx.insert(bb.id, bi);
    }
    let mut use_sets: Vec<HashSet<usize>> = vec![HashSet::new(); func.blocks.len()];
    let mut def_sets: Vec<HashSet<usize>> = vec![HashSet::new(); func.blocks.len()];
    for &bi in cfg.rpo_indices() {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::LoadLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < n_slots && !addr_taken[s] && !def_sets[bi].contains(&s) {
                        use_sets[bi].insert(s);
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < n_slots && !addr_taken[s] {
                        def_sets[bi].insert(s);
                    }
                }
                _ => {}
            }
        }
    }
    let mut live_in: Vec<HashSet<usize>> = vec![HashSet::new(); func.blocks.len()];
    let mut live_out: Vec<HashSet<usize>> = vec![HashSet::new(); func.blocks.len()];
    loop {
        let mut df_changed = false;
        for &bi in cfg.rpo_indices().iter().rev() {
            let mut out = HashSet::new();
            for &succ_id in cfg.succs(func.blocks[bi].id) {
                if let Some(&sbi) = id_to_idx.get(&succ_id) {
                    out.extend(live_in[sbi].iter().copied());
                }
            }
            let mut in_set = use_sets[bi].clone();
            for &s in &out {
                if !def_sets[bi].contains(&s) {
                    in_set.insert(s);
                }
            }
            if out != live_out[bi] {
                live_out[bi] = out;
                df_changed = true;
            }
            if in_set != live_in[bi] {
                live_in[bi] = in_set;
                df_changed = true;
            }
        }
        if !df_changed {
            break;
        }
    }
    for &bi in cfg.rpo_indices() {
        let bb = &mut func.blocks[bi];
        let mut live = live_out[bi].clone();
        let mut drop = vec![false; bb.insts.len()];
        for (ii, inst) in bb.insts.iter().enumerate().rev() {
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < n_slots && !addr_taken[s] {
                        if !live.contains(&s) {
                            drop[ii] = true;
                            changed = true;
                        } else {
                            live.remove(&s);
                        }
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < n_slots && !addr_taken[s] {
                        live.insert(s);
                    }
                }
                _ => {}
            }
        }
        if drop.iter().any(|&d| d) {
            let mut idx = 0usize;
            bb.insts.retain(|_| {
                let keep = !drop[idx];
                idx += 1;
                keep
            });
        }
    }

    changed
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum MemBase {
    Global(u32),
    Local(u32),
}

fn scalar_mem_size(ty: &IrType) -> u16 {
    match ty {
        IrType::Bool | IrType::Handle(_) => 1,
        IrType::Int(it) | IrType::Fixed { base: it, .. } => it.byte_size(),
        IrType::Ref { .. } | IrType::VolatileRef { .. } | IrType::FnPtr(_) => 2,
        _ => 0,
    }
}

fn mem_ranges_overlap(o0: u16, s0: u16, o1: u16, s1: u16) -> bool {
    (o0 as u32) < (o1 as u32 + s1 as u32) && (o1 as u32) < (o0 as u32 + s0 as u32)
}

/// Scalar store-to-load forwarding and redundant load elimination on `AddrGlobal`/`AddrLocal`
/// derived pointers. Never caches raw `ConstInt` pointers, preserving MMIO semantics.
fn forward_memory_loads(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = crate::cfg::Cfg::build(func);
    let rpo_indices = cfg.rpo_indices();
    if rpo_indices.is_empty() {
        return false;
    }
    let escaped_locals = func.escaped_locals();

    let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
    let mut is_const_val: HashSet<ValueId> = HashSet::new();
    let mut ptr_map: HashMap<ValueId, (MemBase, u16)> = HashMap::new();

    for &bi in rpo_indices {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_vals.insert(*dst, *val);
                    is_const_val.insert(*dst);
                }
                IrInst::ConstBool { dst, .. } => {
                    is_const_val.insert(*dst);
                }
                IrInst::AddrGlobal { dst, global } => {
                    ptr_map.insert(*dst, (MemBase::Global(*global), 0));
                }
                IrInst::AddrLocal { dst, slot } => {
                    ptr_map.insert(*dst, (MemBase::Local(*slot), 0));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(b, off)) = ptr_map.get(base)
                        && let Some(noff) = off.checked_add(*byte_offset)
                    {
                        ptr_map.insert(*dst, (b, noff));
                    }
                }
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    len,
                    ..
                } => {
                    if let Some(&(b, off)) = ptr_map.get(base)
                        && let Some(&c_idx) = const_vals.get(index)
                        && (*len == 0 || (c_idx >= 0 && (c_idx as u16) < *len))
                        && let Some(ioff) =
                            u16::try_from(c_idx).ok().and_then(|i| i.checked_mul(*elem_size))
                        && let Some(noff) = off.checked_add(ioff)
                    {
                        ptr_map.insert(*dst, (b, noff));
                    }
                }
                _ => {}
            }
        }
    }

    if ptr_map.is_empty() {
        return false;
    }

    type MemState = HashMap<(MemBase, u16), (IrType, ValueId, u16)>;
    let resolve = |mut v: ValueId, remap: &HashMap<ValueId, ValueId>| -> ValueId {
        let mut hops = 0;
        while let Some(&next) = remap.get(&v) {
            if next == v || hops > 16 {
                break;
            }
            v = next;
            hops += 1;
        }
        v
    };

    let mut out_states: HashMap<BlockId, MemState> = HashMap::new();
    let mut remap: HashMap<ValueId, ValueId> = HashMap::new();
    let mut drop_blocks: HashMap<usize, Vec<bool>> = HashMap::new();
    let mut changed = false;

    for &bi in rpo_indices {
        let bb = &func.blocks[bi];
        let preds = cfg.reachable_preds(bb.id);
        let mut state: MemState = if preds.len() == 1
            && let Some(p_state) = out_states.get(&preds[0])
        {
            p_state
                .iter()
                .filter(|&(_, (_, v, _))| is_const_val.contains(v))
                .map(|(&k, v)| (k, v.clone()))
                .collect()
        } else {
            HashMap::new()
        };

        let mut drops = vec![false; bb.insts.len()];
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::LoadPtr {
                    dst,
                    addr,
                    ty,
                    volatile,
                } => {
                    let sz = scalar_mem_size(ty);
                    if sz > 0
                        && let Some(&(base, off)) = ptr_map.get(addr)
                    {
                        if *volatile {
                            state.retain(|&(b, o), &mut (_, _, esz)| {
                                b != base || !mem_ranges_overlap(o, esz, off, sz)
                            });
                        } else if let Some((cty, cval, _)) = state.get(&(base, off))
                            && cty == ty
                        {
                            remap.insert(*dst, *cval);
                            drops[ii] = true;
                            changed = true;
                        } else {
                            state.insert((base, off), (ty.clone(), *dst, sz));
                        }
                    }
                }
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile,
                } => {
                    let sz = scalar_mem_size(ty);
                    if sz > 0
                        && let Some(&(base, off)) = ptr_map.get(addr)
                    {
                        state.retain(|&(b, o), &mut (_, _, esz)| {
                            if b == base {
                                !mem_ranges_overlap(o, esz, off, sz)
                            } else {
                                !matches!((base, b), (MemBase::Global(_), MemBase::Global(_)))
                            }
                        });
                        if !*volatile {
                            let resolved_val = resolve(*val, &remap);
                            state.insert((base, off), (ty.clone(), resolved_val, sz));
                        }
                    } else {
                        state.retain(|&(b, _), _| {
                            matches!(
                                b,
                                MemBase::Local(s)
                                    if !escaped_locals.get(s as usize).copied().unwrap_or(true)
                            )
                        });
                    }
                }
                IrInst::BcdRight { .. }
                | IrInst::BcdFromInt { .. }
                | IrInst::BcdChain { .. }
                | IrInst::BcdChainConst { .. }
                | IrInst::BcdShiftByte { .. }
                | IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
                | IrInst::MemSet { .. }
                | IrInst::MemCopy { .. }
                | IrInst::MemFill { .. }
                | IrInst::StateDispatch { .. }
                | IrInst::StateTransition { .. }
                | IrInst::PoolAlloc { .. }
                | IrInst::PoolFree { .. }
                | IrInst::QueuePush { .. }
                | IrInst::QueuePop { .. }
                | IrInst::BankEnter { .. }
                | IrInst::BankExit { .. }
                | IrInst::CriticalEnter
                | IrInst::CriticalExit => {
                    state.retain(|&(b, _), _| {
                        matches!(
                            b,
                            MemBase::Local(s)
                                if !escaped_locals.get(s as usize).copied().unwrap_or(true)
                        )
                    });
                }
                IrInst::InlineAsm { .. } => {
                    state.clear();
                }
                _ => {}
            }
        }
        drop_blocks.insert(bi, drops);
        out_states.insert(bb.id, state);
    }

    if changed {
        for (bi, drops) in drop_blocks {
            if drops.iter().any(|&d| d) {
                let mut idx = 0usize;
                func.blocks[bi].insts.retain(|_| {
                    let keep = !drops[idx];
                    idx += 1;
                    keep
                });
            }
        }
        apply_val_remap(func, &remap);
    }

    changed
}

fn is_pure_inst(inst: &IrInst) -> bool {
    match inst {
        IrInst::ConstInt { .. }
        | IrInst::ConstBool { .. }
        | IrInst::LoadLocal { .. }
        | IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::AddrFn { .. }
        | IrInst::FieldAddr { .. }
        | IrInst::LoadPtr {
            volatile: false, ..
        }
        | IrInst::Cast { .. }
        | IrInst::FixedInt { .. }
        | IrInst::MakeSlice { .. }
        | IrInst::SlicePtr { .. }
        | IrInst::SliceLen { .. }
        | IrInst::StateTag { .. }
        | IrInst::Phi { .. } => true,
        IrInst::UnOp { op, mode, .. } => *op == IrUnOp::Not || *mode == ArithMode::Wrapping,
        IrInst::BinOp { op, mode, .. } => {
            (*mode == ArithMode::Wrapping
                && matches!(
                    op,
                    IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul | IrBinOp::Shl | IrBinOp::Shr
                ))
                || matches!(
                    op,
                    IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge
                        | IrBinOp::BitAnd
                        | IrBinOp::BitOr
                        | IrBinOp::BitXor
                )
        }
        _ => false,
    }
}

pub fn dce(func: &mut IrFunction) -> bool {
    let mut uses: HashMap<ValueId, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| *uses.entry(v).or_default() += 1);
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            *uses.entry(v).or_default() += 1;
        }
    }

    let mut changed = false;
    for bb in &mut func.blocks {
        let before = bb.insts.len();
        bb.insts.retain(|inst| {
            if is_pure_inst(inst)
                && let Some(d) = inst.dst()
                && uses.get(&d).copied().unwrap_or(0) == 0
            {
                return false;
            }
            true
        });
        if bb.insts.len() < before {
            changed = true;
        }
    }
    changed
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum BcdBase {
    Local(SlotId),
    Global(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BcdAddr {
    base: BcdBase,
    off: u16,
}

fn bcd_addrs_disjoint(a: BcdAddr, a_len: u16, b: BcdAddr, b_len: u16) -> bool {
    a.base != b.base
        || a.off.saturating_add(a_len) <= b.off
        || b.off.saturating_add(b_len) <= a.off
}

fn bcd_addrs_disjoint_or_identical(a: BcdAddr, b: BcdAddr, len: u16) -> bool {
    a == b || bcd_addrs_disjoint(a, len, b, len)
}

/// Elides single-use `MemCopy` operand snapshots into temporary local slots (`__bcd_result`)
/// when the source address cannot be modified before the consuming BCD operation and the
/// operation's destination is proven either disjoint from or identical to the source (#126).
pub fn elide_bcd_operand_snapshots(program: &mut IrProgram) -> bool {
    let fn_names: Vec<String> = program.functions.iter().map(|f| f.name.clone()).collect();
    let mut any_changed = false;

    for func in &mut program.functions {
        if func.blocks.is_empty() {
            continue;
        }
        loop {
            let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
            let mut slot_addr_cnt: HashMap<SlotId, usize> = HashMap::new();
            let mut slot_scalar_access: HashSet<SlotId> = HashSet::new();
            let mut val_addr: HashMap<ValueId, BcdAddr> = HashMap::new();
            let mut val_base: HashMap<ValueId, BcdBase> = HashMap::new();

            for bb in &func.blocks {
                for inst in &bb.insts {
                    inst.for_each_use(|v| *val_uses.entry(v).or_insert(0) += 1);
                    match inst {
                        IrInst::AddrLocal { dst, slot } => {
                            *slot_addr_cnt.entry(*slot).or_insert(0) += 1;
                            val_addr.insert(
                                *dst,
                                BcdAddr {
                                    base: BcdBase::Local(*slot),
                                    off: 0,
                                },
                            );
                            val_base.insert(*dst, BcdBase::Local(*slot));
                        }
                        IrInst::AddrGlobal { dst, global } => {
                            val_addr.insert(
                                *dst,
                                BcdAddr {
                                    base: BcdBase::Global(*global),
                                    off: 0,
                                },
                            );
                            val_base.insert(*dst, BcdBase::Global(*global));
                        }
                        IrInst::FieldAddr {
                            dst,
                            base,
                            byte_offset,
                        } => {
                            if let Some(&ba) = val_addr.get(base) {
                                val_addr.insert(
                                    *dst,
                                    BcdAddr {
                                        base: ba.base,
                                        off: ba.off.saturating_add(*byte_offset),
                                    },
                                );
                            }
                            if let Some(&b) = val_base.get(base) {
                                val_base.insert(*dst, b);
                            }
                        }
                        IrInst::IndexAddr { dst, base, .. } => {
                            if let Some(&b) = val_base.get(base) {
                                val_base.insert(*dst, b);
                            }
                        }
                        IrInst::Cast { dst, val, .. } => {
                            if let Some(&ba) = val_addr.get(val) {
                                val_addr.insert(*dst, ba);
                            }
                            if let Some(&b) = val_base.get(val) {
                                val_base.insert(*dst, b);
                            }
                        }
                        IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. } => {
                            slot_scalar_access.insert(*slot);
                        }
                        _ => {}
                    }
                }
                match bb.term {
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                        *val_uses.entry(v).or_insert(0) += 1;
                    }
                    _ => {}
                }
            }

            // Precompute whether any instruction in `func` might write to a given BcdBase
            // (used to elide read-only multi-use BCD snapshots such as `digits_lsd()`).
            let mut has_unknown_write = false;
            let mut written_bases: HashSet<BcdBase> = HashSet::new();
            for bb in &func.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::StoreLocal { slot, .. } => {
                            written_bases.insert(BcdBase::Local(*slot));
                        }
                        IrInst::StorePtr { addr, .. }
                        | IrInst::MemSet { dst_addr: addr, .. }
                        | IrInst::MemFill { dst_addr: addr, .. }
                        | IrInst::BcdFromInt { out: addr, .. }
                        | IrInst::BcdRight { out: addr, .. }
                        | IrInst::BcdChain { out: addr, .. }
                        | IrInst::BcdChainConst { out: addr, .. } => {
                            if let Some(&b) = val_base.get(addr) {
                                written_bases.insert(b);
                            } else {
                                has_unknown_write = true;
                            }
                        }
                        IrInst::MemCopy { dst_addr, .. } => {
                            if let Some(&b) = val_base.get(dst_addr) {
                                written_bases.insert(b);
                            } else {
                                has_unknown_write = true;
                            }
                        }
                        IrInst::Call { func: cid, .. } => {
                            let cname = fn_names
                                .get(*cid as usize)
                                .map(String::as_str)
                                .unwrap_or("");
                            let read_only_bcd = cname.starts_with("__aun_bcd_digit_")
                                || (cname.starts_with("__aun_bcd_to_")
                                    && !cname.starts_with("__aun_bcd_to_ascii_"));
                            if !read_only_bcd {
                                has_unknown_write = true;
                            }
                        }
                        IrInst::ExternCall { .. }
                        | IrInst::CallIndirect { .. }
                        | IrInst::StateDispatch { .. }
                        | IrInst::StateTransition { .. }
                        | IrInst::InlineAsm { .. } => {
                            has_unknown_write = true;
                        }
                        _ => {}
                    }
                }
            }

            let mut changed_round = false;
            for bb in &mut func.blocks {
                let mut rewrite: Option<(usize, usize, ValueId, ValueId)> = None;
                for i in 0..bb.insts.len() {
                    let IrInst::MemCopy {
                        dst_addr,
                        src_addr,
                        len,
                    } = bb.insts[i]
                    else {
                        continue;
                    };
                    let Some(&BcdAddr {
                        base: BcdBase::Local(tmp_slot),
                        off: 0,
                    }) = val_addr.get(&dst_addr)
                    else {
                        continue;
                    };
                    if (tmp_slot as usize) < func.param_count
                        || slot_scalar_access.contains(&tmp_slot)
                        || slot_addr_cnt.get(&tmp_slot).copied().unwrap_or(0) != 1
                        || val_uses.get(&dst_addr).copied().unwrap_or(0) != 2
                    {
                        continue;
                    }
                    let Some(&src_ba) = val_addr.get(&src_addr) else {
                        continue;
                    };
                    // Find the single remaining use of `dst_addr` in this block (directly or via 1 Cast).
                    let mut direct_use: Option<usize> = None;
                    for j in (i + 1)..bb.insts.len() {
                        let mut uses_dst = false;
                        bb.insts[j].for_each_use(|v| {
                            if v == dst_addr {
                                uses_dst = true;
                            }
                        });
                        if uses_dst {
                            direct_use = Some(j);
                            break;
                        }
                    }
                    let Some(use_idx) = direct_use else {
                        continue;
                    };
                    // Multi-use read-only snapshot (e.g. `digits_lsd()` / `digits_msd()`):
                    // if `src_ba.base` is never written anywhere in `func`, read it in place.
                    if let IrInst::Cast {
                        dst: ptr_v,
                        val,
                        ..
                    } = bb.insts[use_idx]
                        && val == dst_addr
                        && val_uses.get(&ptr_v).copied().unwrap_or(0) > 1
                        && !has_unknown_write
                        && !written_bases.contains(&src_ba.base)
                    {
                        rewrite = Some((i, use_idx, dst_addr, src_addr));
                        break;
                    }
                    let (rewrite_idx, consumer_idx, consumer_v) =
                        if let IrInst::Cast {
                            dst: ptr_v,
                            val,
                            ..
                        } = bb.insts[use_idx]
                            && val == dst_addr
                            && val_uses.get(&ptr_v).copied().unwrap_or(0) == 1
                        {
                            let mut ptr_use: Option<usize> = None;
                            for j in (use_idx + 1)..bb.insts.len() {
                                let mut uses_ptr = false;
                                bb.insts[j].for_each_use(|v| {
                                    if v == ptr_v {
                                        uses_ptr = true;
                                    }
                                });
                                if uses_ptr {
                                    ptr_use = Some(j);
                                    break;
                                }
                            }
                            let Some(ci) = ptr_use else {
                                continue;
                            };
                            (use_idx, ci, ptr_v)
                        } else {
                            (use_idx, use_idx, dst_addr)
                        };

                    // Ensure nothing in `(i + 1)..consumer_idx` can modify `src_ba`.
                    let mut clobbered = false;
                    for inst in &bb.insts[(i + 1)..consumer_idx] {
                        match inst {
                            IrInst::ConstInt { .. }
                            | IrInst::ConstBool { .. }
                            | IrInst::AddrLocal { .. }
                            | IrInst::AddrGlobal { .. }
                            | IrInst::FieldAddr { .. }
                            | IrInst::IndexAddr { .. }
                            | IrInst::Cast { .. }
                            | IrInst::FixedInt { .. }
                            | IrInst::LoadLocal { .. }
                            | IrInst::LoadPtr { .. }
                            | IrInst::BinOp { .. }
                            | IrInst::UnOp { .. }
                            | IrInst::BcdCompare { .. }
                            | IrInst::Assert { .. }
                            | IrInst::Check { .. } => {}
                            IrInst::StoreLocal { slot, .. } => {
                                if src_ba.base == BcdBase::Local(*slot) {
                                    clobbered = true;
                                    break;
                                }
                            }
                            IrInst::StorePtr { addr, ty, .. } => {
                                let wlen = match ty {
                                    IrType::Bool | IrType::Int(IntType::U8 | IntType::I8) => 1,
                                    IrType::Int(IntType::U16 | IntType::I16) => 2,
                                    IrType::Int(IntType::U32 | IntType::I32) => 4,
                                    _ => u16::MAX,
                                };
                                if wlen == u16::MAX
                                    || !val_addr.get(addr).is_some_and(|&d2_ba| {
                                        bcd_addrs_disjoint(d2_ba, wlen, src_ba, len)
                                    })
                                {
                                    clobbered = true;
                                    break;
                                }
                            }
                            IrInst::MemCopy {
                                dst_addr: d2,
                                len: len2,
                                ..
                            } => {
                                if !val_addr
                                    .get(d2)
                                    .is_some_and(|&d2_ba| bcd_addrs_disjoint(d2_ba, *len2, src_ba, len))
                                {
                                    clobbered = true;
                                    break;
                                }
                            }
                            IrInst::BcdFromInt { out, digits, .. }
                            | IrInst::BcdRight { out, digits, .. }
                            | IrInst::BcdChain { out, digits, .. }
                            | IrInst::BcdChainConst { out, digits, .. } => {
                                let dlen = u16::from(digits.div_ceil(2));
                                if !val_addr
                                    .get(out)
                                    .is_some_and(|&d2_ba| bcd_addrs_disjoint(d2_ba, dlen, src_ba, len))
                                {
                                    clobbered = true;
                                    break;
                                }
                            }
                            _ => {
                                clobbered = true;
                                break;
                            }
                        }
                    }
                    if clobbered {
                        continue;
                    }

                    // Verify the consuming operation can safely read `src_ba` in place.
                    let safe_consumer = match &bb.insts[consumer_idx] {
                        IrInst::MemCopy {
                            dst_addr: c_dst,
                            src_addr: c_src,
                            len: c_len,
                        } => {
                            *c_src == consumer_v
                                && *c_dst != consumer_v
                                && *c_len == len
                                && val_addr.get(c_dst).is_some_and(|&out_ba| {
                                    bcd_addrs_disjoint(out_ba, *c_len, src_ba, len)
                                })
                        }
                        IrInst::BcdCompare { lhs, rhs, .. } => {
                            *lhs == consumer_v || *rhs == consumer_v
                        }
                        IrInst::BcdRight { out, val, .. } => {
                            *val == consumer_v
                                && *out != consumer_v
                                && val_addr.get(out).is_some_and(|&out_ba| {
                                    bcd_addrs_disjoint_or_identical(out_ba, src_ba, len)
                                })
                        }
                        IrInst::BcdChain { out, lhs, rhs, .. } => {
                            (*lhs == consumer_v || *rhs == consumer_v)
                                && *out != consumer_v
                                && val_addr.get(out).is_some_and(|&out_ba| {
                                    bcd_addrs_disjoint_or_identical(out_ba, src_ba, len)
                                })
                        }
                        IrInst::BcdChainConst { out, lhs, .. } => {
                            *lhs == consumer_v
                                && *out != consumer_v
                                && val_addr.get(out).is_some_and(|&out_ba| {
                                    bcd_addrs_disjoint_or_identical(out_ba, src_ba, len)
                                })
                        }
                        IrInst::Call { func: cid, args, .. } => {
                            let cname = fn_names
                                .get(*cid as usize)
                                .map(String::as_str)
                                .unwrap_or("");
                            let is_bcd_add_sub = cname.starts_with("__aun_bcd_add_")
                                || cname.starts_with("__aun_bcd_sub_");
                            let is_bcd_to_int = cname.starts_with("__aun_bcd_to_")
                                && !cname.starts_with("__aun_bcd_to_ascii_");
                            let is_bcd_to_ascii = cname.starts_with("__aun_bcd_to_ascii_");
                            let is_bcd_read_only = is_bcd_to_int
                                || cname.starts_with("__aun_bcd_digit_");
                            (is_bcd_read_only && !args.is_empty() && args[0] == consumer_v)
                                || (is_bcd_to_ascii
                                    && args.len() >= 2
                                    && args[0] == consumer_v
                                    && args[1] != consumer_v
                                    && val_addr.get(&args[1]).is_some_and(|&out_ba| {
                                        bcd_addrs_disjoint(out_ba, len.saturating_mul(2), src_ba, len)
                                    }))
                                || (is_bcd_add_sub
                                    && args.len() >= 3
                                    && args[0] != consumer_v
                                    && args[1..].contains(&consumer_v)
                                    && val_addr.get(&args[0]).is_some_and(|&out_ba| {
                                        bcd_addrs_disjoint_or_identical(out_ba, src_ba, len)
                                    }))
                        }
                        _ => false,
                    };
                    if safe_consumer {
                        rewrite = Some((i, rewrite_idx, dst_addr, src_addr));
                        break;
                    }
                }
                if let Some((mc_idx, rw_idx, old_v, new_v)) = rewrite {
                    bb.insts[rw_idx].for_each_use_mut(|v| {
                        if *v == old_v {
                            *v = new_v;
                        }
                    });
                    bb.insts.remove(mc_idx);
                    changed_round = true;
                    any_changed = true;
                }
            }
            if !changed_round {
                break;
            }
        }
    }
    any_changed
}

/// Shared-IR follow-up optimizations for BCD add/sub chains (#120):
/// 1. Proven direct destinations for checked-syntax `a + b`, `a - b`, `+=`, `-=` once
///    `retain_checks` has stripped overflow checks (preserving staging whenever a check
///    remains so trapped writes never clobber the destination).
/// 2. Proven small constant updates (`1..=99`, especially `+% 1` / `-% 1`) lowered to
///    `IrInst::BcdChainConst` with proven `in_place` flag, eliminating literal RAM setup.
pub fn optimize_bcd_chains(program: &mut IrProgram) -> bool {
    let mut bcd_helpers: HashMap<u32, (bool, u8, bool, bool)> = HashMap::new();
    for (fid, f) in program.functions.iter().enumerate() {
        let rest = if let Some(r) = f.name.strip_prefix("__aun_bcd_add_") {
            (false, r)
        } else if let Some(r) = f.name.strip_prefix("__aun_bcd_sub_") {
            (true, r)
        } else {
            continue;
        };
        let Some((d_str, mode_str)) = rest.1.split_once('_') else {
            continue;
        };
        let Ok(digits) = d_str.parse::<u8>() else {
            continue;
        };
        if !(1..=16).contains(&digits) {
            continue;
        }
        let is_trap_free = !f.blocks.iter().any(|bb| {
            bb.insts
                .iter()
                .any(|i| matches!(i, IrInst::Check { .. } | IrInst::Panic { .. }))
        });
        let can_const_chain = mode_str == "wrap" || (mode_str == "checked" && is_trap_free);
        bcd_helpers.insert(fid as u32, (rest.0, digits, is_trap_free, can_const_chain));
    }
    if bcd_helpers.is_empty() {
        return false;
    }

    let rom_const_globals: HashMap<u32, Vec<u8>> = program
        .globals
        .iter()
        .enumerate()
        .filter(|(_, g)| g.in_rom && !g.mutable && !g.init.is_empty())
        .map(|(gid, g)| (gid as u32, g.init.clone()))
        .collect();

    let mut any_changed = false;

    for func in &mut program.functions {
        if func.blocks.is_empty() {
            continue;
        }

        // Subpass 1: Elide staging temporary (`__bcd_result`) on trap-free BCD add/sub calls.
        loop {
            let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
            let mut slot_addr_cnt: HashMap<SlotId, usize> = HashMap::new();
            let mut slot_scalar_access: HashSet<SlotId> = HashSet::new();
            let mut val_addr: HashMap<ValueId, BcdAddr> = HashMap::new();
            let mut cast_src: HashMap<ValueId, ValueId> = HashMap::new();
            let mut def_bb: HashMap<ValueId, (usize, usize)> = HashMap::new();

            for (bi, bb) in func.blocks.iter().enumerate() {
                for (ii, inst) in bb.insts.iter().enumerate() {
                    if let Some(d) = inst.dst() {
                        def_bb.insert(d, (bi, ii));
                    }
                    inst.for_each_use(|v| *val_uses.entry(v).or_insert(0) += 1);
                    match inst {
                        IrInst::AddrLocal { dst, slot } => {
                            *slot_addr_cnt.entry(*slot).or_insert(0) += 1;
                            val_addr.insert(
                                *dst,
                                BcdAddr {
                                    base: BcdBase::Local(*slot),
                                    off: 0,
                                },
                            );
                        }
                        IrInst::AddrGlobal { dst, global } => {
                            val_addr.insert(
                                *dst,
                                BcdAddr {
                                    base: BcdBase::Global(*global),
                                    off: 0,
                                },
                            );
                        }
                        IrInst::FieldAddr {
                            dst,
                            base,
                            byte_offset,
                        } => {
                            if let Some(&ba) = val_addr.get(base) {
                                val_addr.insert(
                                    *dst,
                                    BcdAddr {
                                        base: ba.base,
                                        off: ba.off.wrapping_add(*byte_offset),
                                    },
                                );
                            }
                        }
                        IrInst::Cast { dst, val, .. } => {
                            cast_src.insert(*dst, *val);
                            if let Some(&ba) = val_addr.get(val) {
                                val_addr.insert(*dst, ba);
                            }
                        }
                        IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. } => {
                            slot_scalar_access.insert(*slot);
                        }
                        _ => {}
                    }
                }
                match bb.term {
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                        *val_uses.entry(v).or_insert(0) += 1;
                    }
                    _ => {}
                }
            }

            let mut changed_round = false;
            for (bi, bb) in func.blocks.iter_mut().enumerate() {
                let mut plan: Option<(usize, usize, ValueId, u8)> = None;
                for ci in 0..bb.insts.len() {
                    let IrInst::Call {
                        dst: None,
                        func: cid,
                        ref args,
                    } = bb.insts[ci]
                    else {
                        continue;
                    };
                    let Some(&(_, digits, is_trap_free, _)) = bcd_helpers.get(&cid) else {
                        continue;
                    };
                    if !is_trap_free || args.len() < 3 {
                        continue;
                    }
                    let (out_ptr, lhs_ptr, rhs_ptr) = (args[0], args[1], args[2]);
                    let bytes = u16::from(digits.div_ceil(2));
                    if val_uses.get(&out_ptr).copied().unwrap_or(0) != 1 {
                        continue;
                    }
                    let Some(&tmp_addr) = cast_src.get(&out_ptr) else {
                        continue;
                    };
                    let Some(&BcdAddr {
                        base: BcdBase::Local(tmp_slot),
                        off: 0,
                    }) = val_addr.get(&tmp_addr)
                    else {
                        continue;
                    };
                    if (tmp_slot as usize) < func.param_count
                        || slot_scalar_access.contains(&tmp_slot)
                        || slot_addr_cnt.get(&tmp_slot).copied().unwrap_or(0) != 1
                        || val_uses.get(&tmp_addr).copied().unwrap_or(0) != 2
                    {
                        continue;
                    }
                    // Find the following MemCopy { dst_addr: final_dst, src_addr: tmp_addr, len: bytes }.
                    let mut found_mc: Option<(usize, ValueId)> = None;
                    let mut blocked = false;
                    for j in (ci + 1)..bb.insts.len() {
                        match bb.insts[j] {
                            IrInst::MemCopy {
                                dst_addr,
                                src_addr,
                                len,
                            } if src_addr == tmp_addr && len == bytes => {
                                found_mc = Some((j, dst_addr));
                                break;
                            }
                            IrInst::ConstInt { .. }
                            | IrInst::ConstBool { .. }
                            | IrInst::AddrLocal { .. }
                            | IrInst::AddrGlobal { .. }
                            | IrInst::FieldAddr { .. }
                            | IrInst::Cast { .. }
                            | IrInst::LoadLocal { .. } => {}
                            _ => {
                                blocked = true;
                                break;
                            }
                        }
                    }
                    let Some((mc_idx, final_dst)) = found_mc else {
                        continue;
                    };
                    if blocked || final_dst == tmp_addr {
                        continue;
                    }
                    // Ensure `final_dst` is already available before `ci`.
                    if let Some(&(dbi, dii)) = def_bb.get(&final_dst)
                        && dbi == bi
                        && dii > ci
                    {
                        continue;
                    }
                    let lhs_raw = cast_src.get(&lhs_ptr).copied().unwrap_or(lhs_ptr);
                    let rhs_raw = cast_src.get(&rhs_ptr).copied().unwrap_or(rhs_ptr);
                    let safe_against = |op_raw: ValueId| -> bool {
                        if final_dst == op_raw {
                            return true;
                        }
                        matches!(
                            (val_addr.get(&final_dst), val_addr.get(&op_raw)),
                            (Some(&dba), Some(&oba))
                                if bcd_addrs_disjoint_or_identical(dba, oba, bytes)
                        )
                    };
                    if safe_against(lhs_raw) && safe_against(rhs_raw) {
                        plan = Some((ci, mc_idx, final_dst, digits));
                        break;
                    }
                }
                if let Some((ci, mc_idx, final_dst, digits)) = plan {
                    let new_out_ptr = func.next_val;
                    func.next_val += 1;
                    bb.insts.remove(mc_idx);
                    if let IrInst::Call { ref mut args, .. } = bb.insts[ci] {
                        args[0] = new_out_ptr;
                    }
                    bb.insts.insert(
                        ci,
                        IrInst::Cast {
                            dst: new_out_ptr,
                            val: final_dst,
                            from_ty: IrType::Ref {
                                mutable: false,
                                inner: Box::new(IrType::Bcd { digits }),
                            },
                            to_ty: IrType::Int(IntType::U16),
                        },
                    );
                    changed_round = true;
                    any_changed = true;
                }
            }
            if !changed_round {
                break;
            }
        }

        // Subpass 2: Lower small constant updates (`1..=99`) on wrap / trap-free checked
        // BCD add/sub calls into `IrInst::BcdChainConst` and delete dead literal stores.
        loop {
            let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
            let mut slot_addr_cnt: HashMap<SlotId, usize> = HashMap::new();
            let mut val_addr: HashMap<ValueId, BcdAddr> = HashMap::new();
            let mut cast_src: HashMap<ValueId, ValueId> = HashMap::new();
            let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
            for bb in &func.blocks {
                for inst in &bb.insts {
                    inst.for_each_use(|v| *val_uses.entry(v).or_insert(0) += 1);
                    match inst {
                        IrInst::ConstInt { dst, val, .. } => {
                            const_ints.insert(*dst, *val);
                        }
                        IrInst::AddrLocal { dst, slot } => {
                            *slot_addr_cnt.entry(*slot).or_insert(0) += 1;
                            val_addr.insert(
                                *dst,
                                BcdAddr {
                                    base: BcdBase::Local(*slot),
                                    off: 0,
                                },
                            );
                        }
                        IrInst::AddrGlobal { dst, global } => {
                            val_addr.insert(
                                *dst,
                                BcdAddr {
                                    base: BcdBase::Global(*global),
                                    off: 0,
                                },
                            );
                        }
                        IrInst::FieldAddr {
                            dst,
                            base,
                            byte_offset,
                        } => {
                            if let Some(&ba) = val_addr.get(base) {
                                val_addr.insert(
                                    *dst,
                                    BcdAddr {
                                        base: ba.base,
                                        off: ba.off.wrapping_add(*byte_offset),
                                    },
                                );
                            }
                        }
                        IrInst::Cast { dst, val, .. } => {
                            cast_src.insert(*dst, *val);
                            if let Some(&ba) = val_addr.get(val) {
                                val_addr.insert(*dst, ba);
                            }
                        }
                        _ => {}
                    }
                }
                match bb.term {
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                        *val_uses.entry(v).or_insert(0) += 1;
                    }
                    _ => {}
                }
            }

            let mut changed_round = false;
            for bb in &mut func.blocks {
                // Track constant byte stores into single-address local literals within this block.
                let mut local_const_bytes: HashMap<SlotId, HashMap<u16, (u8, usize)>> =
                    HashMap::new();
                let mut local_tainted: HashSet<SlotId> = HashSet::new();
                let mut plan: Option<(usize, IrInst, Vec<usize>)> = None;

                for (ci, inst) in bb.insts.iter().enumerate() {
                    match inst {
                        IrInst::StorePtr {
                            addr,
                            val,
                            ty: IrType::Int(IntType::U8),
                            volatile: false,
                        } => {
                            if let Some(&BcdAddr {
                                base: BcdBase::Local(slot),
                                off,
                            }) = val_addr.get(addr)
                            {
                                if let Some(&c) = const_ints.get(val) {
                                    local_const_bytes
                                        .entry(slot)
                                        .or_default()
                                        .insert(off, ((c & 0xFF) as u8, ci));
                                } else {
                                    local_tainted.insert(slot);
                                }
                            }
                        }
                        IrInst::StorePtr { addr, .. }
                        | IrInst::MemSet { dst_addr: addr, .. }
                        | IrInst::MemFill { dst_addr: addr, .. }
                        | IrInst::MemCopy { dst_addr: addr, .. }
                        | IrInst::BcdFromInt { out: addr, .. }
                        | IrInst::BcdRight { out: addr, .. }
                        | IrInst::BcdChain { out: addr, .. }
                        | IrInst::BcdChainConst { out: addr, .. } => {
                            if let Some(&BcdAddr {
                                base: BcdBase::Local(slot),
                                ..
                            }) = val_addr.get(addr)
                            {
                                local_tainted.insert(slot);
                            }
                        }
                        IrInst::Call {
                            dst: None,
                            func: cid,
                            args,
                        } => {
                            let Some(&(is_sub, digits, _, can_const_chain)) =
                                bcd_helpers.get(cid)
                            else {
                                // Unknown call could write through escaped pointers, though
                                // single-use local literals are not escaped.
                                continue;
                            };
                            if !can_const_chain || args.len() < 3 {
                                continue;
                            }
                            let (out_ptr, lhs_ptr, rhs_ptr) = (args[0], args[1], args[2]);
                            let bytes = usize::from(digits.div_ceil(2));
                            let out_raw = cast_src.get(&out_ptr).copied().unwrap_or(out_ptr);
                            let lhs_raw = cast_src.get(&lhs_ptr).copied().unwrap_or(lhs_ptr);
                            let rhs_raw = cast_src.get(&rhs_ptr).copied().unwrap_or(rhs_ptr);

                            let mut proven_bytes: Option<(Vec<u8>, Option<SlotId>)> = None;
                            if let Some(&BcdAddr {
                                base: BcdBase::Global(gid),
                                off: 0,
                            }) = val_addr.get(&rhs_raw)
                                && let Some(init) = rom_const_globals.get(&gid)
                                && init.len() == bytes
                            {
                                proven_bytes = Some((init.clone(), None));
                            } else if let Some(&BcdAddr {
                                base: BcdBase::Local(lslot),
                                off: 0,
                            }) = val_addr.get(&rhs_raw)
                                && (lslot as usize) >= func.param_count
                                && slot_addr_cnt.get(&lslot).copied().unwrap_or(0) == 1
                                && !local_tainted.contains(&lslot)
                                && let Some(bmap) = local_const_bytes.get(&lslot)
                                && bmap.len() == bytes
                                && (0..bytes).all(|k| bmap.contains_key(&(k as u16)))
                            {
                                let bv: Vec<u8> = (0..bytes).map(|k| bmap[&(k as u16)].0).collect();
                                proven_bytes = Some((bv, Some(lslot)));
                            }

                            let Some((rhs_bytes, dead_lit_slot)) = proven_bytes else {
                                continue;
                            };
                            if rhs_bytes[0] == 0 || !rhs_bytes[1..].iter().all(|&b| b == 0) {
                                continue;
                            }
                            let in_place = out_raw == lhs_raw
                                || (val_addr.get(&out_raw).is_some()
                                    && val_addr.get(&out_raw) == val_addr.get(&lhs_raw));
                            let mut dead_stores = Vec::new();
                            if let Some(lslot) = dead_lit_slot
                                && val_uses.get(&rhs_ptr).copied().unwrap_or(0) == 1
                            {
                                // Only delete literal stores if no other instruction in `func`
                                // reads `lslot` (i.e. `rhs_raw` is only used by its own
                                // FieldAddr/StorePtrs and the single Cast `rhs_ptr`).
                                let bmap = &local_const_bytes[&lslot];
                                let expected_uses = bytes + 1; // 1 StorePtr at off=0 + (bytes-1) FieldAddrs + 1 Cast
                                if val_uses.get(&rhs_raw).copied().unwrap_or(0) == expected_uses {
                                    dead_stores.extend(bmap.values().map(|&(_, si)| si));
                                    dead_stores.sort_unstable();
                                }
                            }
                            plan = Some((
                                ci,
                                IrInst::BcdChainConst {
                                    dst: None,
                                    out: out_ptr,
                                    lhs: lhs_ptr,
                                    imm0: rhs_bytes[0],
                                    digits,
                                    subtract: is_sub,
                                    in_place,
                                },
                                dead_stores,
                            ));
                            break;
                        }
                        _ => {}
                    }
                }
                if let Some((ci, new_inst, dead_stores)) = plan {
                    bb.insts[ci] = new_inst;
                    for si in dead_stores.into_iter().rev() {
                        bb.insts.remove(si);
                    }
                    changed_round = true;
                    any_changed = true;
                }
            }
            if !changed_round {
                break;
            }
        }
    }
    any_changed
}

/// B2a (#97, `OptGoal::Speed` only): correlated-branch jump threading via path
/// duplication. When a small join block `J` (1..=6 non-Phi pure/scalar insts)
/// has a single leading `Phi` whose incoming value from predecessor `P` is a
/// constant that statically determines `J`'s terminating `Branch`, duplicate
/// `J`'s body into a dedicated block `J_dup` ending in `Goto(known_target)` and
/// redirect `P -> J_dup`.
pub fn thread_correlated_branches(func: &mut IrFunction) -> bool {
    let mut any_changed = false;
    for _ in 0..8 {
        let loop_blocks: HashSet<BlockId> = crate::cfg::Cfg::build(func)
            .natural_loops()
            .iter()
            .flat_map(|lp| lp.body.iter().copied())
            .collect();
        let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
        let mut bb_idx_map: HashMap<BlockId, usize> = HashMap::new();
        let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
        let mut external_use: HashSet<ValueId> = HashSet::new();

        for (bi, bb) in func.blocks.iter().enumerate() {
            bb_idx_map.insert(bb.id, bi);
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    def_block.insert(d, bb.id);
                }
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        const_vals.insert(*dst, *val);
                    }
                    IrInst::ConstBool { dst, val } => {
                        const_vals.insert(*dst, i64::from(*val));
                    }
                    _ => {}
                }
            }
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                inst.for_each_use(|v| {
                    if def_block.get(&v).copied() != Some(bb.id) {
                        external_use.insert(v);
                    }
                });
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    if def_block.get(&v).copied() != Some(bb.id) {
                        external_use.insert(v);
                    }
                }
                _ => {}
            }
        }

        let mut plan: Option<(usize, BlockId, ValueId, IrType, i64, BlockId)> = None;
        for (ji, jbb) in func.blocks.iter().enumerate() {
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = jbb.term
            else {
                continue;
            };
            if then_bb == else_bb
                || jbb.insts.len() < 2
                || jbb.insts.len() > 7
                || loop_blocks.contains(&jbb.id)
            {
                continue;
            }
            // Require exactly 1 leading Phi and 1..=6 non-Phi instructions.
            let IrInst::Phi {
                dst: phi_dst,
                ty: phi_ty,
                incoming,
            } = &jbb.insts[0]
            else {
                continue;
            };
            if incoming.len() < 2 {
                continue;
            }
            let body = &jbb.insts[1..];
            if body.iter().any(|i| {
                matches!(
                    i,
                    IrInst::Phi { .. }
                        | IrInst::Call { .. }
                        | IrInst::CallIndirect { .. }
                        | IrInst::ExternCall { .. }
                        | IrInst::InlineAsm { .. }
                        | IrInst::StateTransition { .. }
                        | IrInst::StateDispatch { .. }
                        | IrInst::MemCopy { .. }
                        | IrInst::MemSet { .. }
                        | IrInst::BcdCompare { .. }
                        | IrInst::BcdRight { .. }
                        | IrInst::BcdChain { .. }
                        | IrInst::BcdChainConst { .. }
                        | IrInst::BcdFromInt { .. }
                )
            }) {
                continue;
            }
            // No value defined inside `J` may escape `J`.
            if jbb
                .insts
                .iter()
                .filter_map(IrInst::dst)
                .any(|d| external_use.contains(&d))
            {
                continue;
            }

            // Check if `cond` is directly `phi_dst` or a comparison of `phi_dst` against a constant.
            let eval_cond = |pv: i64| -> Option<bool> {
                if cond == *phi_dst {
                    return Some(pv != 0);
                }
                let cmp_inst = body.iter().find(|i| i.dst() == Some(cond))?;
                let IrInst::BinOp {
                    op, lhs, rhs, ..
                } = cmp_inst
                else {
                    return None;
                };
                let (l, r) = if *lhs == *phi_dst {
                    (pv, *const_vals.get(rhs)?)
                } else if *rhs == *phi_dst {
                    (*const_vals.get(lhs)?, pv)
                } else {
                    return None;
                };
                match op {
                    IrBinOp::Eq => Some(l == r),
                    IrBinOp::Ne => Some(l != r),
                    IrBinOp::Lt => Some(l < r),
                    IrBinOp::Le => Some(l <= r),
                    IrBinOp::Gt => Some(l > r),
                    IrBinOp::Ge => Some(l >= r),
                    _ => None,
                }
            };

            for &(pred_id, inc_v) in incoming {
                if pred_id == jbb.id {
                    continue;
                }
                if let Some(&cv) = const_vals.get(&inc_v)
                    && let Some(branch_taken) = eval_cond(cv)
                {
                    let target = if branch_taken { then_bb } else { else_bb };
                    // Ensure `target` has no Phi referencing `jbb.id` whose incoming value
                    // wouldn't trivially duplicate, or handle updating it cleanly.
                    plan = Some((ji, pred_id, *phi_dst, phi_ty.clone(), cv, target));
                    break;
                }
            }
            if plan.is_some() {
                break;
            }
        }

        let Some((ji, pred_id, phi_dst, phi_ty, const_val, target_bb)) = plan else {
            break;
        };
        let Some(&pi) = bb_idx_map.get(&pred_id) else {
            break;
        };
        let j_id = func.blocks[ji].id;
        let dup_id = func.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;

        // Build `J_dup` with fresh ValueIds and `phi_dst` replaced by `const_val`.
        let mut vmap: HashMap<ValueId, ValueId> = HashMap::new();
        let const_v = func.next_val;
        func.next_val += 1;
        vmap.insert(phi_dst, const_v);

        let mut dup_insts = Vec::with_capacity(func.blocks[ji].insts.len());
        dup_insts.push(if phi_ty == IrType::Bool {
            IrInst::ConstBool {
                dst: const_v,
                val: const_val != 0,
            }
        } else {
            IrInst::ConstInt {
                dst: const_v,
                ty: phi_ty,
                val: const_val,
            }
        });
        let orig_body = func.blocks[ji].insts[1..].to_vec();
        for mut inst in orig_body {
            inst.for_each_use_mut(|v| {
                if let Some(&nv) = vmap.get(v) {
                    *v = nv;
                }
            });
            if let Some(d_ref) = inst.dst_mut() {
                let old_d = *d_ref;
                let new_d = func.next_val;
                func.next_val += 1;
                vmap.insert(old_d, new_d);
                *d_ref = new_d;
            }
            dup_insts.push(inst);
        }

        // Redirect `pred_id`'s edge `j_id -> dup_id`.
        match &mut func.blocks[pi].term {
            Terminator::Goto(t) if *t == j_id => *t = dup_id,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if *then_bb == j_id {
                    *then_bb = dup_id;
                }
                if *else_bb == j_id {
                    *else_bb = dup_id;
                }
            }
            _ => break,
        }

        // Remove `pred_id` from `J`'s Phi incoming list.
        if let IrInst::Phi { incoming, .. } = &mut func.blocks[ji].insts[0] {
            incoming.retain(|&(bid, _)| bid != pred_id);
        }

        // If `target_bb` has any Phi referencing `j_id`, add `(dup_id, same_val)` (all values are defined outside `J`).
        if let Some(&ti) = bb_idx_map.get(&target_bb) {
            for inst in &mut func.blocks[ti].insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    if let Some(&(_, v)) = incoming.iter().find(|&&(bid, _)| bid == j_id) {
                        incoming.push((dup_id, v));
                    }
                } else {
                    break;
                }
            }
        }

        func.blocks.push(BasicBlock {
            id: dup_id,
            insts: dup_insts,
            term: Terminator::Goto(target_bb),
        });
        any_changed = true;
    }
    any_changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mir_opt_folds_constants_forwards_locals_and_simplifies_cfg() {
        let mut prog = IrProgram::default();
        prog.functions.push(IrFunction {
            id: 0,
            name: "f".into(),
            param_count: 0,
            is_pub: true,
            inline_hint: Default::default(),
            locals: vec![LocalSlot {
                id: 0,
                name: "x".into(),
                ty: IrType::Int(IntType::U8),
                mutable: true,
            }],
            ret_ty: IrType::Int(IntType::U8),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: std::collections::HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: IrType::Int(IntType::U8),
                            val: 3,
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: IrType::Int(IntType::U8),
                            val: 4,
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Int(IntType::U8),
                            lhs: 0,
                            rhs: 1,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 2,
                            ty: IrType::Int(IntType::U8),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![],
                    term: Terminator::Goto(2),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::LoadLocal {
                        dst: 3,
                        slot: 0,
                        ty: IrType::Int(IntType::U8),
                    }],
                    term: Terminator::Return(Some(3)),
                },
            ],
            next_val: 4,
        });

        optimize_program(&mut prog);
        let f = &prog.functions[0];
        assert_eq!(f.blocks.len(), 1, "CFG should merge into 1 block");
        assert_eq!(f.blocks[0].insts.len(), 1, "only folded ConstInt(7) remains");
        assert!(matches!(
            f.blocks[0].insts[0],
            IrInst::ConstInt { val: 7, .. }
        ));
    }

    #[test]
    fn mir_opt_forwards_tail_returns_and_drops_dead_stores_before_return() {
        let mut prog = IrProgram::default();
        prog.functions.push(IrFunction {
            id: 0,
            name: "g".into(),
            param_count: 1,
            is_pub: true,
            inline_hint: Default::default(),
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "cond".into(),
                    ty: IrType::Bool,
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "ret_tmp".into(),
                    ty: IrType::Int(IntType::U8),
                    mutable: true,
                },
                LocalSlot {
                    id: 2,
                    name: "dead_local".into(),
                    ty: IrType::Int(IntType::U8),
                    mutable: true,
                },
            ],
            ret_ty: IrType::Int(IntType::U8),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: std::collections::HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: IrType::Bool,
                    }],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 1,
                            ty: IrType::Int(IntType::U8),
                            val: 10,
                        },
                        IrInst::StoreLocal {
                            slot: 2,
                            val: 1,
                            ty: IrType::Int(IntType::U8),
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 1,
                            ty: IrType::Int(IntType::U8),
                        },
                    ],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 2,
                            ty: IrType::Int(IntType::U8),
                            val: 20,
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 2,
                            ty: IrType::Int(IntType::U8),
                        },
                    ],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::LoadLocal {
                        dst: 3,
                        slot: 1,
                        ty: IrType::Int(IntType::U8),
                    }],
                    term: Terminator::Return(Some(3)),
                },
            ],
            next_val: 4,
        });

        optimize_program(&mut prog);
        let f = &prog.functions[0];
        assert_eq!(f.blocks.len(), 3, "unreachable tail return block should be removed");
        assert!(f.blocks.iter().all(|b| b.id != 3));
        for bi in [1usize, 2usize] {
            assert!(matches!(f.blocks[bi].term, Terminator::Return(Some(_))));
            assert!(
                f.blocks[bi]
                    .insts
                    .iter()
                    .all(|i| !matches!(i, IrInst::StoreLocal { .. })),
                "all dead StoreLocals should be removed"
            );
        }
    }

    #[test]
    fn canonicalizes_const_lhs_binops_and_preserves_non_commutative() {
        let u8t = IrType::Int(IntType::U8);
        let mut prog = IrProgram::default();
        prog.functions.push(IrFunction {
            id: 0,
            name: "canon".into(),
            is_pub: false,
            inline_hint: Default::default(),
            param_count: 1,
            locals: vec![LocalSlot {
                id: 0,
                name: "x".into(),
                ty: u8t.clone(),
                mutable: false,
            }],
            ret_ty: IrType::Bool,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: std::collections::HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u8t.clone(),
                        val: 0x30,
                    },
                    IrInst::ConstInt {
                        dst: 2,
                        ty: u8t.clone(),
                        val: 5,
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 1,
                        rhs: 0,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Sub,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 1,
                        rhs: 3,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 5,
                        op: IrBinOp::Lt,
                        mode: ArithMode::Wrapping,
                        ty: u8t,
                        lhs: 2,
                        rhs: 4,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(5)),
            }],
            next_val: 6,
        });

        optimize_program(&mut prog);
        let insts = &prog.functions[0].blocks[0].insts;
        // 0x30 + x -> x + 0x30
        assert!(matches!(
            insts[3],
            IrInst::BinOp {
                op: IrBinOp::Add,
                lhs: 0,
                rhs: 1,
                ..
            }
        ));
        // Non-commutative `0x30 - ...` must NOT be swapped
        assert!(matches!(
            insts[4],
            IrInst::BinOp {
                op: IrBinOp::Sub,
                lhs: 1,
                rhs: 3,
                ..
            }
        ));
        // `5 < y` -> `y > 5`
        assert!(matches!(
            insts[5],
            IrInst::BinOp {
                op: IrBinOp::Gt,
                lhs: 4,
                rhs: 2,
                ..
            }
        ));
    }

    #[test]
    fn strength_reduces_unsigned_pow2_mul_div_rem() {
        let u16t = IrType::Int(IntType::U16);
        let mut prog = IrProgram::default();
        prog.functions.push(IrFunction {
            id: 0,
            name: "sr".into(),
            is_pub: false,
            inline_hint: Default::default(),
            param_count: 1,
            locals: vec![LocalSlot {
                id: 0,
                name: "x".into(),
                ty: u16t.clone(),
                mutable: false,
            }],
            ret_ty: u16t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: std::collections::HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u16t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u16t.clone(),
                        val: 8,
                    },
                    IrInst::ConstInt {
                        dst: 2,
                        ty: u16t.clone(),
                        val: 4,
                    },
                    IrInst::ConstInt {
                        dst: 3,
                        ty: u16t.clone(),
                        val: 16,
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Mul,
                        mode: ArithMode::Wrapping,
                        ty: u16t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 5,
                        op: IrBinOp::Div,
                        mode: ArithMode::Checked,
                        ty: u16t.clone(),
                        lhs: 4,
                        rhs: 2,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Rem,
                        mode: ArithMode::Checked,
                        ty: u16t,
                        lhs: 5,
                        rhs: 3,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(6)),
            }],
            next_val: 7,
        });

        optimize_program(&mut prog);
        let insts = &prog.functions[0].blocks[0].insts;
        assert!(insts.iter().any(|i| matches!(i, IrInst::BinOp { op: IrBinOp::Shl, .. })));
        assert!(insts.iter().any(|i| matches!(i, IrInst::BinOp { op: IrBinOp::Shr, .. })));
        assert!(insts.iter().any(|i| matches!(i, IrInst::BinOp { op: IrBinOp::BitAnd, .. })));
        assert!(!insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                op: IrBinOp::Mul | IrBinOp::Div | IrBinOp::Rem,
                ..
            }
        )));
    }

    #[test]
    fn inverts_not_cmp_and_branch_not_and_global_local_dse() {
        let u8t = IrType::Int(IntType::U8);
        let mut prog = IrProgram::default();
        prog.functions.push(IrFunction {
            id: 0,
            name: "inv_and_dse".into(),
            is_pub: false,
            inline_hint: Default::default(),
            param_count: 2,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "a".into(),
                    ty: u8t.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "b".into(),
                    ty: u8t.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 2,
                    name: "dead_cross".into(),
                    ty: u8t.clone(),
                    mutable: true,
                },
            ],
            ret_ty: u8t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: std::collections::HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 1,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 2,
                            ty: u8t.clone(),
                            val: 99,
                        },
                        // Written here, overwritten in bb1 and never read in bb2 -> dead!
                        IrInst::StoreLocal {
                            slot: 2,
                            val: 2,
                            ty: u8t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 3,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Checked,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 1,
                            site_id: 0,
                        },
                        IrInst::UnOp {
                            dst: 4,
                            op: IrUnOp::Not,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Bool,
                            val: 3,
                            site_id: 0,
                        },
                        IrInst::UnOp {
                            dst: 5,
                            op: IrUnOp::Not,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Bool,
                            val: 4,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 5,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::StoreLocal {
                            slot: 2,
                            val: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 6,
                            slot: 2,
                            ty: u8t,
                        },
                    ],
                    term: Terminator::Return(Some(6)),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Return(Some(1)),
                },
            ],
            next_val: 7,
        });

        optimize_program(&mut prog);
        let f = &prog.functions[0];
        // No UnOp::Not should survive, and no StoreLocal to dead_cross should survive.
        for bb in &f.blocks {
            assert!(!bb.insts.iter().any(|i| matches!(i, IrInst::UnOp { op: IrUnOp::Not, .. })));
            assert!(!bb.insts.iter().any(|i| matches!(i, IrInst::StoreLocal { slot: 2, .. })));
        }
    }

    #[test]
    fn forwards_global_memory_loads_and_preserves_const_mmio() {
        let u8t = IrType::Int(IntType::U8);
        let mut prog = IrProgram::default();
        prog.globals.push(IrGlobal {
            name: "G".into(),
            ty: u8t.clone(),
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
            init: vec![],
        });
        prog.functions.push(IrFunction {
            id: 0,
            name: "mem_fwd".into(),
            is_pub: true,
            inline_hint: Default::default(),
            param_count: 0,
            locals: vec![],
            ret_ty: u8t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: std::collections::HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::AddrGlobal { dst: 0, global: 0 },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u8t.clone(),
                        val: 42,
                    },
                    IrInst::StorePtr {
                        addr: 0,
                        val: 1,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::LoadPtr {
                        dst: 2,
                        addr: 0,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    // Raw ConstInt MMIO read MUST NOT be forwarded or eliminated!
                    IrInst::ConstInt {
                        dst: 3,
                        ty: IrType::Int(IntType::U16),
                        val: 0xF3C8,
                    },
                    IrInst::LoadPtr {
                        dst: 4,
                        addr: 3,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::LoadPtr {
                        dst: 5,
                        addr: 3,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    // Unused volatile global load must NOT be forwarded or dropped by DCE!
                    IrInst::LoadPtr {
                        dst: 8,
                        addr: 0,
                        ty: u8t.clone(),
                        volatile: true,
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 4,
                        rhs: 5,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 7,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t,
                        lhs: 2,
                        rhs: 6,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(7)),
            }],
            next_val: 9,
        });

        optimize_program(&mut prog);
        let insts = &prog.functions[0].blocks[0].insts;
        // Global non-volatile LoadPtr (dst 2) must be forwarded to 42 and removed;
        // the two MMIO loads + 1 unused volatile LoadPtr must remain.
        let load_ptrs: Vec<_> = insts
            .iter()
            .filter(|i| matches!(i, IrInst::LoadPtr { .. }))
            .collect();
        assert_eq!(
            load_ptrs.len(),
            3,
            "the 2 raw MMIO LoadPtrs and 1 unused volatile LoadPtr must remain"
        );
    }

    #[test]
    fn optimize_program_runs_ssa_sccp_gvn_and_rematerializes_params() {
        let u8t = IrType::Int(IntType::U8);
        let mut prog = IrProgram::default();
        prog.functions.push(IrFunction {
            id: 0,
            name: "ssa_opt".into(),
            is_pub: false,
            inline_hint: Default::default(),
            param_count: 1,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "p".into(),
                    ty: u8t.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "flag".into(),
                    ty: u8t.clone(),
                    mutable: true,
                },
            ],
            ret_ty: u8t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: std::collections::HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: u8t.clone(),
                            val: 5,
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: u8t.clone(),
                            val: 3,
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Checked,
                            ty: u8t.clone(),
                            lhs: 1,
                            rhs: 0,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 2,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 3,
                            ty: u8t.clone(),
                            val: 10,
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 3,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 4,
                            ty: u8t.clone(),
                            val: 20,
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 4,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 5,
                            slot: 1,
                            ty: u8t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 6,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 7,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t,
                            lhs: 5,
                            rhs: 6,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Return(Some(7)),
                },
            ],
            next_val: 8,
        });

        optimize_program(&mut prog);
        crate::verify::verify_program(&prog).expect("optimized program must verify");
        let f = &prog.functions[0];
        assert_eq!(f.blocks.len(), 1);
        assert!(f.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::ConstInt { val: 10, .. })));
    }

    #[test]
    fn opt_config_mcs51_preserves_u8_pow2_mul_div_and_skips_u8_osr() {
        let u8t = IrType::Int(IntType::U8);
        let u16t = IrType::Int(IntType::U16);
        let mut prog = IrProgram {
            target: Some(TargetDef {
                name: "ch559".into(),
                arch: "mcs51".into(),
                spaces: Vec::new(),
                stacks: Vec::new(),
                bank_groups: Vec::new(),
                interrupt_controllers: Vec::new(),
                overlay_slots: Vec::new(),
                on_swap_fn: None,
                reserved_regs: Vec::new(),
                allow_regs: Vec::new(),
            }),
            ..IrProgram::default()
        };
        prog.functions.push(IrFunction {
            id: 0,
            name: "u8_math".into(),
            is_pub: true,
            inline_hint: Default::default(),
            param_count: 2,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "x8".into(),
                    ty: u8t.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "x16".into(),
                    ty: u16t.clone(),
                    mutable: false,
                },
            ],
            ret_ty: u16t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: std::collections::HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u8t.clone(),
                        val: 8,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Mul,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Div,
                        mode: ArithMode::Checked,
                        ty: u8t.clone(),
                        lhs: 2,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Rem,
                        mode: ArithMode::Checked,
                        ty: u8t.clone(),
                        lhs: 3,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::LoadLocal {
                        dst: 5,
                        slot: 1,
                        ty: u16t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 6,
                        ty: u16t.clone(),
                        val: 8,
                    },
                    IrInst::BinOp {
                        dst: 7,
                        op: IrBinOp::Mul,
                        mode: ArithMode::Wrapping,
                        ty: u16t.clone(),
                        lhs: 5,
                        rhs: 6,
                        site_id: 0,
                    },
                    IrInst::Cast {
                        dst: 8,
                        from_ty: u8t.clone(),
                        to_ty: u16t.clone(),
                        val: 4,
                    },
                    IrInst::BinOp {
                        dst: 9,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u16t.clone(),
                        lhs: 7,
                        rhs: 8,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(9)),
            }],
            next_val: 10,
        });

        optimize_program(&mut prog);
        let insts = &prog.functions[0].blocks[0].insts;
        assert!(insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                op: IrBinOp::Mul,
                ty: IrType::Int(IntType::U8),
                ..
            }
        )));
        assert!(insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                op: IrBinOp::Div,
                ty: IrType::Int(IntType::U8),
                ..
            }
        )));
        assert!(insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                op: IrBinOp::BitAnd,
                ty: IrType::Int(IntType::U8),
                ..
            }
        )));
        assert!(insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                op: IrBinOp::Shl,
                ty: IrType::Int(IntType::U16),
                ..
            }
        )));

        // Also test OSR u8 gating directly via osr_with_config vs osr
        let mut loop_fn = IrFunction {
            id: 1,
            name: "u8_loop".into(),
            is_pub: false,
            inline_hint: Default::default(),
            param_count: 1,
            locals: vec![LocalSlot {
                id: 0,
                name: "n".into(),
                ty: u8t.clone(),
                mutable: false,
            }],
            ret_ty: u8t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: std::collections::HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: u8t.clone(),
                            val: 0,
                        },
                        IrInst::ConstInt {
                            dst: 2,
                            ty: u8t.clone(),
                            val: 1,
                        },
                        IrInst::ConstInt {
                            dst: 3,
                            ty: u8t.clone(),
                            val: 3,
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::Phi {
                            dst: 4,
                            ty: u8t.clone(),
                            incoming: vec![(0, 1), (1, 7)],
                        },
                        IrInst::Phi {
                            dst: 5,
                            ty: u8t.clone(),
                            incoming: vec![(0, 1), (1, 8)],
                        },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::Mul,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 4,
                            rhs: 3,
                            site_id: 0,
                        },
                        IrInst::BinOp {
                            dst: 8,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 5,
                            rhs: 6,
                            site_id: 0,
                        },
                        IrInst::BinOp {
                            dst: 7,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 4,
                            rhs: 2,
                            site_id: 0,
                        },
                        IrInst::BinOp {
                            dst: 9,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 7,
                            rhs: 0,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 9,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Return(Some(8)),
                },
            ],
            next_val: 10,
        };
        let mut loop_mcs = loop_fn.clone();
        assert!(!crate::osr::osr_with_config(&mut loop_mcs, false));
        assert!(crate::osr::osr(&mut loop_fn));
    }

    #[test]
    fn narrows_16bit_bitwise_and_wrapping_arith_before_u8_cast() {
        let u8t = IrType::Int(IntType::U8);
        let u16t = IrType::Int(IntType::U16);
        let mut func = IrFunction {
            id: 0,
            name: "hi_nibble".into(),
            is_pub: true,
            inline_hint: Default::default(),
            param_count: 1,
            locals: vec![LocalSlot {
                id: 0,
                name: "tp".into(),
                ty: u16t.clone(),
                mutable: false,
            }],
            ret_ty: u8t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: std::collections::HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u16t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u16t.clone(),
                        val: 8,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Shr,
                        mode: ArithMode::Wrapping,
                        ty: u16t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::ConstInt {
                        dst: 3,
                        ty: u16t.clone(),
                        val: 0x0F,
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::BitAnd,
                        mode: ArithMode::Wrapping,
                        ty: u16t.clone(),
                        lhs: 2,
                        rhs: 3,
                        site_id: 0,
                    },
                    IrInst::Cast {
                        dst: 5,
                        val: 4,
                        from_ty: u16t,
                        to_ty: u8t.clone(),
                    },
                ],
                term: Terminator::Return(Some(5)),
            }],
            next_val: 6,
        };
        optimize_function(&mut func);
        assert!(
            func.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::BinOp { op: IrBinOp::BitAnd, ty: IrType::Int(IntType::U8), .. })),
            "BitAnd before u8 cast must narrow to 8-bit BitAnd: {:?}",
            func.blocks[0].insts
        );
    }

    #[test]
    fn eliminates_unreachable_private_functions_even_when_uninlined() {
        let u8t = IrType::Int(IntType::U8);
        let mk_fn = |id: u32, name: &str, is_pub: bool, blocks: Vec<BasicBlock>, next_val: u32| IrFunction {
            id,
            name: name.into(),
            is_pub,
            inline_hint: Default::default(),
            param_count: 0,
            locals: vec![],
            ret_ty: u8t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks,
            next_val,
        };
        let dead_leaf = mk_fn(
            0,
            "dead_leaf",
            false,
            vec![BasicBlock {
                id: 0,
                insts: vec![IrInst::ConstInt {
                    dst: 0,
                    ty: u8t.clone(),
                    val: 7,
                }],
                term: Terminator::Return(Some(0)),
            }],
            1,
        );
        let dead_caller = mk_fn(
            1,
            "dead_caller",
            false,
            vec![BasicBlock {
                id: 0,
                insts: vec![IrInst::Call {
                    dst: Some(0),
                    func: 0,
                    args: vec![],
                }],
                term: Terminator::Return(Some(0)),
            }],
            1,
        );
        let kept_helper = mk_fn(
            2,
            "kept_helper",
            false,
            vec![BasicBlock {
                id: 0,
                insts: vec![IrInst::ConstInt {
                    dst: 0,
                    ty: u8t.clone(),
                    val: 42,
                }],
                term: Terminator::Return(Some(0)),
            }],
            1,
        );
        let main_fn = mk_fn(
            3,
            "main",
            true,
            vec![BasicBlock {
                id: 0,
                insts: vec![IrInst::Call {
                    dst: Some(0),
                    func: 2,
                    args: vec![],
                }],
                term: Terminator::Return(Some(0)),
            }],
            1,
        );
        let mut prog = IrProgram {
            functions: vec![dead_leaf, dead_caller, kept_helper, main_fn],
            ..Default::default()
        };
        assert!(eliminate_unreachable_functions(&mut prog));
        assert!(prog.functions[0].blocks.is_empty());
        assert!(prog.functions[1].blocks.is_empty());
        assert!(!prog.functions[2].blocks.is_empty());
        assert!(!prog.functions[3].blocks.is_empty());
    }

    #[test]
    fn eliminates_test_roots_and_test_only_helpers_in_nontest_builds() {
        let u8t = IrType::Int(IntType::U8);
        let mk_fn =
            |id: u32, name: &str, is_pub: bool, is_test: bool, blocks: Vec<BasicBlock>| IrFunction {
                id,
                name: name.into(),
                is_pub,
                inline_hint: Default::default(),
                param_count: 0,
                locals: vec![],
                ret_ty: u8t.clone(),
                is_test,
                expected_panic: None,
                is_reentrant: false,
                interrupt_source: None,
                isr_using: None,
                requires_banks: vec![],
                requires_di: false,
                overlay_state: None,
                owner_state: None,
                mock_target: None,
                export_name: None,
                cycle_budget: None,
                loop_bounds: HashMap::new(),
                blocks,
                next_val: 1,
            };
        let test_helper = mk_fn(
            0,
            "test_helper",
            false,
            false,
            vec![BasicBlock {
                id: 0,
                insts: vec![IrInst::ConstInt {
                    dst: 0,
                    ty: u8t.clone(),
                    val: 9,
                }],
                term: Terminator::Return(Some(0)),
            }],
        );
        let test_fn = mk_fn(
            1,
            "my_unit_test",
            false,
            true,
            vec![BasicBlock {
                id: 0,
                insts: vec![IrInst::Call {
                    dst: Some(0),
                    func: 0,
                    args: vec![],
                }],
                term: Terminator::Return(Some(0)),
            }],
        );
        let main_fn = mk_fn(
            2,
            "main",
            true,
            false,
            vec![BasicBlock {
                id: 0,
                insts: vec![IrInst::ConstInt {
                    dst: 0,
                    ty: u8t.clone(),
                    val: 0,
                }],
                term: Terminator::Return(Some(0)),
            }],
        );
        let base_prog = IrProgram {
            functions: vec![test_helper, test_fn, main_fn],
            ..Default::default()
        };

        let mut test_prog = base_prog.clone();
        assert!(!eliminate_unreachable_functions_with_options(
            &mut test_prog,
            true
        ));
        assert!(!test_prog.functions[0].blocks.is_empty());
        assert!(!test_prog.functions[1].blocks.is_empty());

        let mut prod_prog = base_prog;
        assert!(eliminate_unreachable_functions(&mut prod_prog));
        assert!(prod_prog.functions[0].blocks.is_empty());
        assert!(prod_prog.functions[1].blocks.is_empty());
        assert!(!prod_prog.functions[2].blocks.is_empty());
    }

    #[test]
    fn whole_program_bin_dce_eliminates_unused_pub_fn_and_globals_and_remaps() {
        let u8t = IrType::Int(IntType::U8);
        let mk_fn = |id: u32, name: &str, blocks: Vec<BasicBlock>, next_val: u32| IrFunction {
            id,
            name: name.into(),
            is_pub: true,
            inline_hint: Default::default(),
            param_count: 0,
            locals: vec![],
            ret_ty: u8t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks,
            next_val,
        };
        let dead_pub = mk_fn(
            0,
            "demo_unused_pub",
            vec![BasicBlock {
                id: 0,
                insts: vec![IrInst::ConstInt {
                    dst: 0,
                    ty: u8t.clone(),
                    val: 1,
                }],
                term: Terminator::Return(Some(0)),
            }],
            1,
        );
        let ext_pub = mk_fn(
            1,
            "called_from_asm",
            vec![BasicBlock {
                id: 0,
                insts: vec![IrInst::ConstInt {
                    dst: 0,
                    ty: u8t.clone(),
                    val: 2,
                }],
                term: Terminator::Return(Some(0)),
            }],
            1,
        );
        let main_fn = mk_fn(
            2,
            "main",
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::AddrGlobal { dst: 0, global: 1 },
                    IrInst::LoadPtr {
                        dst: 1,
                        addr: 0,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                ],
                term: Terminator::Return(Some(1)),
            }],
            2,
        );
        let mut prog = IrProgram {
            functions: vec![dead_pub, ext_pub, main_fn],
            globals: vec![
                IrGlobal {
                    name: "DEMO_TABLE".to_string(),
                    ty: IrType::Array {
                        elem: Box::new(u8t.clone()),
                        len: 64,
                    },
                    is_pub: false,
                    mutable: false,
                    in_rom: true,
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
                    init: vec![0xAA; 64],
                },
                IrGlobal {
                    name: "LIVE_VAL".to_string(),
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
                    init: vec![7],
                },
            ],
            ..Default::default()
        };
        let mut ext_syms = HashSet::new();
        ext_syms.insert("_called_from_asm".to_string());
        let elim = eliminate_dead_whole_program_bin(&mut prog, &ext_syms, Some("_"));

        // `demo_unused_pub` and `DEMO_TABLE` eliminated; `called_from_asm` & `LIVE_VAL` kept!
        assert!(prog.functions[0].blocks.is_empty());
        assert!(!prog.functions[1].blocks.is_empty());
        assert!(!prog.functions[2].blocks.is_empty());
        assert_eq!(prog.globals.len(), 1);
        assert_eq!(prog.globals[0].name, "LIVE_VAL");
        // Verify AddrGlobal in main was remapped from 1 -> 0!
        assert!(matches!(
            prog.functions[2].blocks[0].insts[0],
            IrInst::AddrGlobal { global: 0, .. }
        ));
        assert!(elim.iter().any(|e| e.kind == "function" && e.name == "demo_unused_pub"));
        assert!(elim.iter().any(|e| e.kind == "const" && e.name == "DEMO_TABLE" && e.est_bytes == 64));
    }

    #[test]
    fn threads_bool_phi_directly_into_predecessor_branches() {
        let u8t = IrType::Int(IntType::U8);
        let mut func = IrFunction {
            id: 0,
            name: "phi_br".into(),
            is_pub: false,
            inline_hint: Default::default(),
            param_count: 2,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "a".into(),
                    ty: u8t.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "b".into(),
                    ty: u8t.clone(),
                    mutable: false,
                },
            ],
            ret_ty: u8t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: u8t.clone(),
                            val: 0,
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Ne,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 1,
                            site_id: 1,
                        },
                        IrInst::ConstBool {
                            dst: 3,
                            val: false,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 2,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 4,
                            slot: 1,
                            ty: u8t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 5,
                            op: IrBinOp::Ne,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 4,
                            rhs: 1,
                            site_id: 2,
                        },
                    ],
                    term: Terminator::Goto(2),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::Phi {
                        dst: 6,
                        ty: IrType::Bool,
                        incoming: vec![(0, 3), (1, 5)],
                    }],
                    term: Terminator::Branch {
                        cond: 6,
                        then_bb: 3,
                        else_bb: 4,
                    },
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::ConstInt {
                        dst: 7,
                        ty: u8t.clone(),
                        val: 1,
                    }],
                    term: Terminator::Return(Some(7)),
                },
                BasicBlock {
                    id: 4,
                    insts: vec![IrInst::ConstInt {
                        dst: 8,
                        ty: u8t.clone(),
                        val: 0,
                    }],
                    term: Terminator::Return(Some(8)),
                },
            ],
            next_val: 9,
        };
        assert!(thread_phi_branches(&mut func));
        assert!(matches!(
            func.blocks[0].term,
            Terminator::Branch {
                cond: 2,
                then_bb: 1,
                else_bb: 4,
            }
        ));
        assert!(matches!(
            func.blocks[1].term,
            Terminator::Branch {
                cond: 5,
                then_bb: 3,
                else_bb: 4,
            }
        ));
        assert!(matches!(func.blocks[2].term, Terminator::Unreachable));
    }

    #[test]
    fn packs_multiple_bool_flag_locals_into_one_byte() {
        let mut func = IrFunction {
            id: 0,
            name: "flags".into(),
            is_pub: false,
            inline_hint: Default::default(),
            param_count: 0,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "f0".into(),
                    ty: IrType::Bool,
                    mutable: true,
                },
                LocalSlot {
                    id: 1,
                    name: "f1".into(),
                    ty: IrType::Bool,
                    mutable: true,
                },
            ],
            ret_ty: IrType::Bool,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstBool { dst: 0, val: true },
                    IrInst::ConstBool { dst: 1, val: false },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 0,
                        ty: IrType::Bool,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 1,
                        ty: IrType::Bool,
                    },
                    IrInst::LoadLocal {
                        dst: 2,
                        slot: 0,
                        ty: IrType::Bool,
                    },
                    IrInst::LoadLocal {
                        dst: 3,
                        slot: 1,
                        ty: IrType::Bool,
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::BitXor,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Bool,
                        lhs: 2,
                        rhs: 3,
                        site_id: 1,
                    },
                ],
                term: Terminator::Return(Some(4)),
            }],
            next_val: 5,
        };
        assert!(pack_bool_locals(&mut func));
        assert!(func
            .locals
            .iter()
            .any(|l| l.name == "__aun_bool_pack_0" && l.ty == IrType::Int(IntType::U8)));
        assert!(!func.blocks[0].insts.iter().any(|i| matches!(
            i,
            IrInst::LoadLocal { slot: 0 | 1, .. } | IrInst::StoreLocal { slot: 0 | 1, .. }
        )));
    }

    #[test]
    fn does_not_pack_disjoint_if_else_bool_locals_issue138() {
        let mut func = IrFunction {
            id: 0,
            name: "collect_capsule_shape".into(),
            is_pub: false,
            inline_hint: Default::default(),
            param_count: 1,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "cond".into(),
                    ty: IrType::Bool,
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "applied".into(),
                    ty: IrType::Bool,
                    mutable: true,
                },
                LocalSlot {
                    id: 2,
                    name: "done".into(),
                    ty: IrType::Bool,
                    mutable: true,
                },
            ],
            ret_ty: IrType::Bool,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: Default::default(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: IrType::Bool,
                    }],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::ConstBool { dst: 1, val: true },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 1,
                            ty: IrType::Bool,
                        },
                        IrInst::LoadLocal {
                            dst: 2,
                            slot: 1,
                            ty: IrType::Bool,
                        },
                    ],
                    term: Terminator::Return(Some(2)),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::ConstBool { dst: 3, val: false },
                        IrInst::StoreLocal {
                            slot: 2,
                            val: 3,
                            ty: IrType::Bool,
                        },
                        IrInst::LoadLocal {
                            dst: 4,
                            slot: 2,
                            ty: IrType::Bool,
                        },
                    ],
                    term: Terminator::Return(Some(4)),
                },
            ],
            next_val: 5,
        };
        assert!(
            !pack_bool_locals(&mut func),
            "disjoint if/else bool locals must not be bit-packed together"
        );
        assert!(!func.locals.iter().any(|l| l.name.starts_with("__aun_bool_pack_")));
    }

    #[test]
    fn issue107_target_arch_resolution_and_unknown_isa_rejection() {
        assert_eq!(TargetArch::parse("z80"), Some(TargetArch::Z80));
        assert_eq!(TargetArch::parse("mcs51"), Some(TargetArch::Mcs51));
        assert_eq!(TargetArch::parse("ch559"), Some(TargetArch::Mcs51));
        assert_eq!(TargetArch::parse("8051"), Some(TargetArch::Mcs51));
        assert_eq!(TargetArch::parse("riscv"), None);

        assert_eq!(TargetArch::Z80.default_interrupt_asm(), ("di", "ei"));
        assert_eq!(TargetArch::Mcs51.default_interrupt_asm(), ("clr EA", "setb EA"));
        assert_eq!(
            TargetArch::Z80.data_layout(),
            DataLayout {
                pointer_bytes: 2,
                slice_bytes: 4
            }
        );

        let unknown = TargetDef {
            name: "bad".into(),
            arch: "riscv".into(),
            spaces: vec![],
            stacks: vec![],
            bank_groups: vec![],
            interrupt_controllers: vec![],
            overlay_slots: vec![],
            on_swap_fn: None,
            reserved_regs: vec![],
            allow_regs: vec![],
        };
        assert!(unknown.resolved_arch().is_err());
        assert!(OptConfig::try_for_target(Some(&unknown)).is_err());
        assert_eq!(OptConfig::try_for_target(None).unwrap(), OptConfig::z80());
    }
}
