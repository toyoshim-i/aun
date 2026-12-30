//! Whole-program call-graph construction, reachability, and ISR-shared `#[reentrant]`
//! helper cloning shared across static-frame (*Uchiguri*) backends.
use crate::*;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

/// Outgoing call targets discovered by scanning an `asm!` or `#[naked]` assembly template
/// (transitively following `#[naked]` callees and `#[dispatch(patchable)]` machine dispatch
/// stubs such as `@aun_sym(Game_disp_step_ball_fast)`).
#[derive(Debug, Default)]
pub struct AsmCallScan {
    /// Concrete `program.functions` indices reachable from the scanned assembly.
    pub callees: Vec<usize>,
    /// `true` if the assembly performs an indirect jump/call (`jp (hl)`, `call __aun_jp_*`).
    pub has_indirect: bool,
    /// `true` if the assembly calls an opaque external/unknown symbol that could call back.
    pub has_unknown: bool,
}

fn sym_matches_name(sym: &str, name: &str, export_name: Option<&str>) -> bool {
    let flat = name.replace("::", "__");
    let sym_base = sym.strip_prefix('_').unwrap_or(sym);
    let sym_no_ix = sym_base.strip_suffix("__ix").unwrap_or(sym_base);
    let name_base = name.strip_prefix('_').unwrap_or(name);
    let flat_base = flat.strip_prefix('_').unwrap_or(&flat);
    if sym == name
        || sym == flat
        || export_name == Some(sym)
        || sym_base == name_base
        || sym_base == flat_base
        || sym_no_ix == name_base
        || sym_no_ix == flat_base
    {
        return true;
    }
    if let Some(exp) = export_name {
        let exp_base = exp.strip_prefix('_').unwrap_or(exp);
        if sym_base == exp_base || sym_no_ix == exp_base {
            return true;
        }
    }
    false
}

fn resolve_asm_sym(
    program: &IrProgram,
    sym: &str,
    exact: &mut Vec<usize>,
    exact_seen: &mut HashSet<usize>,
    pending_naked: &mut VecDeque<u32>,
    visited_naked: &mut HashSet<u32>,
) -> bool {
    let mut matched = false;

    // 1. Direct match against Aun functions (including `::` -> `__`, `export_name`, leading `_`,
    //    and `__ix` fast-entry suffix).
    for (tfi, tf) in program.functions.iter().enumerate() {
        if tf.is_test {
            continue;
        }
        if sym_matches_name(sym, &tf.name, tf.export_name.as_deref()) {
            if exact_seen.insert(tfi) {
                exact.push(tfi);
            }
            matched = true;
        }
    }

    // 2. Patchable machine dispatch stubs `{M}_disp_{method}` / `{M}_disp_on_exit` (#651).
    let sym_no_lead = sym.strip_prefix('_').unwrap_or(sym);
    for mdef in &program.machines {
        let m_flat = mdef.name.replace("::", "__");
        let method_opt = sym_no_lead
            .strip_prefix(&format!("{}_disp_", mdef.name))
            .or_else(|| sym_no_lead.strip_prefix(&format!("{m_flat}_disp_")));
        if let Some(method) = method_opt
            && !method.is_empty()
        {
            if method == "on_exit" {
                for st in &mdef.states {
                    if let Some(exit_fn) = st.on_exit {
                        let c = exit_fn as usize;
                        if c < program.functions.len() && exact_seen.insert(c) {
                            exact.push(c);
                        }
                    }
                }
                matched = true;
            }
            for st in &mdef.states {
                if let Some(&fid) = st.methods.get(method) {
                    let c = fid as usize;
                    if c < program.functions.len() && exact_seen.insert(c) {
                        exact.push(c);
                    }
                    matched = true;
                }
            }
            if let Some(state_eids) = program
                .naked_state_methods
                .get(&(mdef.id, method.to_string()))
            {
                for &seid in state_eids.values() {
                    if program.naked_bodies.contains_key(&seid) && visited_naked.insert(seid) {
                        pending_naked.push_back(seid);
                    }
                    matched = true;
                }
            }
        }
    }

    // 3. Other `#[naked]` functions (`program.naked_bodies`) -> enqueue for transitive scanning.
    for (&eid, naked) in &program.naked_bodies {
        if let Some(ef) = program.externs.get(eid as usize)
            && sym_matches_name(sym, &ef.name, naked.export_name.as_deref())
        {
            if visited_naked.insert(eid) {
                pending_naked.push_back(eid);
            }
            matched = true;
        }
    }

    // 4. Synthetic `#[naked]` machine dispatch externs called by extern name.
    for (&(mid, ref method), &disp_eid) in &program.naked_dispatch_externs {
        if let Some(ef) = program.externs.get(disp_eid as usize)
            && sym_matches_name(sym, &ef.name, None)
        {
            if let Some(mdef) = program.machines.get(mid as usize) {
                for st in &mdef.states {
                    if let Some(&fid) = st.methods.get(method) {
                        let c = fid as usize;
                        if c < program.functions.len() && exact_seen.insert(c) {
                            exact.push(c);
                        }
                    }
                }
            }
            if let Some(state_eids) = program.naked_state_methods.get(&(mid, method.clone())) {
                for &seid in state_eids.values() {
                    if program.naked_bodies.contains_key(&seid) && visited_naked.insert(seid) {
                        pending_naked.push_back(seid);
                    }
                }
            }
            matched = true;
        }
    }

    matched
}

fn scan_template_worklist(
    program: &IrProgram,
    initial_template: Option<&str>,
    external_regs: &[&str],
    initial_naked: Vec<u32>,
    initial_exact: Vec<usize>,
) -> AsmCallScan {
    let mut exact = Vec::new();
    let mut exact_seen = HashSet::new();
    for c in initial_exact {
        if c < program.functions.len() && exact_seen.insert(c) {
            exact.push(c);
        }
    }
    let mut visited_naked: HashSet<u32> = HashSet::new();
    let mut pending_naked: VecDeque<u32> = VecDeque::new();
    for eid in initial_naked {
        if visited_naked.insert(eid) {
            pending_naked.push_back(eid);
        }
    }
    let syntax = program.target_arch().asm_call_syntax();
    let mut has_indirect = false;
    let mut has_unknown = false;

    let scan_one = |template: &str,
                    external_regs: &[&str],
                    exact: &mut Vec<usize>,
                    exact_seen: &mut HashSet<usize>,
                    pending_naked: &mut VecDeque<u32>,
                    visited_naked: &mut HashSet<u32>,
                    has_indirect: &mut bool,
                    has_unknown: &mut bool| {
        // Compiler-synthesized computed-entry `ldi` run (`jp (iy)` into internal `__aun_ldi_run_*`
        // followed purely by `ldi` instructions) is non-escaping and makes no calls (#743, #855).
        if template.contains("__aun_ldi_run_")
            && template.lines().all(|l| {
                let s = l.trim();
                s.is_empty()
                    || s == "jp (iy)"
                    || s == "ldi"
                    || (s.starts_with("__aun_ldi_run_") && s.ends_with(':'))
            })
        {
            return;
        }
        let mut local_labels: HashSet<&str> = HashSet::new();
        for raw in template.lines() {
            let code = raw
                .split(';')
                .next()
                .unwrap_or("")
                .split("//")
                .next()
                .unwrap_or("")
                .trim();
            if let Some((lbl, _)) = code.split_once(':') {
                let lbl = lbl.trim();
                if !lbl.is_empty() && !lbl.contains(char::is_whitespace) {
                    local_labels.insert(lbl);
                }
            }
        }

        let mut saw_indirect_here = false;
        for raw in template.lines() {
            let mut code = raw
                .split(';')
                .next()
                .unwrap_or("")
                .split("//")
                .next()
                .unwrap_or("")
                .trim();
            while let Some((lbl, rest)) = code.split_once(':') {
                let lbl = lbl.trim();
                if !lbl.is_empty() && !lbl.contains(char::is_whitespace) {
                    code = rest.trim_start_matches(':').trim();
                } else {
                    break;
                }
            }
            if code.is_empty() {
                continue;
            }
            let mut parts = code.splitn(2, char::is_whitespace);
            let mnem = parts.next().unwrap_or("");
            let rest = parts.next().unwrap_or("").trim();
            if syntax
                .unknown_branch_mnems
                .iter()
                .any(|m| mnem.eq_ignore_ascii_case(m))
            {
                *has_unknown = true;
                continue;
            }
            if syntax
                .indirect_branch_mnems
                .iter()
                .any(|m| mnem.eq_ignore_ascii_case(m))
            {
                let target = rest.split(',').next_back().unwrap_or("").trim();
                if syntax
                    .indirect_return_reg
                    .is_some_and(|ret_reg| target.eq_ignore_ascii_case(ret_reg))
                {
                    continue;
                }
                *has_unknown = true;
                if !external_regs.contains(&target) {
                    *has_indirect = true;
                    saw_indirect_here = true;
                }
                continue;
            }
            if !syntax
                .call_or_jump_mnems
                .iter()
                .any(|m| mnem.eq_ignore_ascii_case(m))
            {
                continue;
            }
            let target = rest.split(',').next_back().unwrap_or("").trim();
            if target.is_empty() {
                continue;
            }
            if syntax
                .indirect_operands
                .iter()
                .any(|op| target.eq_ignore_ascii_case(op))
                || (syntax.paren_indirect_target && target.starts_with('('))
            {
                *has_indirect = true;
                *has_unknown = true;
                saw_indirect_here = true;
                continue;
            }
            let sym = target
                .strip_prefix("@aun_sym(")
                .and_then(|s| s.strip_suffix(')'))
                .map(str::trim)
                .unwrap_or(target);
            // Local labels (`1$`, `2f`, `3b`, `.+N`), numeric literals, or labels in this template.
            if local_labels.contains(sym)
                || sym.ends_with('$')
                || sym.starts_with('.')
                || (sym.len() >= 2
                    && sym.as_bytes()[0].is_ascii_digit()
                    && matches!(sym.as_bytes().last(), Some(b'f' | b'b' | b'F' | b'B')))
                || sym.as_bytes().first().is_some_and(u8::is_ascii_digit)
            {
                continue;
            }
            if sym.starts_with("__aun_jp_") {
                *has_indirect = true;
                *has_unknown = true;
                saw_indirect_here = true;
                continue;
            }
            if resolve_asm_sym(
                program,
                sym,
                exact,
                exact_seen,
                pending_naked,
                visited_naked,
            ) {
                continue;
            }
            // Local branch mnemonics (e.g. `jr`, `sjmp`, `bra`) to an unresolved non-function
            // target are local labels (e.g. external macro/sub-label).
            if syntax
                .local_branch_mnems
                .iter()
                .any(|m| mnem.eq_ignore_ascii_case(m))
            {
                continue;
            }
            // Known `no_callback` extern or non-trampoline compiler runtime helper.
            let is_safe_extern = sym.starts_with("__aun_")
                || program.externs.iter().enumerate().any(|(eid, ef)| {
                    ef.no_callback
                        && !program.naked_bodies.contains_key(&(eid as u32))
                        && sym_matches_name(sym, &ef.name, None)
                });
            if !is_safe_extern {
                *has_unknown = true;
            }
        }

        // If this template performs an indirect jump/call (`jp (hl)` / `call __aun_jp_*`),
        // also resolve any `@aun_sym(...)` symbols loaded into registers anywhere in the template.
        if saw_indirect_here {
            let mut rest = template;
            while let Some(pos) = rest.find("@aun_sym(") {
                let after = &rest[pos + "@aun_sym(".len()..];
                let Some(end) = after.find(')') else {
                    break;
                };
                let sym = after[..end].trim();
                if !sym.is_empty() {
                    let _ = resolve_asm_sym(
                        program,
                        sym,
                        exact,
                        exact_seen,
                        pending_naked,
                        visited_naked,
                    );
                }
                rest = &after[end + 1..];
            }
        }
    };

    if let Some(tpl) = initial_template {
        scan_one(
            tpl,
            external_regs,
            &mut exact,
            &mut exact_seen,
            &mut pending_naked,
            &mut visited_naked,
            &mut has_indirect,
            &mut has_unknown,
        );
    }
    while let Some(eid) = pending_naked.pop_front() {
        if let Some(body) = program.naked_bodies.get(&eid) {
            scan_one(
                &body.template,
                &[],
                &mut exact,
                &mut exact_seen,
                &mut pending_naked,
                &mut visited_naked,
                &mut has_indirect,
                &mut has_unknown,
            );
        }
    }

    AsmCallScan {
        callees: exact,
        has_indirect,
        has_unknown,
    }
}

/// Scans an inline `asm!` template for outgoing Aun functions, machine dispatch targets,
/// and transitive `#[naked]` calls (#288, #651).
pub fn scan_asm_call_targets(program: &IrProgram, template: &str) -> AsmCallScan {
    scan_template_worklist(program, Some(template), &[], Vec::new(), Vec::new())
}

/// [`scan_asm_call_targets`] for the `asm!` block `asm` in `func`, which also knows the operands.
///
/// `blx rN`, where `rN` holds an integer input, calls code outside the program, such as a ROM
/// routine at a numeric address: Aun functions are passed around as typed `fn` pointers. It is
/// not an edge to every address-taken function.
pub fn scan_inline_asm_call_targets(
    program: &IrProgram,
    func: &IrFunction,
    asm: &InlineAsmInst,
) -> AsmCallScan {
    let scan = scan_asm_call_targets(program, &asm.template);
    if !scan.has_indirect || asm.template.contains("@aun_sym(") {
        return scan;
    }
    let mentions = |reg: &str| {
        asm.template
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .filter(|tok| tok.eq_ignore_ascii_case(reg))
            .count()
    };
    let external_regs: Vec<&str> = asm
        .inputs
        .iter()
        // The branch must be the only mention, so that the block cannot change the register.
        .filter(|(reg, v, ty)| {
            matches!(ty, IrType::Int(_)) && mentions(reg) == 1 && !derives_from_fn_addr(func, *v)
        })
        .map(|(reg, _, _)| reg.as_str())
        .collect();
    if external_regs.is_empty() {
        return scan;
    }
    scan_template_worklist(
        program,
        Some(&asm.template),
        &external_regs,
        Vec::new(),
        Vec::new(),
    )
}

/// Whether `func` computes `v` from the address of a function it names.
fn derives_from_fn_addr(func: &IrFunction, v: ValueId) -> bool {
    let insts = || func.blocks.iter().flat_map(|b| &b.insts);
    if !insts().any(|i| matches!(i, IrInst::AddrFn { .. })) {
        return false;
    }
    let defs: HashMap<ValueId, &IrInst> = insts().filter_map(|i| Some((i.dst()?, i))).collect();
    let mut seen = HashSet::from([v]);
    let mut work = vec![v];
    while let Some(v) = work.pop() {
        match defs.get(&v) {
            // Memory may hold any address this function took.
            Some(IrInst::AddrFn { .. } | IrInst::LoadLocal { .. } | IrInst::LoadPtr { .. }) => {
                return true;
            }
            Some(def) => def.for_each_use(|u| {
                if seen.insert(u) {
                    work.push(u);
                }
            }),
            None => {}
        }
    }
    false
}

/// Resolves outgoing call targets for an `ExternCall { extern_fn }` when `extern_fn` is a
/// `#[naked]` function (`program.naked_bodies`) or a `#[naked]` machine dispatch entry
/// (`program.naked_dispatch_externs`). Returns `None` for ordinary opaque externs.
pub fn scan_extern_call_targets(program: &IrProgram, extern_fn: u32) -> Option<AsmCallScan> {
    if program.naked_bodies.contains_key(&extern_fn) {
        return Some(scan_template_worklist(
            program,
            None,
            &[],
            vec![extern_fn],
            Vec::new(),
        ));
    }
    for (&(mid, ref method), &disp_eid) in &program.naked_dispatch_externs {
        if disp_eid == extern_fn {
            let mut init_exact = Vec::new();
            let mut init_naked = Vec::new();
            let mut any_opaque_state = false;
            if let Some(mdef) = program.machines.get(mid as usize) {
                for st in &mdef.states {
                    if let Some(&fid) = st.methods.get(method) {
                        init_exact.push(fid as usize);
                    }
                }
            }
            if let Some(state_eids) = program.naked_state_methods.get(&(mid, method.clone())) {
                for &seid in state_eids.values() {
                    if program.naked_bodies.contains_key(&seid) {
                        init_naked.push(seid);
                    } else if program
                        .externs
                        .get(seid as usize)
                        .is_none_or(|ef| !ef.no_callback)
                    {
                        any_opaque_state = true;
                    }
                }
            }
            let mut scan = scan_template_worklist(program, None, &[], init_naked, init_exact);
            scan.has_unknown |= any_opaque_state;
            return Some(scan);
        }
    }
    None
}

/// Address-taken non-ISR call targets collected for indirect call-graph edges (#706).
///
/// `#[interrupt]` / `#[isr_entry]` roots are excluded because they are entered by
/// interrupt dispatch rather than main-thread indirect calls.
pub struct AddrTakenTargets {
    /// Non-ISR address-taken `IrFunction` indices (from `IrFnTarget::Fn`).
    pub direct_fns: Vec<usize>,
    /// Non-ISR `(extern_id, scan_callees)` for address-taken `IrFnTarget::Extern` targets.
    pub extern_fns: Vec<(u32, Vec<usize>)>,
    /// Deduplicated union of all non-ISR address-taken function indices (for untyped indirect calls).
    pub all_non_isr: Vec<usize>,
}

fn fn_matches_ptr_sig(func: &IrFunction, sig: &IrFnPtrSig) -> bool {
    let has_sret = sig
        .ret
        .as_ref()
        .is_some_and(|(rt, rreg)| rreg.is_empty() && rt.is_aggregate());
    let expected_params = sig.params.len() + usize::from(has_sret);
    if func.param_count != expected_params {
        return false;
    }
    for (p, (sig_ty, reg)) in sig.params.iter().enumerate() {
        let expected_ty = if reg.is_empty() && sig_ty.is_aggregate() {
            IrType::Ref {
                mutable: false,
                inner: Box::new(sig_ty.clone()),
            }
        } else {
            sig_ty.clone()
        };
        if func.locals.get(p).is_none_or(|l| l.ty != expected_ty) {
            return false;
        }
    }
    if has_sret {
        let (ret_ty, _) = sig.ret.as_ref().unwrap();
        let expected_sret = IrType::Ref {
            mutable: true,
            inner: Box::new(ret_ty.clone()),
        };
        if func
            .locals
            .get(sig.params.len())
            .is_none_or(|l| l.ty != expected_sret)
        {
            return false;
        }
        if !matches!(func.ret_ty, IrType::Unit | IrType::Never) {
            return false;
        }
    } else {
        let ret_ok = match &sig.ret {
            None => matches!(func.ret_ty, IrType::Unit | IrType::Never),
            Some((ret_ty, _)) => func.ret_ty == *ret_ty,
        };
        if !ret_ok {
            return false;
        }
    }
    if func.requires_di && !sig.requires_di {
        return false;
    }
    if func
        .requires_banks
        .iter()
        .any(|b| !sig.requires_banks.iter().any(|sb| sb == b))
    {
        return false;
    }
    true
}

fn extern_matches_ptr_sig(ef: &IrExternFn, sig: &IrFnPtrSig) -> bool {
    if ef.params.len() != sig.params.len() {
        return false;
    }
    for ((_, ety, ereg), (tty, treg)) in ef.params.iter().zip(sig.params.iter()) {
        if ety != tty || !ereg.eq_ignore_ascii_case(treg) {
            return false;
        }
    }
    let ret_ok = match (&ef.ret, &sig.ret) {
        (None, None) => true,
        (Some((et, er)), Some((tt, tr))) => et == tt && er.eq_ignore_ascii_case(tr),
        _ => false,
    };
    if !ret_ok {
        return false;
    }
    if ef.requires_di && !sig.requires_di {
        return false;
    }
    if ef
        .requires_banks
        .iter()
        .any(|b| !sig.requires_banks.iter().any(|sb| sb == b))
    {
        return false;
    }
    true
}

impl AddrTakenTargets {
    /// Collects all non-ISR address-taken functions in `program`.
    pub fn collect(program: &IrProgram) -> Self {
        let n = program.functions.len();
        let mut direct_fns: Vec<usize> = Vec::new();
        let mut direct_seen = HashSet::new();
        let mut extern_fns: Vec<(u32, Vec<usize>)> = Vec::new();
        let mut extern_seen = HashSet::new();
        let mut all_non_isr: Vec<usize> = Vec::new();
        let mut all_seen = HashSet::new();

        for f in &program.functions {
            for bb in &f.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::AddrFn {
                            target: IrFnTarget::Fn(fid),
                            ..
                        } => {
                            let c = *fid as usize;
                            if c < n
                                && program.isr_priority(&program.functions[c]).is_none()
                                && direct_seen.insert(c)
                            {
                                direct_fns.push(c);
                                if all_seen.insert(c) {
                                    all_non_isr.push(c);
                                }
                            }
                        }
                        IrInst::AddrFn {
                            target: IrFnTarget::Extern(eid),
                            ..
                        } => {
                            if extern_seen.insert(*eid)
                                && let Some(scan) = scan_extern_call_targets(program, *eid)
                            {
                                let filtered: Vec<usize> = scan
                                    .callees
                                    .into_iter()
                                    .filter(|&c| {
                                        c < n
                                            && program.isr_priority(&program.functions[c]).is_none()
                                    })
                                    .collect();
                                for &c in &filtered {
                                    if all_seen.insert(c) {
                                        all_non_isr.push(c);
                                    }
                                }
                                if !filtered.is_empty() {
                                    extern_fns.push((*eid, filtered));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        Self {
            direct_fns,
            extern_fns,
            all_non_isr,
        }
    }

    /// Visits every candidate target index for a `CallIndirect` with optional signature `sig`.
    pub fn for_indirect_call(
        &self,
        program: &IrProgram,
        sig: Option<u32>,
        mut visit: impl FnMut(usize),
    ) {
        if let Some(sig_id) = sig
            && let Some(ptr_sig) = program.fn_ptr_sigs.get(sig_id as usize)
        {
            for &c in &self.direct_fns {
                if fn_matches_ptr_sig(&program.functions[c], ptr_sig) {
                    visit(c);
                }
            }
            for (eid, callees) in &self.extern_fns {
                if program
                    .externs
                    .get(*eid as usize)
                    .is_some_and(|ef| extern_matches_ptr_sig(ef, ptr_sig))
                {
                    for &c in callees {
                        visit(c);
                    }
                }
            }
        } else {
            for &c in &self.all_non_isr {
                visit(c);
            }
        }
    }
}

/// Builds a conservative whole-program call graph over `program.functions` indices.
///
/// Includes direct `Call`, `CallIndirect` (signature-matched non-ISR address-taken functions),
/// `StateTransition` (`on_enter`/`on_exit` hooks and target overlay swap/load hooks),
/// `StateDispatch` methods, and outgoing targets through `#[naked]` / `InlineAsm` bodies (#651).
pub fn build_call_graph(program: &IrProgram) -> Vec<Vec<usize>> {
    let n = program.functions.len();
    let addr_taken = AddrTakenTargets::collect(program);
    let mut callees: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, f) in program.functions.iter().enumerate() {
        let mut seen = HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::Call { func, .. } => {
                        let c = *func as usize;
                        if c < n && seen.insert(c) {
                            callees[i].push(c);
                        }
                    }
                    IrInst::CallIndirect { sig, .. } => {
                        addr_taken.for_indirect_call(program, *sig, |c| {
                            if c != i && seen.insert(c) {
                                callees[i].push(c);
                            }
                        });
                    }
                    IrInst::StateTransition {
                        machine_id,
                        from_state,
                        to_state,
                        ..
                    } => {
                        let mdef = &program.machines[*machine_id as usize];
                        for anc in mdef.ancestors(*to_state) {
                            let below_lca = from_state.is_none_or(|from| {
                                let lca = mdef.lca(from, *to_state);
                                lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc))
                            });
                            if below_lca && let Some(enter_fn) = mdef.states[anc as usize].on_enter
                            {
                                let c = enter_fn as usize;
                                if c < n && seen.insert(c) {
                                    callees[i].push(c);
                                }
                            }
                        }
                        if let Some(from) = from_state {
                            let lca = mdef.lca(*from, *to_state);
                            for anc in mdef.ancestors(*from) {
                                let below_lca =
                                    lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc));
                                if below_lca
                                    && let Some(exit_fn) = mdef.states[anc as usize].on_exit
                                {
                                    let c = exit_fn as usize;
                                    if c < n && seen.insert(c) {
                                        callees[i].push(c);
                                    }
                                }
                            }
                        } else {
                            for st in &mdef.states {
                                if let Some(exit_fn) = st.on_exit {
                                    let c = exit_fn as usize;
                                    if c < n && seen.insert(c) {
                                        callees[i].push(c);
                                    }
                                }
                            }
                        }
                        if let Some(target) = &program.target {
                            let mut hook_names: HashSet<&str> = HashSet::new();
                            if let Some(ref sfn) = target.on_swap_fn {
                                hook_names.insert(sfn.as_str());
                            }
                            for slot in &target.overlay_slots {
                                if let Some(ref lfn) = slot.load_fn {
                                    hook_names.insert(lfn.as_str());
                                }
                            }
                            for f in &program.functions {
                                if !f.is_test && hook_names.contains(f.name.as_str()) {
                                    let c = f.id as usize;
                                    if c < n && seen.insert(c) {
                                        callees[i].push(c);
                                    }
                                }
                            }
                        }
                    }
                    IrInst::StateDispatch {
                        machine_id, method, ..
                    } => {
                        let mdef = &program.machines[*machine_id as usize];
                        for st in &mdef.states {
                            if let Some(&fid) = st.methods.get(method) {
                                let c = fid as usize;
                                if c < n && seen.insert(c) {
                                    callees[i].push(c);
                                }
                            }
                        }
                        if let Some(state_eids) = program
                            .naked_state_methods
                            .get(&(*machine_id, method.clone()))
                        {
                            for &seid in state_eids.values() {
                                if let Some(scan) = scan_extern_call_targets(program, seid) {
                                    for c in scan.callees {
                                        if c != i && c < n && seen.insert(c) {
                                            callees[i].push(c);
                                        }
                                    }
                                    if scan.has_indirect {
                                        for &c in &addr_taken.all_non_isr {
                                            if c != i && seen.insert(c) {
                                                callees[i].push(c);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    IrInst::ExternCall { extern_fn, .. } => {
                        if let Some(scan) = scan_extern_call_targets(program, *extern_fn) {
                            for c in scan.callees {
                                if c != i && c < n && seen.insert(c) {
                                    callees[i].push(c);
                                }
                            }
                            if scan.has_indirect {
                                for &c in &addr_taken.all_non_isr {
                                    if c != i && seen.insert(c) {
                                        callees[i].push(c);
                                    }
                                }
                            }
                        }
                    }
                    IrInst::InlineAsm(asm) => {
                        let scan = scan_inline_asm_call_targets(program, f, asm);
                        for c in scan.callees {
                            if c != i && c < n && seen.insert(c) {
                                callees[i].push(c);
                            }
                        }
                        if scan.has_indirect {
                            for &c in &addr_taken.all_non_isr {
                                if c != i && seen.insert(c) {
                                    callees[i].push(c);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    callees
}

/// DFS reachability helper over a call graph built by [`build_call_graph`].
pub fn mark_reachable(u: usize, callees: &[Vec<usize>], flags: &mut [bool]) {
    if flags[u] {
        return;
    }
    flags[u] = true;
    for &v in &callees[u] {
        mark_reachable(v, callees, flags);
    }
}

/// Auto-clones non-recursive `#[reentrant]` helpers shared between main/pub execution and an ISR
/// priority group (or across distinct ISR priority groups) into private per-ISR copies so each
/// context receives isolated static *Uchiguri* RAM frames without hardware stack spilling.
pub fn split_isr_shared_reentrant_fns(program: &mut IrProgram) {
    let n = program.functions.len();
    if n == 0 {
        return;
    }
    let callees = build_call_graph(program);
    let mut main_reachable = vec![false; n];
    let mut isr_groups: BTreeMap<u8, Vec<bool>> = BTreeMap::new();
    for (i, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        if let Some(prio) = program.isr_priority(f) {
            let flags = isr_groups.entry(prio).or_insert_with(|| vec![false; n]);
            mark_reachable(i, &callees, flags);
        } else if f.name == "main" || f.is_pub || f.export_name.is_some() {
            mark_reachable(i, &callees, &mut main_reachable);
        }
    }
    if isr_groups.is_empty() {
        return;
    }

    // Mark functions participating in recursive call cycles (cloning cannot eliminate true recursion).
    let mut in_cycle = vec![false; n];
    for start in 0..n {
        let mut seen = vec![false; n];
        let mut stack = callees[start].clone();
        while let Some(cur) = stack.pop() {
            if cur == start {
                in_cycle[start] = true;
                break;
            }
            if !seen[cur] {
                seen[cur] = true;
                stack.extend(&callees[cur]);
            }
        }
    }

    let prios: Vec<u8> = isr_groups.keys().copied().collect();
    for (idx, prio) in prios.iter().enumerate() {
        let group_reach = &isr_groups[prio];
        let mut clone_map: HashMap<u32, u32> = HashMap::new();
        for i in 0..n {
            let f = &program.functions[i];
            if !group_reach[i] || f.is_test || f.blocks.is_empty() || !f.is_reentrant || in_cycle[i]
            {
                continue;
            }
            let shared_with_other = main_reachable[i]
                || prios[..idx]
                    .iter()
                    .any(|p| isr_groups[p].get(i).copied().unwrap_or(false));
            if !shared_with_other {
                continue;
            }
            let orig_id = f.id;
            let clone_id = program.functions.len() as u32;
            let mut cloned = f.clone();
            cloned.id = clone_id;
            cloned.name = format!("{}__isr_p{prio}", f.name);
            cloned.is_pub = false;
            cloned.is_reentrant = false;
            cloned.reentrant_budget = None;
            cloned.interrupt_source = None;
            cloned.isr_entry = None;
            cloned.isr_priority = None;
            program.functions.push(cloned);
            clone_map.insert(orig_id, clone_id);
        }
        if clone_map.is_empty() {
            continue;
        }
        let mut rewrite_targets: Vec<usize> = Vec::new();
        for (i, _) in program.functions[..n].iter().enumerate() {
            if group_reach[i]
                && !main_reachable[i]
                && !clone_map.contains_key(&(i as u32))
                && prios
                    .iter()
                    .all(|p| p == prio || !isr_groups[p].get(i).copied().unwrap_or(false))
            {
                rewrite_targets.push(i);
            }
        }
        for &cid in clone_map.values() {
            rewrite_targets.push(cid as usize);
        }
        for fi in rewrite_targets {
            for bb in &mut program.functions[fi].blocks {
                for inst in &mut bb.insts {
                    if let IrInst::Call { func, .. } = inst
                        && let Some(&mapped) = clone_map.get(func)
                    {
                        *func = mapped;
                    }
                }
            }
        }
    }
}

/// Validates that no static-frame function is reachable from both `main_roots` and any ISR root,
/// or from two distinct ISR roots, after [`split_isr_shared_reentrant_fns`] has run.
///
/// Static-frame (*Uchiguri*) backends must call this before laying out frames so
/// interrupt preemption cannot silently corrupt a shared static frame.
pub fn validate_disjoint_isr_reachability(
    program: &IrProgram,
    callees: &[Vec<usize>],
    main_roots: &[usize],
    isr_roots: &[usize],
) -> Result<(), String> {
    validate_disjoint_isr_reachability_with_filter(program, callees, main_roots, isr_roots, |_| {
        false
    })
}

/// Variant of [`validate_disjoint_isr_reachability`] allowing targets with hardware-SP
/// `#[reentrant]` frames to exempt functions for which `is_reentrant_safe(fn_idx)` returns `true`.
pub fn validate_disjoint_isr_reachability_with_filter(
    program: &IrProgram,
    callees: &[Vec<usize>],
    main_roots: &[usize],
    isr_roots: &[usize],
    is_reentrant_safe: impl Fn(usize) -> bool,
) -> Result<(), String> {
    let n = program.functions.len();
    if n == 0 || isr_roots.is_empty() {
        return Ok(());
    }
    let mut main_reach = vec![false; n];
    for &r in main_roots {
        if r < n {
            mark_reachable(r, callees, &mut main_reach);
        }
    }
    let mut isr_reaches: Vec<Vec<bool>> = Vec::with_capacity(isr_roots.len());
    for &r in isr_roots {
        let mut flags = vec![false; n];
        if r < n {
            mark_reachable(r, callees, &mut flags);
        }
        isr_reaches.push(flags);
    }
    for i in 0..n {
        if program.functions[i].is_test || program.functions[i].blocks.is_empty() {
            continue;
        }
        if is_reentrant_safe(i) {
            continue;
        }
        let isr_count = isr_reaches.iter().filter(|f| f[i]).count();
        if main_reach[i] && isr_count > 0 {
            return Err(format!(
                "re-entrancy hazard: function `{}` is reachable from both `main` and an ISR (mark non-recursive helpers `#[reentrant]` so they can be cloned)",
                program.functions[i].name
            ));
        }
        if isr_count >= 2 {
            return Err(format!(
                "re-entrancy hazard: function `{}` is reachable from multiple ISRs",
                program.functions[i].name
            ));
        }
    }
    Ok(())
}

/// Target configuration for [`place_single_space_tree_with_sp_frames`].
pub struct SpFrameTreeConfig<'a> {
    pub program: &'a IrProgram,
    pub callees: &'a [Vec<usize>],
    pub fn_ram_size: &'a [u32],
    /// `Some(bytes)` for `#[reentrant]` functions allocated on hardware SP instead of static RAM.
    pub fn_sp_frame_size: &'a [Option<u32>],
    /// Outgoing hardware-stack argument bytes pushed by callers when invoking `#[reentrant]` callees.
    pub fn_stack_args_size: &'a [u32],
    pub ram_limit: u32,
    pub align: u32,
    /// Fixed per-call hardware stack overhead (e.g. saved callee-save registers + `lr`).
    pub call_frame_stack_bytes: u32,
    pub arch_label: &'a str,
}

/// Cycle-aware single-space *Uchiguri* call-tree placement supporting hardware-SP `#[reentrant]`
/// frames (`arm` and future SP-frame targets):
/// - Non-reentrant functions receive static *Uchiguri* frames (`fn_ram_base`).
/// - `#[reentrant]` functions (`fn_sp_frame_size[i].is_some()`) consume 0 static RAM and allow
///   cycles when every function on the cycle uses an SP frame, bounded by `reentrant_budget`.
/// - Returns `(worst_case_stack_bytes, unresolved_outer_cycle_backedges)`.
pub fn place_single_space_tree_with_sp_frames(
    fn_idx: usize,
    is_isr_root: bool,
    cfg: &SpFrameTreeConfig<'_>,
    cur_ram: u32,
    fn_ram_base: &mut [Option<u32>],
    ram_peak: &mut u32,
    visit_stack: &mut Vec<usize>,
) -> Result<(u32, Vec<(usize, u32)>), String> {
    if let Some(pos) = visit_stack.iter().position(|&w| w == fn_idx) {
        let cycle = &visit_stack[pos..];
        for &w in cycle {
            if cfg.fn_sp_frame_size[w].is_none() {
                return Err(format!(
                    "recursive call detected without #[reentrant] on {} (function `{}`)",
                    cfg.arch_label, cfg.program.functions[w].name
                ));
            }
        }
        let cycle_per_iter_stack: u32 = cycle.iter().fold(0u32, |acc, &w| {
            acc.saturating_add(cfg.call_frame_stack_bytes)
                .saturating_add(cfg.fn_sp_frame_size[w].unwrap_or(0))
                .saturating_add(cfg.fn_stack_args_size[w])
        });
        let enforced_min = cycle
            .iter()
            .filter_map(|&w| cfg.program.functions[w].reentrant_budget)
            .filter(|b| b.enforced)
            .map(|b| u32::from(b.max_depth))
            .min();
        let any_min = cycle
            .iter()
            .filter_map(|&w| cfg.program.functions[w].reentrant_budget)
            .map(|b| u32::from(b.max_depth))
            .min();
        let depth_mult = enforced_min.or(any_min).unwrap_or(1);
        return Ok((
            0,
            vec![(pos, depth_mult.saturating_mul(cycle_per_iter_stack))],
        ));
    }

    let align_up = |a: u32| -> u32 {
        if cfg.align <= 1 {
            a
        } else {
            let rem = a % cfg.align;
            if rem == 0 { a } else { a + (cfg.align - rem) }
        }
    };

    let eff_end = if cfg.fn_sp_frame_size[fn_idx].is_some() {
        cur_ram
    } else {
        let actual_base = align_up(cur_ram);
        let eff = fn_ram_base[fn_idx].map_or(actual_base, |p| p.max(actual_base));
        let end = eff.checked_add(cfg.fn_ram_size[fn_idx]).ok_or_else(|| {
            format!(
                "RAM address overflow during {} Uchiguri placement",
                cfg.arch_label
            )
        })?;
        let limit_excl = u64::from(cfg.ram_limit) + 1;
        if u64::from(end) > limit_excl {
            return Err(format!(
                "RAM overflow during {} Uchiguri placement (need 0x{end:06X}, limit 0x{:06X})",
                cfg.arch_label, cfg.ram_limit
            ));
        }
        fn_ram_base[fn_idx] = Some(eff);
        if end > *ram_peak {
            *ram_peak = end;
        }
        end
    };

    let my_pos = visit_stack.len();
    visit_stack.push(fn_idx);
    let mut max_child_stack = 0u32;
    let mut self_cycle_extra = 0u32;
    let mut outer_backedges = Vec::new();
    for &child in &cfg.callees[fn_idx] {
        let arg_bytes = if cfg.fn_sp_frame_size[child].is_some() {
            cfg.fn_stack_args_size[child]
        } else {
            0
        };
        let (child_stk, child_backedges) = place_single_space_tree_with_sp_frames(
            child,
            false,
            cfg,
            eff_end,
            fn_ram_base,
            ram_peak,
            visit_stack,
        )?;
        max_child_stack = max_child_stack.max(arg_bytes.saturating_add(child_stk));
        for (anc_pos, extra) in child_backedges {
            if anc_pos == my_pos {
                self_cycle_extra = self_cycle_extra.max(extra);
            } else {
                outer_backedges.push((anc_pos, extra));
            }
        }
    }
    visit_stack.pop();

    let self_frame_stack = if is_isr_root {
        0
    } else {
        cfg.call_frame_stack_bytes
            .saturating_add(cfg.fn_sp_frame_size[fn_idx].unwrap_or(0))
    };
    let total = self_frame_stack
        .saturating_add(self_cycle_extra)
        .saturating_add(max_child_stack);
    Ok((total, outer_backedges))
}

/// Sound DAG-aware single-space *Uchiguri* call-tree frame placement (`m68k`, `i8086`).
///
/// Always propagates `eff_base + fn_ram_size[fn_idx]` to callees so diamond call graphs
/// never allow children to overlap a parent whose base was raised on an earlier path.
#[allow(clippy::too_many_arguments)]
pub fn place_single_space_tree(
    fn_idx: usize,
    callees: &[Vec<usize>],
    fn_ram_size: &[u32],
    cur_ram: u32,
    ram_limit: u32,
    align: u32,
    call_stack_bytes: u32,
    arch_label: &str,
    fn_ram_base: &mut [Option<u32>],
    ram_peak: &mut u32,
    visiting: &mut HashSet<usize>,
) -> Result<u32, String> {
    if !visiting.insert(fn_idx) {
        return Err(format!(
            "recursive call detected without #[reentrant] on {arch_label}"
        ));
    }
    let align_up = |a: u32| -> u32 {
        if align <= 1 {
            a
        } else {
            let rem = a % align;
            if rem == 0 { a } else { a + (align - rem) }
        }
    };
    let actual_base = align_up(cur_ram);
    let eff = fn_ram_base[fn_idx].map_or(actual_base, |p| p.max(actual_base));
    let eff_end = eff
        .checked_add(fn_ram_size[fn_idx])
        .ok_or_else(|| format!("RAM address overflow during {arch_label} Uchiguri placement"))?;
    let limit_excl = u64::from(ram_limit) + 1;
    if u64::from(eff_end) > limit_excl {
        return Err(format!(
            "RAM overflow during {arch_label} Uchiguri placement (need 0x{eff_end:06X}, limit 0x{ram_limit:06X})"
        ));
    }
    fn_ram_base[fn_idx] = Some(eff);
    if eff_end > *ram_peak {
        *ram_peak = eff_end;
    }
    let mut max_child_stack = 0u32;
    for &child in &callees[fn_idx] {
        let child_stk = place_single_space_tree(
            child,
            callees,
            fn_ram_size,
            eff_end,
            ram_limit,
            align,
            call_stack_bytes,
            arch_label,
            fn_ram_base,
            ram_peak,
            visiting,
        )?;
        max_child_stack = max_child_stack.max(child_stk + call_stack_bytes);
    }
    visiting.remove(&fn_idx);
    Ok(max_child_stack)
}

/// Sound DAG-aware dual-space (ZeroPage/DirectPage + RAM spill) *Uchiguri* call-tree
/// frame placement (`6502`, `65816`, `spc700`).
///
/// Tracks per-function spill state (`fn_zp_spilled`) so a function that spills to RAM on
/// any call path consistently places its ZP demand in RAM across all paths, and propagates
/// raised `eff_zp`/`eff_ram` ends to callees using overflow-safe `u32` bounds checks.
#[allow(clippy::too_many_arguments)]
pub fn place_dual_space_tree(
    fn_idx: usize,
    callees: &[Vec<usize>],
    fn_zp_size: &[u16],
    fn_ram_size: &[u16],
    zp_base: u16,
    ram_base: u16,
    zp_limit: u16,
    ram_limit: u16,
    call_stack_bytes: u16,
    arch_label: &str,
    fn_zp_base: &mut [Option<u16>],
    fn_ram_base: &mut [Option<u16>],
    fn_zp_spilled: &mut [bool],
    zp_peak: &mut u16,
    ram_peak: &mut u16,
    visiting: &mut HashSet<usize>,
) -> Result<u16, String> {
    if !visiting.insert(fn_idx) {
        return Err(format!(
            "unbounded recursion detected on {arch_label} target"
        ));
    }
    let zp_sz = u32::from(fn_zp_size[fn_idx]);
    let ram_sz = u32::from(fn_ram_size[fn_idx]);
    let zp_lim_excl = u32::from(zp_limit) + 1;
    let ram_lim_excl = u32::from(ram_limit) + 1;

    // Determine whether this function fits in fast page (ZP/DP) even after merging with
    // any previously assigned base, or must spill its fast-page demand into main RAM.
    let candidate_zp = if fn_zp_spilled[fn_idx] {
        None
    } else {
        let eff_zp =
            fn_zp_base[fn_idx].map_or(u32::from(zp_base), |p| u32::from(p).max(u32::from(zp_base)));
        if eff_zp + zp_sz <= zp_lim_excl {
            Some(eff_zp)
        } else {
            None
        }
    };

    let (next_zp, next_ram) = if let Some(eff_zp) = candidate_zp {
        let eff_ram = fn_ram_base[fn_idx].map_or(u32::from(ram_base), |p| {
            u32::from(p).max(u32::from(ram_base))
        });
        let eff_zp_end = eff_zp + zp_sz;
        let eff_ram_end = eff_ram + ram_sz;
        if eff_ram_end > ram_lim_excl {
            return Err(format!(
                "RAM overflow during {arch_label} Uchiguri frame placement (need 0x{eff_ram_end:04X}, limit 0x{ram_limit:04X})"
            ));
        }
        fn_zp_base[fn_idx] = Some(eff_zp as u16);
        fn_ram_base[fn_idx] = Some(eff_ram as u16);
        if eff_zp_end > u32::from(*zp_peak) {
            *zp_peak = eff_zp_end as u16;
        }
        if eff_ram_end > u32::from(*ram_peak) {
            *ram_peak = eff_ram_end as u16;
        }
        (eff_zp_end as u16, eff_ram_end as u16)
    } else {
        // Spill ZP/DP demand into RAM.
        let prev_spill_start = if fn_zp_spilled[fn_idx] {
            fn_zp_base[fn_idx].map(u32::from).unwrap_or(0)
        } else {
            fn_ram_base[fn_idx].map(u32::from).unwrap_or(0)
        };
        let eff_spill_base = prev_spill_start.max(u32::from(ram_base));
        let eff_ram_data = eff_spill_base + zp_sz;
        let eff_ram_end = eff_ram_data + ram_sz;
        if eff_ram_end > ram_lim_excl {
            return Err(format!(
                "RAM overflow during {arch_label} Uchiguri frame placement (need 0x{eff_ram_end:04X}, limit 0x{ram_limit:04X})"
            ));
        }
        fn_zp_spilled[fn_idx] = true;
        fn_zp_base[fn_idx] = Some(eff_spill_base as u16);
        fn_ram_base[fn_idx] = Some(eff_ram_data as u16);
        if eff_ram_end > u32::from(*ram_peak) {
            *ram_peak = eff_ram_end as u16;
        }
        (zp_base, eff_ram_end as u16)
    };

    let mut max_child_stack = 0u16;
    for &child in &callees[fn_idx] {
        let child_stk = place_dual_space_tree(
            child,
            callees,
            fn_zp_size,
            fn_ram_size,
            next_zp,
            next_ram,
            zp_limit,
            ram_limit,
            call_stack_bytes,
            arch_label,
            fn_zp_base,
            fn_ram_base,
            fn_zp_spilled,
            zp_peak,
            ram_peak,
            visiting,
        )?;
        max_child_stack = max_child_stack.max(child_stk + call_stack_bytes);
    }
    visiting.remove(&fn_idx);
    Ok(max_child_stack)
}

#[cfg(test)]
mod uchiguri_tests {
    use super::*;

    fn dummy_program(names: &[&str]) -> IrProgram {
        let mut prog = IrProgram::default();
        for (i, &name) in names.iter().enumerate() {
            prog.functions.push(crate::IrFunction {
                id: i as u32,
                name: name.to_string(),
                is_pub: false,
                inline_hint: crate::InlineHint::Auto,
                is_hot: false,
                param_count: 0,
                locals: Vec::new(),
                ret_ty: crate::IrType::Unit,
                is_test: false,
                expected_panic: None,
                is_reentrant: false,
                interrupt_source: None,
                isr_using: None,
                allow_regs: Vec::new(),
                requires_banks: Vec::new(),
                requires_di: false,
                overlay_state: None,
                owner_state: None,
                mock_target: None,
                export_name: None,
                cycle_budget: None,
                loop_bounds: std::collections::HashMap::new(),
                branch_hints: std::collections::HashMap::new(),
                unroll_hints: Default::default(),
                blocks: vec![crate::BasicBlock::default()],
                next_val: 0,
                ..Default::default()
            });
        }
        prog
    }

    #[test]
    fn disjoint_isr_reachability_rejects_main_and_multi_isr_sharing() {
        let prog = dummy_program(&["main", "isr1", "shared", "isr2", "only_isr2"]);
        // 0: main -> 2, 1: isr1 -> 2, 3: isr2 -> 4
        let callees = vec![vec![2], vec![2], vec![], vec![4], vec![]];
        let err = validate_disjoint_isr_reachability(&prog, &callees, &[0], &[1, 3])
            .expect_err("main+ISR sharing must be rejected");
        assert!(err.contains("shared"), "unexpected error: {err}");

        // 0: main -> 4, 1: isr1 -> 2, 3: isr2 -> 2 (multi-ISR sharing)
        let callees2 = vec![vec![4], vec![2], vec![], vec![2], vec![]];
        let err2 = validate_disjoint_isr_reachability(&prog, &callees2, &[0], &[1, 3])
            .expect_err("multi-ISR sharing must be rejected");
        assert!(err2.contains("shared"), "unexpected error: {err2}");

        // Disjoint trees succeed
        let callees3 = vec![vec![4], vec![2], vec![], vec![], vec![]];
        assert!(validate_disjoint_isr_reachability(&prog, &callees3, &[0], &[1, 3]).is_ok());
    }

    #[test]
    fn single_space_diamond_dag_propagates_raised_base_to_callees() {
        // 0 (main, 4B) -> 1 (small, 4B) -> 3 (mid, 8B) -> 4 (leaf, 6B)
        // 0 (main, 4B) -> 2 (big, 32B)  -> 3 (mid, 8B) -> 4 (leaf, 6B)
        let callees = vec![vec![1, 2], vec![3], vec![3], vec![4], vec![]];
        let sizes = vec![4, 4, 32, 8, 6];
        let mut bases = vec![None; 5];
        let mut peak = 0x1000u32;
        let mut visiting = HashSet::new();
        let stk = place_single_space_tree(
            0,
            &callees,
            &sizes,
            0x1000,
            0x2000,
            2,
            4,
            "test",
            &mut bases,
            &mut peak,
            &mut visiting,
        )
        .expect("single-space placement should succeed");
        assert_eq!(stk, 12); // depth 3 calls * 4B
        let b2 = bases[2].unwrap();
        let b3 = bases[3].unwrap();
        let b4 = bases[4].unwrap();
        assert!(
            b3 >= b2 + 32,
            "mid ({b3:#x}) must not overlap big ({b2:#x}+32)"
        );
        assert!(
            b4 >= b3 + 8,
            "leaf ({b4:#x}) must not overlap mid ({b3:#x}+8) after mid's base was raised"
        );
        assert!(peak >= b4 + 6);
    }

    #[test]
    fn dual_space_diamond_dag_spills_consistently_without_overlap() {
        // ZP limit is tight (0x20..=0x3F = 32B).
        // 0 (main: 4B ZP) -> 1 (small: 4B ZP) -> 3 (mid: 16B ZP) -> 4 (leaf: 8B ZP)
        // 0 (main: 4B ZP) -> 2 (big:  24B ZP) -> 3 (mid: 16B ZP) -> 4 (leaf: 8B ZP)
        // On path 0->1->3, 3 fits in ZP at 0x28..0x38.
        // On path 0->2->3, 0+2 use 28B ZP (0x20..0x3C), so 3 (16B) must spill to RAM,
        // and 4 must not overlap 3's spilled RAM region.
        let callees = vec![vec![1, 2], vec![3], vec![3], vec![4], vec![]];
        let zp_sizes = vec![4, 4, 24, 16, 8];
        let ram_sizes = vec![0, 0, 10, 4, 4];
        let mut zp_bases = vec![None; 5];
        let mut ram_bases = vec![None; 5];
        let mut spilled = vec![false; 5];
        let mut zp_peak = 0x20u16;
        let mut ram_peak = 0x0300u16;
        let mut visiting = HashSet::new();
        let stk = place_dual_space_tree(
            0,
            &callees,
            &zp_sizes,
            &ram_sizes,
            0x20,
            0x0300,
            0x3F,
            0x07FF,
            2,
            "test",
            &mut zp_bases,
            &mut ram_bases,
            &mut spilled,
            &mut zp_peak,
            &mut ram_peak,
            &mut visiting,
        )
        .expect("dual-space placement should succeed");
        assert_eq!(stk, 6);
        assert!(spilled[3], "mid must spill to RAM on deeper path");
        let big_ram_end = ram_bases[2].unwrap() + ram_sizes[2];
        let mid_spill_base = zp_bases[3].unwrap();
        let mid_ram_end = ram_bases[3].unwrap() + ram_sizes[3];
        assert!(
            mid_spill_base >= big_ram_end,
            "spilled mid ({mid_spill_base:#x}) must not overlap big RAM ({big_ram_end:#x})"
        );
        assert!(
            ram_bases[4].unwrap() >= mid_ram_end,
            "leaf RAM ({:#x}) must not overlap spilled mid RAM ({mid_ram_end:#x})",
            ram_bases[4].unwrap()
        );
    }

    #[test]
    fn issue651_call_graph_follows_naked_machine_dispatch_and_transitive_naked_calls() {
        let mut prog = IrProgram::default();
        let make_fn = |id: u32, name: &str, insts: Vec<IrInst>| IrFunction {
            id,
            name: name.into(),
            is_pub: id == 0,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 0,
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
            blocks: vec![BasicBlock {
                id: 0,
                insts,
                term: Terminator::Return(None),
            }],
            next_val: 0,
            ..Default::default()
        };
        // extern 0: #[naked] physics_step_frame -> calls Game_disp_step_ball_fast + naked_tail
        // extern 1: #[naked] naked_tail -> jp Game_disp_render_reticles + call stage5a_on_target_hit
        prog.externs.push(IrExternFn {
            name: "physics_step_frame".into(),
            params: vec![],
            ret: None,
            clobbers: None,
            requires_di: false,
            requires_banks: vec![],
            fixed_addr: None,
            no_callback: false,
            owner_state: None,
            wcet_tstates: None,
            stack_bytes: None,
            max_iters: None,
            loop_bounds: HashMap::new(),
        });
        prog.externs.push(IrExternFn {
            name: "naked_tail".into(),
            params: vec![],
            ret: None,
            clobbers: None,
            requires_di: false,
            requires_banks: vec![],
            fixed_addr: None,
            no_callback: false,
            owner_state: None,
            wcet_tstates: None,
            stack_bytes: None,
            max_iters: None,
            loop_bounds: HashMap::new(),
        });
        prog.naked_bodies.insert(
            0,
            NakedAsmBody {
                template: "call @aun_sym(Game_disp_step_ball_fast)\ncall _naked_tail\nret".into(),
                is_pub: false,
                export_name: Some("_physics_step_frame".into()),
            },
        );
        prog.naked_bodies.insert(
            1,
            NakedAsmBody {
                template: "call stage5a_on_target_hit\njp @aun_sym(Game_disp_render_reticles)"
                    .into(),
                is_pub: false,
                export_name: None,
            },
        );
        // fn 0: main -> ExternCall(0)
        // fn 1: Game::Stage3::step_ball_fast -> Call(2)
        // fn 2: s3_bits
        // fn 3: Game::Stage3::render_reticles
        // fn 4: stage5a_on_target_hit
        prog.functions.push(make_fn(
            0,
            "main",
            vec![IrInst::ExternCall {
                dst: None,
                extern_fn: 0,
                args: vec![],
            }],
        ));
        prog.functions.push(make_fn(
            1,
            "Game::Stage3::step_ball_fast",
            vec![IrInst::Call {
                dst: None,
                func: 2,
                args: vec![],
                site_id: None,
            }],
        ));
        prog.functions.push(make_fn(2, "s3_bits", vec![]));
        prog.functions
            .push(make_fn(3, "Game::Stage3::render_reticles", vec![]));
        prog.functions
            .push(make_fn(4, "stage5a_on_target_hit", vec![]));

        let mut methods = HashMap::new();
        methods.insert("step_ball_fast".into(), 1);
        methods.insert("render_reticles".into(), 3);
        prog.machines.push(MachineDef {
            id: 0,
            name: "Game".into(),
            strict_transitions: false,
            smc: true,
            shared_fields: vec![],
            states: vec![StateDef {
                id: 0,
                name: "Stage3".into(),
                parent: None,
                is_leaf: true,
                initial_child: None,
                leaf_range: (0, 0),
                fields: vec![],
                size: 0,
                on_enter: None,
                on_exit: None,
                methods,
                overlay_slot: None,
                swap_boundary: false,
                code_space: None,
                extra_code_spaces: vec![],
            }],
            initial_state: 0,
            transitions: vec![0],
            tag_offset: 0,
            payload_offset: 2,
            total_size: 2,
        });

        let cg = build_call_graph(&prog);
        let mut reach = vec![false; prog.functions.len()];
        mark_reachable(0, &cg, &mut reach);
        assert!(
            reach[1] && reach[2] && reach[3] && reach[4],
            "issue #651: main must reach machine dispatch methods, their callees, and transitive naked targets: cg={cg:?}, reach={reach:?}"
        );
    }

    #[test]
    fn split_isr_shared_reentrant_clones_all_fn_metadata() {
        let mut prog = dummy_program(&["shared_helper", "main", "on_irq", "leaf"]);
        prog.functions[0].is_reentrant = true;
        prog.functions[0].locals.push(LocalSlot {
            id: 0,
            name: "x".into(),
            ty: IrType::Int(IntType::U8),
            mutable: true,
            space: Some("XData".into()),
            range: Some((1, 10)),
        });
        prog.functions[0].blocks[0].insts.push(IrInst::Call {
            dst: None,
            func: 3,
            args: Vec::new(),
            site_id: Some(42),
        });
        prog.functions[1].blocks[0].insts.push(IrInst::Call {
            dst: None,
            func: 0,
            args: Vec::new(),
            site_id: None,
        });
        prog.functions[2].interrupt_source = Some("Irq0".into());
        prog.functions[2].blocks[0].insts.push(IrInst::Call {
            dst: None,
            func: 0,
            args: Vec::new(),
            site_id: None,
        });
        prog.functions[0].source_file = Some(3);
        prog.functions[0].opt_goal = Some(OptGoal::Size);
        prog.functions[0].space = Some("SramCode".into());
        prog.functions[0].space_recursive = true;
        prog.functions[0].is_cold = true;
        prog.functions[0].has_enum_match = true;
        prog.functions[0].track_caller = true;
        prog.functions[0].is_fixed_abi = true;
        prog.functions[0].fixed_abi_stack_params = vec![0];
        prog.functions[0].reentrant_budget = Some(ReentrantBudget {
            max_depth: 4,
            enforced: true,
        });

        split_isr_shared_reentrant_fns(&mut prog);
        assert_eq!(prog.functions.len(), 5);
        let clone_id = 4u32;
        let cloned = &prog.functions[clone_id as usize];
        assert_eq!(cloned.source_file, Some(3));
        assert_eq!(cloned.opt_goal, Some(OptGoal::Size));
        assert_eq!(cloned.space.as_deref(), Some("SramCode"));
        assert!(cloned.space_recursive);
        assert!(cloned.is_cold);
        assert!(cloned.has_enum_match);
        assert!(cloned.track_caller);
        assert!(cloned.is_fixed_abi);
        assert_eq!(cloned.fixed_abi_stack_params, vec![0usize]);
        assert_eq!(cloned.local_space(0), Some("XData"));
        assert_eq!(cloned.local_range(0), Some((1, 10)));
        assert!(matches!(
            cloned.blocks[0].insts[0],
            IrInst::Call {
                site_id: Some(42),
                ..
            }
        ));
        // Non-reentrant ISR clone should not inherit reentrant_budget.
        assert!(cloned.reentrant_budget.is_none());
    }
}
