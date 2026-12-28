//! Tree-based *Uchiguri* partitioning for nested HSM code, ROM constants, and external `.s` overlays.

use crate::*;
use std::collections::{HashMap, HashSet};

/// External SDASZ80 assembly input with optional state ownership (`--asm State=file.s` / `[overlay_asm]`)
/// and optional startup (`--startup-asm` / `startup_asm` / `crt0` / `.area _HEADER`) placement.
#[derive(Debug, Clone)]
pub struct ExternalAsm {
    pub name: String,
    pub source: String,
    pub owner_state: Option<String>,
    pub is_startup: bool,
}

impl ExternalAsm {
    pub fn new(name: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            source: source.into(),
            owner_state: None,
            is_startup: false,
        }
    }

    pub fn startup(name: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            source: source.into(),
            owner_state: None,
            is_startup: true,
        }
    }
}

/// Returns `true` when `src` contains an SDASZ80 `.area _HEADER` directive (e.g. `crt0.s`).
pub fn contains_header_area(src: &str) -> bool {
    for raw in src.lines() {
        let code = raw.split(';').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        let mut parts = code.splitn(2, |c: char| c.is_whitespace());
        let head = parts.next().unwrap_or("");
        let tail = parts.next().unwrap_or("").trim();
        if head.eq_ignore_ascii_case(".area") {
            let area_name = tail
                .split(|c: char| c.is_whitespace() || c == '(')
                .next()
                .unwrap_or("");
            if area_name.eq_ignore_ascii_case("_HEADER") {
                return true;
            }
        }
    }
    false
}

/// Effective placement owner of a function, ROM constant, or external `.s` unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OverlayOwner {
    Resident,
    /// `(machine_id, boundary_state_id)` where `boundary_state_id` has `swap_boundary` or `overlay_slot`.
    Boundary(u32, u8),
}

/// One hardware transfer/decompression entry emitted into ROM `LoadOp` tables and `manifest.json`.
#[derive(Debug, Clone)]
pub struct LoadOpSpec {
    pub blob_id: u8,
    pub machine_id: u32,
    pub state_id: u8,
    pub state_name: String,
    pub space_name: String,
    pub space_id: u8,
    pub origin_hint: Option<(u16, u16)>,
    pub slot_name: Option<String>,
    pub load_fn: Option<String>,
    pub fn_ids: Vec<usize>,
    pub rom_global_ids: Vec<usize>,
    pub ext_asm_indices: Vec<usize>,
    pub parent_state_id: Option<u8>,
}

/// Complete partitioning result consumed by `uchiguri`, `codegen`, and the top-down linker.
#[derive(Debug, Clone)]
pub struct OverlayPlan {
    pub machine_has_boundaries: Vec<bool>,
    pub fn_owner: Vec<OverlayOwner>,
    pub rom_global_owner: Vec<OverlayOwner>,
    pub ext_asm_owner: Vec<OverlayOwner>,
    pub ext_fn_owner: Vec<OverlayOwner>,
    pub blobs: Vec<LoadOpSpec>,
    /// `(machine_id, state_id) -> ordered list of co-resident blob indices in `blobs` (0-based)`
    pub state_blob_indices: HashMap<(u32, u8), Vec<usize>>,
    /// Diagnostic explanation for functions placed in Resident via multi-state LCA
    /// promotion or `pub` pinning when boundary overlays exist.
    pub fn_resident_reasons: HashMap<usize, String>,
}

impl OverlayPlan {
    pub fn has_any_boundaries(&self) -> bool {
        self.machine_has_boundaries.iter().any(|&b| b)
    }

    pub fn is_fn_in_overlay(&self, fn_idx: usize) -> bool {
        self.fn_owner
            .get(fn_idx)
            .is_some_and(|o| *o != OverlayOwner::Resident)
    }

    /// Returns `true` if ROM global `gid` belongs to Resident and should be emitted (skipping
    /// empty unreferenced globals such as cloned-away `#966` originals and unused BCD literals).
    pub fn is_resident_rom_emitted(&self, g: &IrGlobal, gid: usize, is_referenced: bool) -> bool {
        g.in_rom
            && !g.is_extern
            && self.rom_global_owner.get(gid) == Some(&OverlayOwner::Resident)
            && (is_referenced || (!g.init.is_empty() && !g.name.starts_with("__aun_bcd_lit_")))
    }

    /// Returns `true` if `blob_idx` is the primary (first) co-resident blob for its
    /// `(machine_id, state_id)`. Non-spillable state items such as `#[naked]` functions
    /// and `.s` files belong exclusively to the primary blob (#294).
    pub fn is_primary_blob(&self, blob_idx: usize) -> bool {
        let Some(blob) = self.blobs.get(blob_idx) else {
            return false;
        };
        self.state_blob_indices
            .get(&(blob.machine_id, blob.state_id))
            .and_then(|v| v.first())
            .copied()
            == Some(blob_idx)
    }

    pub fn blobs_for_state(&self, mid: u32, sid: u8) -> &[usize] {
        self.state_blob_indices
            .get(&(mid, sid))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn primary_blob_idx(&self, mid: u32, sid: u8) -> Option<usize> {
        self.blobs_for_state(mid, sid).first().copied()
    }

    /// Top-down list of blob indices needed to enter leaf `(mid, to_state)` starting strictly below `lca`.
    pub fn blobs_for_enter_chain(
        &self,
        program: &IrProgram,
        mid: u32,
        lca: Option<u8>,
        to_state: u8,
    ) -> Vec<usize> {
        let mdef = &program.machines[mid as usize];
        let mut out = Vec::new();
        for anc in mdef.ancestors(to_state) {
            let below_lca = lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc));
            if below_lca {
                out.extend_from_slice(self.blobs_for_state(mid, anc));
            }
        }
        out
    }

    /// Removes empty secondary co-resident blobs after bin-packing, renumbering
    /// `blob_id` and rebuilding `state_blob_indices`.
    pub fn prune_empty_secondary_blobs(&mut self) {
        let mut kept = Vec::with_capacity(self.blobs.len());
        let mut new_indices: HashMap<(u32, u8), Vec<usize>> = HashMap::new();
        for blob in self.blobs.drain(..) {
            let key = (blob.machine_id, blob.state_id);
            let is_primary = !new_indices.contains_key(&key);
            if !is_primary
                && blob.fn_ids.is_empty()
                && blob.rom_global_ids.is_empty()
                && blob.ext_asm_indices.is_empty()
            {
                continue;
            }
            let new_bi = kept.len();
            let mut b = blob;
            b.blob_id = new_bi as u8;
            kept.push(b);
            new_indices.entry(key).or_default().push(new_bi);
        }
        self.blobs = kept;
        self.state_blob_indices = new_indices;
    }
}

/// Returns `true` if `fid` is bank-safe to spill into a secondary high-memory code space
/// (e.g., `Stage3High` inside a switchable high window): no bank requirements, no `di`,
/// no `BankEnter`/`BankExit`/`InlineAsm`/`PortOut`, and no direct calls to bank-switching callees.
pub fn is_fn_spillable_to_secondary_space(program: &IrProgram, fid: usize) -> bool {
    let Some(f) = program.functions.get(fid) else {
        return false;
    };
    if f.blocks.is_empty()
        || program.naked_bodies.contains_key(&f.id)
        || !f.requires_banks.is_empty()
        || f.requires_di
        || f.interrupt_source.is_some()
    {
        return false;
    }
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::InlineAsm(_)
                | IrInst::PortOut { .. }
                | IrInst::PortBitOut { .. }
                | IrInst::BankEnter { .. }
                | IrInst::BankExit { .. } => return false,
                IrInst::Call { func: cid, .. } => {
                    if program
                        .functions
                        .get(*cid as usize)
                        .is_some_and(|cf| !cf.requires_banks.is_empty())
                    {
                        return false;
                    }
                }
                IrInst::ExternCall { extern_fn, .. } => {
                    if program
                        .externs
                        .get(*extern_fn as usize)
                        .is_some_and(|ef| !ef.requires_banks.is_empty())
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

/// Returns `true` if ROM `const` global `gid` is bank-safe to spill into a secondary space
/// (not pinned with an explicit `#[space(...)]` attribute and not referenced by any function
/// that executes under non-default bank mapping).
pub fn is_rom_spillable_to_secondary_space(program: &IrProgram, gid: usize) -> bool {
    if program.globals.get(gid).is_some_and(|g| g.space.is_some()) {
        return false;
    }
    for f in &program.functions {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        let mut refs_gid = false;
        let mut switches_bank = !f.requires_banks.is_empty();
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrGlobal { global, .. } if *global as usize == gid => {
                        refs_gid = true;
                    }
                    IrInst::BankEnter { .. } => {
                        switches_bank = true;
                    }
                    _ => {}
                }
            }
        }
        if refs_gid && switches_bank {
            return false;
        }
    }
    true
}

/// Resolves `"App::InGame"`, `"mod::App::InGame::Stage1"`, or an unambiguous `"InGame"` state name.
pub fn resolve_state_name(program: &IrProgram, raw: &str) -> Result<(u32, u8), String> {
    let segs: Vec<&str> = raw.split("::").collect();
    for split in (1..segs.len()).rev() {
        let m_cand = segs[..split].join("::");
        if let Some(mdef) = program.machines.iter().find(|m| m.name == m_cand) {
            let s_cand = segs[split..].join("::");
            if let Some(st) = mdef.states.iter().find(|s| s.name == s_cand) {
                return Ok((mdef.id, st.id));
            }
        }
    }
    let mut matches = Vec::new();
    for mdef in &program.machines {
        if let Some(st) = mdef.states.iter().find(|s| s.name == raw) {
            matches.push((mdef.id, st.id));
        }
    }
    if matches.len() == 1 {
        return Ok(matches[0]);
    }
    if matches.len() > 1 {
        return Err(format!(
            "ambiguous overlay state `{raw}` (qualify as `Machine::{raw}`)"
        ));
    }
    Err(format!(
        "unknown state `{raw}` for external assembly assignment"
    ))
}

fn to_boundary_owner(program: &IrProgram, raw: Option<(u32, u8)>) -> OverlayOwner {
    let Some((mid, sid)) = raw else {
        return OverlayOwner::Resident;
    };
    let mdef = &program.machines[mid as usize];
    match mdef.enclosing_boundary(sid) {
        Some(bid) => OverlayOwner::Boundary(mid, bid),
        None => OverlayOwner::Resident,
    }
}

fn owner_lca(program: &IrProgram, a: OverlayOwner, b: OverlayOwner) -> OverlayOwner {
    match (a, b) {
        (OverlayOwner::Resident, _) | (_, OverlayOwner::Resident) => OverlayOwner::Resident,
        (OverlayOwner::Boundary(ma, sa), OverlayOwner::Boundary(mb, sb)) => {
            if ma != mb {
                return OverlayOwner::Resident;
            }
            let mdef = &program.machines[ma as usize];
            match mdef.lca(sa, sb) {
                Some(lca) => match mdef.enclosing_boundary(lca) {
                    Some(bid) => OverlayOwner::Boundary(ma, bid),
                    None => OverlayOwner::Resident,
                },
                None => OverlayOwner::Resident,
            }
        }
    }
}

/// Returns `true` if `callee_owner` is statically guaranteed live while executing in `caller_owner`.
pub fn owner_visible_from(
    program: &IrProgram,
    callee_owner: OverlayOwner,
    caller_owner: OverlayOwner,
) -> bool {
    match (callee_owner, caller_owner) {
        (OverlayOwner::Resident, _) => true,
        (OverlayOwner::Boundary(_, _), OverlayOwner::Resident) => false,
        (OverlayOwner::Boundary(mc, sc), OverlayOwner::Boundary(mu, su)) => {
            mc == mu && program.machines[mc as usize].is_ancestor(sc, su)
        }
    }
}

/// Extracts `.globl` and label symbol names declared inside a Z80 assembly source snippet.
fn extract_asm_defined_symbols(src: &str) -> HashSet<String> {
    let mut syms = HashSet::new();
    for raw in src.lines() {
        let code = raw.split(';').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        if let Some(rest) = code
            .strip_prefix(".globl")
            .or_else(|| code.strip_prefix(".GLOBL"))
        {
            for tok in rest.split([',', ' ', '\t']).filter(|s| !s.is_empty()) {
                syms.insert(tok.to_string());
            }
            continue;
        }
        if let Some((lhs, _)) = code.split_once(':') {
            let lbl = lhs.trim();
            if !lbl.is_empty() && !lbl.chars().any(char::is_whitespace) {
                syms.insert(lbl.to_string());
            }
        }
    }
    syms
}

/// Partitions all functions, ROM constants, and external `.s` modules across the HSM boundary tree
/// via call-graph LCA propagation, and enforces static cross-overlay call mutual exclusion.
pub fn partition_program(
    program: &IrProgram,
    ext_asms: &[ExternalAsm],
) -> Result<OverlayPlan, String> {
    let n = program.functions.len();
    let mut machine_has_boundaries = vec![false; program.machines.len()];
    for (mid, mdef) in program.machines.iter().enumerate() {
        machine_has_boundaries[mid] = mdef
            .states
            .iter()
            .any(|s| s.swap_boundary || s.overlay_slot.is_some());
    }

    // 1. Resolve external assembly file ownership and map symbol -> external assembly index.
    let mut ext_asm_owner = Vec::with_capacity(ext_asms.len());
    let mut sym_to_ext_asm: HashMap<String, usize> = HashMap::new();
    for (ei, ext) in ext_asms.iter().enumerate() {
        let owner = match &ext.owner_state {
            Some(s) => {
                let raw = resolve_state_name(program, s)?;
                to_boundary_owner(program, Some(raw))
            }
            None => OverlayOwner::Resident,
        };
        ext_asm_owner.push(owner);
        for sym in extract_asm_defined_symbols(&ext.source) {
            sym_to_ext_asm.insert(sym, ei);
        }
    }

    // 2. Resolve each `IrExternFn` owner from `ef.owner_state` and/or its `.s` file membership.
    let mut ext_fn_owner = vec![OverlayOwner::Resident; program.externs.len()];
    for (eid, ef) in program.externs.iter().enumerate() {
        let explicit = to_boundary_owner(program, ef.owner_state);
        let from_file = sym_to_ext_asm
            .get(&ef.name)
            .map(|&idx| ext_asm_owner[idx])
            .unwrap_or(OverlayOwner::Resident);
        match (explicit, from_file) {
            (OverlayOwner::Resident, other) | (other, OverlayOwner::Resident) => {
                ext_fn_owner[eid] = other;
            }
            (a, b) if a == b => {
                ext_fn_owner[eid] = a;
            }
            (a, b) => {
                return Err(format!(
                    "conflicting overlay ownership for extern `{}`: attribute says {:?} while assembly file belongs to {:?}",
                    ef.name, a, b
                ));
            }
        }
    }

    // 3. Collect explicit function owners (`on <State>` or `#[overlay(State)] fn`) and roots.
    let mut swap_and_load_fns: HashSet<&str> = HashSet::new();
    if let Some(target) = &program.target {
        if let Some(ref swap_fn) = target.on_swap_fn {
            swap_and_load_fns.insert(swap_fn.as_str());
        }
        for slot in &target.overlay_slots {
            if let Some(ref lfn) = slot.load_fn {
                swap_and_load_fns.insert(lfn.as_str());
            }
        }
    }
    let mut addr_taken_fns: HashSet<usize> = HashSet::new();
    for f in &program.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::AddrFn {
                    target: IrFnTarget::Fn(fid),
                    ..
                } = inst
                {
                    addr_taken_fns.insert(*fid as usize);
                }
            }
        }
    }

    let mut pinned = vec![false; n];
    let mut fn_owner_opt: Vec<Option<OverlayOwner>> = vec![None; n];
    for (i, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            fn_owner_opt[i] = Some(OverlayOwner::Resident);
            pinned[i] = true;
            continue;
        }
        let is_hard_resident_root = f.name == "main"
            || program.entry_fn == Some(f.id)
            || f.is_isr_root()
            || swap_and_load_fns.contains(f.name.as_str())
            || addr_taken_fns.contains(&i);
        if is_hard_resident_root {
            fn_owner_opt[i] = Some(OverlayOwner::Resident);
            pinned[i] = true;
            continue;
        }
        if let Some((mid, sid)) = f.owner_state {
            let b = to_boundary_owner(program, Some((mid, sid)));
            fn_owner_opt[i] = Some(b);
            if b != OverlayOwner::Resident {
                pinned[i] = true;
            }
            continue;
        } else if let Some((ref slot_name, ref state_name)) = f.overlay_state {
            // Legacy overlay_state fallback
            let mut found = OverlayOwner::Resident;
            for (mid, mdef) in program.machines.iter().enumerate() {
                if let Some(st) = mdef
                    .states
                    .iter()
                    .find(|s| s.name == *state_name && s.overlay_slot.as_deref() == Some(slot_name))
                {
                    found = OverlayOwner::Boundary(mid as u32, st.id);
                    break;
                }
            }
            fn_owner_opt[i] = Some(found);
            if found != OverlayOwner::Resident {
                pinned[i] = true;
            }
            continue;
        }
        if f.is_pub || f.export_name.is_some() {
            fn_owner_opt[i] = Some(OverlayOwner::Resident);
            pinned[i] = true;
            continue;
        }
    }

    // 4. Propagate owners down direct Call / inline StateTransition / inline StateDispatch edges via LCA.
    for _ in 0..=n.saturating_mul(2).max(8) {
        let mut changed = false;
        for (u, f) in program.functions.iter().enumerate() {
            if f.is_test || f.blocks.is_empty() {
                continue;
            }
            let Some(u_owner) = fn_owner_opt[u] else {
                continue;
            };
            let mut propagate_to = |v: usize| {
                if v >= n || pinned[v] {
                    return;
                }
                let next = match fn_owner_opt[v] {
                    None => u_owner,
                    Some(prev) => owner_lca(program, prev, u_owner),
                };
                if fn_owner_opt[v] != Some(next) {
                    fn_owner_opt[v] = Some(next);
                    changed = true;
                }
            };
            for bb in &f.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::Call { func: v, .. } => propagate_to(*v as usize),
                        IrInst::StateTransition {
                            machine_id,
                            from_state,
                            to_state,
                            ..
                        } if !machine_has_boundaries[*machine_id as usize] => {
                            let mdef = &program.machines[*machine_id as usize];
                            if let Some(enter_fn) = mdef.states[*to_state as usize].on_enter {
                                propagate_to(enter_fn as usize);
                            }
                            if let Some(from) = from_state
                                && let Some(exit_fn) = mdef.states[*from as usize].on_exit
                            {
                                propagate_to(exit_fn as usize);
                            }
                        }
                        IrInst::StateDispatch {
                            machine_id, method, ..
                        } if !machine_has_boundaries[*machine_id as usize] => {
                            let mdef = &program.machines[*machine_id as usize];
                            for st in &mdef.states {
                                if let Some(&fid) = st.methods.get(method) {
                                    propagate_to(fid as usize);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let fn_owner: Vec<OverlayOwner> = fn_owner_opt
        .into_iter()
        .map(|o| o.unwrap_or(OverlayOwner::Resident))
        .collect();

    // 5. Verify static mutual exclusion on all direct Call and ExternCall edges.
    for (u, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        let u_owner = fn_owner[u];
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::Call { func: v, .. } => {
                        let vi = *v as usize;
                        if vi < n {
                            let v_owner = fn_owner[vi];
                            // Direct calls from Resident or an ancestor `#[swap_boundary]` to a
                            // descendant state's methods (`owner_state.is_some()`) are only
                            // emitted by the compiler inside narrowed `match G { B(s) => s.m() }`
                            // arms where state `B` (and all of its ancestors) are statically
                            // proven active and loaded (#820, #840).
                            let narrowed_ancestor_dispatch =
                                program.functions[vi].owner_state.is_some()
                                    && owner_visible_from(program, u_owner, v_owner);
                            if !narrowed_ancestor_dispatch
                                && !owner_visible_from(program, v_owner, u_owner)
                            {
                                return Err(format!(
                                    "illegal cross-overlay call from `{}` ({}) to `{}` ({})",
                                    f.name,
                                    fmt_owner(program, u_owner),
                                    program.functions[vi].name,
                                    fmt_owner(program, v_owner),
                                ));
                            }
                        }
                    }
                    IrInst::ExternCall { extern_fn, .. } => {
                        let ei = *extern_fn as usize;
                        if ei < ext_fn_owner.len() {
                            let e_owner = ext_fn_owner[ei];
                            if !owner_visible_from(program, e_owner, u_owner) {
                                return Err(format!(
                                    "illegal cross-overlay extern call from `{}` ({}) to `{}` ({})",
                                    f.name,
                                    fmt_owner(program, u_owner),
                                    program.externs[ei].name,
                                    fmt_owner(program, e_owner),
                                ));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // 6. Partition ROM constants / strings by explicit `#[overlay(State)]` owner and LCA across
    //    referencing functions (including `asm!("{CONST}")` symbol references, #405).
    let mut rom_global_owner_opt: Vec<Option<OverlayOwner>> = vec![None; program.globals.len()];
    let mut rom_sym_to_gid: HashMap<&str, usize> = HashMap::new();
    for (gid, g) in program.globals.iter().enumerate() {
        if g.in_rom && !g.is_extern {
            if let Some((mid, sid)) = g.owner_state {
                let b = to_boundary_owner(program, Some((mid, sid)));
                if b != OverlayOwner::Resident {
                    rom_global_owner_opt[gid] = Some(b);
                }
            }
            rom_sym_to_gid.insert(g.name.as_str(), gid);
            if let Some(ref exp) = g.export_name {
                rom_sym_to_gid.insert(exp.as_str(), gid);
            }
        }
    }
    let mut record_rom_ref = |gid: usize, u_owner: OverlayOwner| {
        if gid < program.globals.len()
            && program.globals[gid].in_rom
            && !program.globals[gid].is_extern
        {
            let next = match rom_global_owner_opt[gid] {
                None => u_owner,
                Some(prev) => owner_lca(program, prev, u_owner),
            };
            rom_global_owner_opt[gid] = Some(next);
        }
    };
    for (u, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        let u_owner = fn_owner[u];
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrGlobal { global, .. } => {
                        record_rom_ref(*global as usize, u_owner);
                    }
                    IrInst::InlineAsm(asm) if !rom_sym_to_gid.is_empty() => {
                        for tok in asm
                            .template
                            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        {
                            if let Some(&gid) = rom_sym_to_gid.get(tok) {
                                record_rom_ref(gid, u_owner);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if !rom_sym_to_gid.is_empty() {
        for (&eid, body) in &program.naked_bodies {
            let Some(&u_owner) = ext_fn_owner.get(eid as usize) else {
                continue;
            };
            for tok in body
                .template
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            {
                if let Some(&gid) = rom_sym_to_gid.get(tok) {
                    record_rom_ref(gid, u_owner);
                }
            }
        }
    }
    let rom_global_owner: Vec<OverlayOwner> = rom_global_owner_opt
        .into_iter()
        .map(|o| o.unwrap_or(OverlayOwner::Resident))
        .collect();

    // 7. Build deterministic DFS-ordered overlay blobs for every boundary state that either uses
    //    legacy `#[overlay(Slot)]` or owns at least one function / ROM const / external `.s`.
    let primary_space_name = program
        .target
        .as_ref()
        .and_then(|t| t.spaces.first().map(|s| s.name.clone()))
        .unwrap_or_else(|| "MainRam".to_string());

    let mut blobs = Vec::new();
    let mut state_blob_indices: HashMap<(u32, u8), Vec<usize>> = HashMap::new();
    for (mid_usize, mdef) in program.machines.iter().enumerate() {
        let mid = mid_usize as u32;
        for st in &mdef.states {
            if !(st.swap_boundary || st.overlay_slot.is_some()) {
                continue;
            }
            let target_owner = OverlayOwner::Boundary(mid, st.id);
            let fn_ids: Vec<usize> = (0..n)
                .filter(|&i| {
                    !program.functions[i].is_test
                        && !program.functions[i].blocks.is_empty()
                        && fn_owner[i] == target_owner
                })
                .collect();
            let rom_global_ids: Vec<usize> = (0..program.globals.len())
                .filter(|&gid| {
                    program.globals[gid].in_rom
                        && !program.globals[gid].is_extern
                        && rom_global_owner[gid] == target_owner
                })
                .collect();
            let ext_asm_indices: Vec<usize> = (0..ext_asm_owner.len())
                .filter(|&ei| ext_asm_owner[ei] == target_owner)
                .collect();

            if st.overlay_slot.is_none()
                && fn_ids.is_empty()
                && rom_global_ids.is_empty()
                && ext_asm_indices.is_empty()
            {
                continue;
            }

            let slot_def = st.overlay_slot.as_ref().and_then(|slot_name| {
                program
                    .target
                    .as_ref()
                    .and_then(|t| t.overlay_slots.iter().find(|s| &s.name == slot_name))
            });
            let space_name = st
                .code_space
                .clone()
                .or_else(|| slot_def.and_then(|s| s.space.clone()))
                .unwrap_or_else(|| primary_space_name.clone());
            let space_id = program
                .target
                .as_ref()
                .and_then(|t| t.space_id(&space_name))
                .unwrap_or(0);
            let origin_hint = slot_def.map(|s| (s.start, s.end));
            let load_fn = slot_def.and_then(|s| s.load_fn.clone());
            let blob_id = blobs.len() as u8;
            let parent_state_id = st.parent.and_then(|p| mdef.enclosing_boundary(p));
            state_blob_indices
                .entry((mid, st.id))
                .or_default()
                .push(blobs.len());
            let primary_rom_global_ids: Vec<usize> = rom_global_ids
                .iter()
                .copied()
                .filter(|&gid| {
                    program.globals[gid]
                        .space
                        .as_ref()
                        .is_none_or(|sp| !st.extra_code_spaces.contains(sp))
                })
                .collect();
            blobs.push(LoadOpSpec {
                blob_id,
                machine_id: mid,
                state_id: st.id,
                state_name: st.name.clone(),
                space_name,
                space_id,
                origin_hint,
                slot_name: st.overlay_slot.clone(),
                load_fn,
                fn_ids,
                rom_global_ids: primary_rom_global_ids,
                ext_asm_indices,
                parent_state_id,
            });
            // Emit co-resident secondary segment blobs for `#[swap_boundary(Space1, Space2, ...)]` (#69).
            for extra_sp in &st.extra_code_spaces {
                let extra_sp_id = program
                    .target
                    .as_ref()
                    .and_then(|t| t.space_id(extra_sp))
                    .unwrap_or(0);
                let extra_blob_id = blobs.len() as u8;
                let extra_rom_global_ids: Vec<usize> = rom_global_ids
                    .iter()
                    .copied()
                    .filter(|&gid| program.globals[gid].space.as_deref() == Some(extra_sp.as_str()))
                    .collect();
                state_blob_indices
                    .entry((mid, st.id))
                    .or_default()
                    .push(blobs.len());
                blobs.push(LoadOpSpec {
                    blob_id: extra_blob_id,
                    machine_id: mid,
                    state_id: st.id,
                    state_name: st.name.clone(),
                    space_name: extra_sp.clone(),
                    space_id: extra_sp_id,
                    origin_hint: None,
                    slot_name: None,
                    load_fn: None,
                    fn_ids: Vec::new(),
                    rom_global_ids: extra_rom_global_ids,
                    ext_asm_indices: Vec::new(),
                    parent_state_id,
                });
            }
        }
    }

    // Record why non-root functions landed in Resident (multi-state LCA callers or `pub` pinning)
    // for `--memory-report` and E006 overflow diagnostics.
    let mut fn_resident_reasons: HashMap<usize, String> = HashMap::new();
    if machine_has_boundaries.iter().any(|&b| b) {
        let mut caller_owners: Vec<std::collections::BTreeSet<String>> =
            vec![std::collections::BTreeSet::new(); n];
        for (u, f) in program.functions.iter().enumerate() {
            if f.is_test || f.blocks.is_empty() {
                continue;
            }
            let u_lbl = fmt_owner(program, fn_owner[u]);
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let IrInst::Call { func: v, .. } = inst {
                        let vi = *v as usize;
                        if vi < n && vi != u {
                            caller_owners[vi].insert(u_lbl.clone());
                        }
                    }
                }
            }
        }
        for (i, f) in program.functions.iter().enumerate() {
            if f.is_test
                || f.blocks.is_empty()
                || fn_owner[i] != OverlayOwner::Resident
                || f.name == "main"
                || program.entry_fn == Some(f.id)
                || f.export_name.is_some()
                || f.is_isr_root()
                || swap_and_load_fns.contains(f.name.as_str())
            {
                continue;
            }
            let callers: Vec<&String> = caller_owners[i].iter().collect();
            if callers.is_empty() {
                continue;
            }
            let has_boundary_caller = callers.iter().any(|c| c.as_str() != "Resident");
            if !has_boundary_caller {
                continue;
            }
            let list = callers
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            if f.is_pub && callers.len() == 1 {
                fn_resident_reasons
                    .insert(i, format!("pinned by `pub`; only called from [{list}]"));
            } else if callers.len() >= 2 {
                fn_resident_reasons.insert(i, format!("LCA of [{list}]"));
            }
        }
    }

    Ok(OverlayPlan {
        machine_has_boundaries,
        fn_owner,
        rom_global_owner,
        ext_asm_owner,
        ext_fn_owner,
        blobs,
        state_blob_indices,
        fn_resident_reasons,
    })
}

fn fmt_owner(program: &IrProgram, owner: OverlayOwner) -> String {
    match owner {
        OverlayOwner::Resident => "Resident".to_string(),
        OverlayOwner::Boundary(mid, sid) => {
            let mdef = &program.machines[mid as usize];
            format!("{}::{}", mdef.name, mdef.states[sid as usize].name)
        }
    }
}

/// Clones unowned internal helpers called from incomparable `#[swap_boundary]` overlays
/// (`LCA(S) ∉ S`) into the minimal covering subset of calling boundaries in fixed-point order,
/// avoiding unrequested LCA hoisting of code and Uchiguri frame RAM into Resident or non-calling
/// parent overlays (#848).
///
/// Helpers with a single minimum ancestor caller (`P ∈ S`, including `Resident ∈ S`), explicit
/// `#[overlay(Machine::State)]` / state-owned functions, and single-address-required functions
/// (`pub`, ISR, `#[entry]`, `#[export]`, `AddrFn`, or inline-asm/naked call targets) are
/// never cloned.
pub fn clone_overlay_helpers(program: &mut IrProgram) -> usize {
    if !program.machines.iter().any(|m| {
        m.states
            .iter()
            .any(|s| s.swap_boundary || s.overlay_slot.is_some())
    }) {
        return 0;
    }

    let Ok(plan) = partition_program(program, &[]) else {
        return 0;
    };
    let mut fn_owner = plan.fn_owner;

    // Collect single-address-required functions: `AddrFn` targets and inline-asm / `#[naked]` targets.
    let mut pinned: HashSet<usize> = HashSet::new();
    for func in &program.functions {
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrFn {
                        target: IrFnTarget::Fn(cid),
                        ..
                    } => {
                        pinned.insert(*cid as usize);
                    }
                    IrInst::InlineAsm(asm) => {
                        let scan = crate::call_graph::scan_asm_call_targets(program, &asm.template);
                        pinned.extend(scan.callees);
                    }
                    _ => {}
                }
            }
        }
    }
    for body in program.naked_bodies.values() {
        let scan = crate::call_graph::scan_asm_call_targets(program, &body.template);
        pinned.extend(scan.callees);
    }

    // Build direct call-graph adjacency (`callers_of` and `callees_of`).
    let mut callers_of: Vec<HashSet<usize>> = vec![HashSet::new(); program.functions.len()];
    let mut callees_of: Vec<HashSet<usize>> = vec![HashSet::new(); program.functions.len()];
    for (fi, func) in program.functions.iter().enumerate() {
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::Call { func: cid, .. } = inst {
                    let c = *cid as usize;
                    if c < program.functions.len() {
                        callers_of[c].insert(fi);
                        callees_of[fi].insert(c);
                    }
                }
            }
        }
    }

    let is_clonable = |prog: &IrProgram, pinned: &HashSet<usize>, fi: usize| -> bool {
        let Some(f) = prog.functions.get(fi) else {
            return false;
        };
        !f.is_pub
            && !f.is_test
            && !f.blocks.is_empty()
            && f.owner_state.is_none()
            && f.export_name.is_none()
            && !f.is_isr_root()
            && prog.entry_fn != Some(fi as u32)
            && !pinned.contains(&fi)
    };

    let orig_fn_count = program.functions.len();
    // Fixed-point loop: process unowned helpers whenever all their external callers have resolved
    // to overlay boundaries, so chains (e.g. `r2p_load -> r2p_put_line -> gvram_put_row`) clone
    // cleanly regardless of declaration / `fn_id` order.
    loop {
        let mut changed = false;
        for fi in 0..orig_fn_count {
            if !is_clonable(program, &pinned, fi) {
                continue;
            }
            let ext_callers: Vec<usize> = callers_of[fi]
                .iter()
                .copied()
                .filter(|&c| c != fi)
                .collect();
            if ext_callers.is_empty() {
                continue;
            }

            let mut boundaries: std::collections::BTreeSet<(u32, u8)> =
                std::collections::BTreeSet::new();
            let mut has_resident_caller = false;
            for &c in &ext_callers {
                match fn_owner.get(c).copied().unwrap_or(OverlayOwner::Resident) {
                    OverlayOwner::Resident => {
                        has_resident_caller = true;
                        break;
                    }
                    OverlayOwner::Boundary(mid, sid) => {
                        boundaries.insert((mid, sid));
                    }
                }
            }
            if has_resident_caller || boundaries.is_empty() {
                continue;
            }

            // Minimal covering subset of `S`: drop any `(mid, sid)` covered by an ancestor in `S`.
            let minimal_cover: Vec<(u32, u8)> = boundaries
                .iter()
                .copied()
                .filter(|&(mid, sid)| {
                    let Some(mdef) = program.machines.get(mid as usize) else {
                        return true;
                    };
                    !boundaries.iter().any(|&(amid, asid)| {
                        amid == mid && asid != sid && mdef.is_ancestor(asid, sid)
                    })
                })
                .collect();

            if minimal_cover.len() == 1 {
                // Single minimum ancestor `P ∈ S`: no cloning needed; tighten `fn_owner[fi]` so
                // downstream callees observe `fi` as owned by `P` instead of Resident.
                let target_owner = OverlayOwner::Boundary(minimal_cover[0].0, minimal_cover[0].1);
                if fn_owner[fi] != target_owner {
                    fn_owner[fi] = target_owner;
                    changed = true;
                }
                continue;
            }

            // `LCA(S) ∉ S` (incomparable boundaries): clone `fi` once per minimal covering boundary.
            let mut clone_for_boundary: HashMap<(u32, u8), u32> = HashMap::new();
            let orig_u32 = fi as u32;
            for &(mid, sid) in &minimal_cover {
                let new_id = program.functions.len() as u32;
                clone_for_boundary.insert((mid, sid), new_id);
                let mut cloned = program.functions[fi].clone();
                cloned.id = new_id;
                cloned.name = format!("{}__ovlclone_{mid}_{sid}", cloned.name);
                cloned.overlay_state = None;
                cloned.export_name = None;
                program.functions.push(cloned);
                fn_owner.push(OverlayOwner::Boundary(mid, sid));
                callers_of.push(HashSet::new());
                callees_of.push(HashSet::new());

                // Rewrite self-calls and record outgoing call-graph edges for the new clone.
                let new_idx = new_id as usize;
                for bb in &mut program.functions[new_idx].blocks {
                    for inst in &mut bb.insts {
                        if let IrInst::Call { func: cid, .. } = inst {
                            if *cid == orig_u32 {
                                *cid = new_id;
                            }
                            let c = *cid as usize;
                            if c < callers_of.len() {
                                callers_of[c].insert(new_idx);
                                callees_of[new_idx].insert(c);
                            }
                        }
                    }
                }
            }

            // Rewrite each external caller to invoke its covering boundary's clone.
            for &caller_idx in &ext_callers {
                let OverlayOwner::Boundary(cmid, csid) = fn_owner[caller_idx] else {
                    continue;
                };
                let Some(&mapped) = minimal_cover
                    .iter()
                    .find(|&&(mid, sid)| {
                        mid == cmid
                            && program
                                .machines
                                .get(mid as usize)
                                .is_some_and(|m| m.is_ancestor(sid, csid))
                    })
                    .and_then(|key| clone_for_boundary.get(key))
                else {
                    continue;
                };
                for bb in &mut program.functions[caller_idx].blocks {
                    for inst in &mut bb.insts {
                        if let IrInst::Call { func: cid, .. } = inst
                            && *cid == orig_u32
                        {
                            *cid = mapped;
                            callers_of[fi].remove(&caller_idx);
                            callees_of[caller_idx].remove(&fi);
                            callers_of[mapped as usize].insert(caller_idx);
                            callees_of[caller_idx].insert(mapped as usize);
                        }
                    }
                }
            }

            // Clear the original dead body so Resident/LCA pays 0 bytes of code and RAM.
            let old_callees: Vec<usize> = callees_of[fi].drain().collect();
            for c in old_callees {
                callers_of[c].remove(&fi);
            }
            let orig = &mut program.functions[fi];
            orig.blocks.clear();
            orig.locals.clear();
            orig.param_count = 0;
            orig.next_val = 0;
            changed = true;
        }
        if !changed {
            break;
        }
    }

    // Symmetric minimal-cover cloning for unowned internal ROM `const` globals (#966):
    // When a private unowned ROM table (`owner_state == None`) is referenced exclusively from
    // incomparable sibling boundaries (`LCA(S) ∉ S`), clone it per minimal covering boundary so
    // the parent overlay / Resident pays 0 bytes while explicit `owner_state` (#849), `pub const`,
    // `#[export]`, and raw-asm-referenced tables keep a single shared copy.
    clone_overlay_rom_consts(program, &fn_owner);
    program.functions.len().saturating_sub(orig_fn_count)
}

fn clone_overlay_rom_consts(program: &mut IrProgram, fn_owner: &[OverlayOwner]) {
    let orig_global_count = program.globals.len();
    if orig_global_count == 0 {
        return;
    }

    // Pin ROM globals referenced by raw symbol name in InlineAsm or `#[naked]` bodies.
    let mut rom_sym_to_gid: HashMap<String, usize> = HashMap::new();
    for (gid, g) in program.globals.iter().enumerate() {
        if g.in_rom && !g.is_extern {
            rom_sym_to_gid.insert(g.name.clone(), gid);
            if let Some(ref exp) = g.export_name {
                rom_sym_to_gid.insert(exp.clone(), gid);
            }
        }
    }
    let mut asm_pinned: HashSet<usize> = HashSet::new();
    if !rom_sym_to_gid.is_empty() {
        for f in &program.functions {
            if f.is_test || f.blocks.is_empty() {
                continue;
            }
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let IrInst::InlineAsm(asm) = inst {
                        for tok in asm
                            .template
                            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        {
                            if let Some(&gid) = rom_sym_to_gid.get(tok) {
                                asm_pinned.insert(gid);
                            }
                        }
                    }
                }
            }
        }
        for body in program.naked_bodies.values() {
            for tok in body
                .template
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            {
                if let Some(&gid) = rom_sym_to_gid.get(tok) {
                    asm_pinned.insert(gid);
                }
            }
        }
    }

    // Collect live referencing functions per global via `IrInst::AddrGlobal`.
    let mut referrers_of: Vec<std::collections::BTreeSet<usize>> =
        vec![std::collections::BTreeSet::new(); orig_global_count];
    for (fi, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::AddrGlobal { global, .. } = inst {
                    let g = *global as usize;
                    if g < orig_global_count {
                        referrers_of[g].insert(fi);
                    }
                }
            }
        }
    }

    for (gid, referrers) in referrers_of.iter().enumerate() {
        let g = &program.globals[gid];
        if !g.in_rom
            || g.is_extern
            || g.is_pub
            || g.owner_state.is_some()
            || g.export_name.is_some()
            || g.export_asm_layout.is_some()
            || g.fixed_addr.is_some()
            || g.init.is_empty()
            || asm_pinned.contains(&gid)
            || referrers.is_empty()
        {
            continue;
        }

        let mut boundaries: std::collections::BTreeSet<(u32, u8)> =
            std::collections::BTreeSet::new();
        let mut has_resident_ref = false;
        for &fi in referrers {
            match fn_owner.get(fi).copied().unwrap_or(OverlayOwner::Resident) {
                OverlayOwner::Resident => {
                    has_resident_ref = true;
                    break;
                }
                OverlayOwner::Boundary(mid, sid) => {
                    boundaries.insert((mid, sid));
                }
            }
        }
        if has_resident_ref || boundaries.is_empty() {
            continue;
        }

        // Minimal covering subset of `S`: drop any `(mid, sid)` covered by an ancestor in `S`.
        let minimal_cover: Vec<(u32, u8)> = boundaries
            .iter()
            .copied()
            .filter(|&(mid, sid)| {
                let Some(mdef) = program.machines.get(mid as usize) else {
                    return true;
                };
                !boundaries
                    .iter()
                    .any(|&(amid, asid)| amid == mid && asid != sid && mdef.is_ancestor(asid, sid))
            })
            .collect();

        if minimal_cover.len() <= 1 {
            continue;
        }

        // `LCA(S) ∉ S` (incomparable boundaries): clone `gid` once per minimal covering boundary.
        let mut clone_for_boundary: HashMap<(u32, u8), u32> = HashMap::new();
        let orig_u32 = gid as u32;
        for &(mid, sid) in &minimal_cover {
            let new_gid = program.globals.len() as u32;
            clone_for_boundary.insert((mid, sid), new_gid);
            let mut cloned = program.globals[gid].clone();
            cloned.name = format!("{}__ovlclone_{mid}_{sid}", cloned.name);
            cloned.export_name = None;
            program.globals.push(cloned);
        }

        for &fi in referrers {
            let OverlayOwner::Boundary(fmid, fsid) = fn_owner[fi] else {
                continue;
            };
            let Some(&mapped) = minimal_cover
                .iter()
                .find(|&&(mid, sid)| {
                    mid == fmid
                        && program
                            .machines
                            .get(mid as usize)
                            .is_some_and(|m| m.is_ancestor(sid, fsid))
                })
                .and_then(|key| clone_for_boundary.get(key))
            else {
                continue;
            };
            for bb in &mut program.functions[fi].blocks {
                for inst in &mut bb.insts {
                    if let IrInst::AddrGlobal { global, .. } = inst
                        && *global == orig_u32
                    {
                        *global = mapped;
                    }
                }
            }
        }

        // Clear the dead original ROM bytes so Resident pays 0 bytes even when whole-program
        // DCE is disabled (whole-program DCE removes the unreferenced global entirely).
        program.globals[gid].init.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue294_naked_and_empty_fns_are_not_spillable() {
        let mut prog = IrProgram::default();
        prog.functions.push(IrFunction {
            id: 0,
            name: "naked_stub".into(),
            locals: vec![],
            param_count: 0,
            ret_ty: IrType::Unit,
            blocks: vec![],
            next_val: 0,
            is_pub: false,
            is_test: false,
            expected_panic: None,
            is_hot: false,
            inline_hint: InlineHint::default(),
            export_name: None,
            is_reentrant: false,
            requires_banks: vec![],
            requires_di: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
            cycle_budget: None,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            loop_bounds: HashMap::new(),
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            ..Default::default()
        });
        prog.naked_bodies.insert(
            0,
            NakedAsmBody {
                template: "ret".into(),
                is_pub: false,
                export_name: None,
            },
        );
        assert!(
            !is_fn_spillable_to_secondary_space(&prog, 0),
            "issue #294: empty-block / naked functions must not be spillable to secondary spaces"
        );
    }

    #[test]
    fn issue586_space_pinned_rom_global_not_spillable() {
        let mut prog = IrProgram::default();
        prog.globals.push(IrGlobal {
            name: "PINNED_MASK".into(),
            ty: IrType::Array {
                elem: Box::new(IrType::Int(IntType::U8)),
                len: 4,
            },
            is_pub: false,
            mutable: false,
            in_rom: true,
            volatile: false,
            fixed_addr: None,
            is_extern: false,
            align: 1,
            soa: false,
            space: Some("MainRam".into()),
            owner_state: None,
            owned_by_irq: None,
            export_name: None,
            zero_on_enter: false,
            export_asm_layout: None,
            init: vec![1, 2, 3, 4],
        });
        prog.globals.push(IrGlobal {
            name: "UNPINNED_LUT".into(),
            ty: IrType::Array {
                elem: Box::new(IrType::Int(IntType::U8)),
                len: 4,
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
            init: vec![5, 6, 7, 8],
        });
        assert!(
            !is_rom_spillable_to_secondary_space(&prog, 0),
            "issue #586: #[space(...)] ROM global must not spill to secondary space"
        );
        assert!(
            is_rom_spillable_to_secondary_space(&prog, 1),
            "issue #586: unpinned ROM global remains spillable to secondary space"
        );
    }

    #[test]
    fn issue966_unowned_rom_const_cloned_per_minimal_cover_while_owned_and_pub_stay_shared() {
        let make_state =
            |id: u8, name: &str, parent: Option<u8>, is_leaf: bool, sb: bool| StateDef {
                id,
                name: name.into(),
                parent,
                is_leaf,
                initial_child: None,
                leaf_range: (id, id),
                fields: vec![],
                size: 0,
                on_enter: None,
                on_exit: None,
                methods: HashMap::new(),
                overlay_slot: None,
                swap_boundary: sb,
                code_space: None,
                extra_code_spaces: vec![],
            };
        let mut prog = IrProgram::default();
        prog.machines.push(MachineDef {
            id: 0,
            name: "Game".into(),
            strict_transitions: false,
            smc: false,
            shared_fields: vec![],
            initial_state: 2,
            transitions: vec![],
            tag_offset: 0,
            payload_offset: 2,
            total_size: 2,
            states: vec![
                make_state(0, "Root", None, false, false),
                make_state(1, "Play", Some(0), false, true),
                make_state(2, "Stage5A", Some(1), true, true),
                make_state(3, "Stage5B", Some(1), true, true),
            ],
        });

        let arr_ty = IrType::Array {
            elem: Box::new(IrType::Int(IntType::U8)),
            len: 4,
        };
        let make_rom = |name: &str, is_pub: bool, owner_state: Option<(u32, u8)>| IrGlobal {
            name: name.into(),
            ty: arr_ty.clone(),
            is_pub,
            mutable: false,
            in_rom: true,
            volatile: false,
            fixed_addr: None,
            is_extern: false,
            align: 256,
            soa: false,
            space: None,
            owner_state,
            owned_by_irq: None,
            export_name: None,
            zero_on_enter: false,
            export_asm_layout: None,
            init: vec![1, 2, 3, 4],
        };
        // 0: unowned private ROM table -> should clone into Stage5A and Stage5B (0B in Play)
        prog.globals.push(make_rom("STAR_LUT", false, None));
        // 1: explicit parent-owned ROM table (#849) -> must stay single copy in Play
        prog.globals
            .push(make_rom("PLAY_SHARED_LUT", false, Some((0, 1))));
        // 2: pub ROM table -> must stay single copy (not cloned)
        prog.globals.push(make_rom("PUB_LUT", true, None));

        let u8t = IrType::Int(IntType::U8);
        // fn shared_helper() -> u8: reads STAR_LUT, PLAY_SHARED_LUT, PUB_LUT
        let helper = IrFunction {
            id: 0,
            name: "shared_helper".into(),
            ret_ty: u8t.clone(),
            next_val: 6,
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::AddrGlobal { dst: 0, global: 0 },
                    IrInst::LoadPtr {
                        dst: 1,
                        addr: 0,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::AddrGlobal { dst: 2, global: 1 },
                    IrInst::LoadPtr {
                        dst: 3,
                        addr: 2,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::AddrGlobal { dst: 4, global: 2 },
                    IrInst::LoadPtr {
                        dst: 5,
                        addr: 4,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                ],
                term: Terminator::Return(Some(1)),
            }],
            ..Default::default()
        };
        let make_stage_fn = |id: u32, name: &str, sid: u8| IrFunction {
            id,
            name: name.into(),
            ret_ty: u8t.clone(),
            owner_state: Some((0, sid)),
            next_val: 1,
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![IrInst::Call {
                    dst: Some(0),
                    func: 0,
                    args: vec![],
                    site_id: None,
                }],
                term: Terminator::Return(Some(0)),
            }],
            ..Default::default()
        };
        prog.functions.push(helper);
        prog.functions.push(make_stage_fn(1, "stage5a_tick", 2));
        prog.functions.push(make_stage_fn(2, "stage5b_tick", 3));

        clone_overlay_helpers(&mut prog);
        let plan = partition_program(&prog, &[]).expect("partition must succeed");

        // STAR_LUT (gid 0) was cloned into Stage5A (0, 2) and Stage5B (0, 3) with align preserved.
        assert!(prog.globals[0].init.is_empty());
        let clone_a = prog
            .globals
            .iter()
            .position(|g| g.name == "STAR_LUT__ovlclone_0_2")
            .expect("Stage5A clone of STAR_LUT");
        let clone_b = prog
            .globals
            .iter()
            .position(|g| g.name == "STAR_LUT__ovlclone_0_3")
            .expect("Stage5B clone of STAR_LUT");
        assert_eq!(prog.globals[clone_a].align, 256);
        assert_eq!(prog.globals[clone_b].align, 256);
        assert_eq!(plan.rom_global_owner[clone_a], OverlayOwner::Boundary(0, 2));
        assert_eq!(plan.rom_global_owner[clone_b], OverlayOwner::Boundary(0, 3));
        // PLAY_SHARED_LUT (gid 1) and PUB_LUT (gid 2) were NOT cloned and stay in Play (LCA).
        assert_eq!(plan.rom_global_owner[1], OverlayOwner::Boundary(0, 1));
        assert_eq!(plan.rom_global_owner[2], OverlayOwner::Boundary(0, 1));
        assert!(
            !prog
                .globals
                .iter()
                .any(|g| g.name.starts_with("PLAY_SHARED_LUT__ovlclone"))
        );
        assert!(
            !prog
                .globals
                .iter()
                .any(|g| g.name.starts_with("PUB_LUT__ovlclone"))
        );
    }
}
