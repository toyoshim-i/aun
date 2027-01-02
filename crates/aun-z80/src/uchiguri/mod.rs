//! *Uchiguri* v1: Call-graph static RAM overlay allocator.

use aun_ir::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct GlobalRamEntry {
    pub global_id: u32,
    pub name: String,
    pub addr: u16,
    pub size: u16,
    pub space: Option<String>,
    pub owner_state: Option<String>,
}

#[derive(Debug, Clone)]
pub struct FnRamFrame {
    pub func_id: u32,
    pub name: String,
    pub locals_base: u16,
    pub locals_size: u16,
    pub scratch_base: u16,
    pub scratch_size: u16,
    /// Filled from final-code analysis after emission; allocation never estimates it.
    pub stack_depth: Option<u16>,
}

#[derive(Debug, Clone)]
pub struct RamLayout {
    pub ram_base: u16,
    pub init_ram_end: u16,
    pub overlay_base: u16,
    pub ram_end: u16,
    pub init_bytes: Vec<u8>,
    pub global_addrs: Arc<HashMap<u32, u16>>,
    /// `(func_id, slot_id) -> fixed RAM address`
    pub slot_addrs: HashMap<(u32, SlotId), u16>,
    pub global_entries: Vec<GlobalRamEntry>,
    pub fn_frames: Vec<FnRamFrame>,
    pub machine_stage_addr: Option<u16>,
    /// Per-`#[swap_boundary]` primary-space RAM regions `(machine_id, state_id) -> (ram_base, ram_end_excl)` (#778).
    /// Placed downward from each boundary's window ceiling (`ram_base` for top-level boundaries,
    /// or `parent_boundary_ram_base` for nested child boundaries) so sibling overlays never shrink
    /// each other's shared code+RAM window.
    pub boundary_ram_regions: HashMap<(u32, u8), (u16, u16)>,
}

use aun_ir::call_graph::{
    AddrTakenTargets, mark_reachable as mark_reach, scan_asm_call_targets, scan_extern_call_targets,
};

/// Allocates fixed RAM addresses for banked globals, unbanked globals, and non-overlapping
/// call-tree function locals and SSA temporary scratch slots.
pub fn allocate_uchiguri(
    program: &IrProgram,
    requested_ram_base: u16,
) -> Result<RamLayout, String> {
    let analysis = crate::analysis::ProgramAnalysis::analyze(program);
    allocate_uchiguri_with_analysis(program, &analysis, requested_ram_base)
}

/// Conservative peak stack bytes of arithmetic lowering in `func`, counted
/// from the calling function: return addresses, saved registers, and any stacked argument.
/// Allocates Uchiguri RAM using precomputed `ProgramAnalysis`.
pub fn allocate_uchiguri_with_analysis(
    program: &IrProgram,
    analysis: &crate::analysis::ProgramAnalysis,
    requested_ram_base: u16,
) -> Result<RamLayout, String> {
    allocate_uchiguri_with_overlay_plan(program, analysis, requested_ram_base, None)
}

struct PlacedGlobals {
    ram_base: u16,
    cursor: u16,
    init_ram_end: u16,
    bank_cursors: HashMap<String, (u16, u16)>,
    banked_spaces: HashSet<String>,
    global_addrs: HashMap<u32, u16>,
    global_entries: Vec<GlobalRamEntry>,
    init_bytes: Vec<u8>,
}

/// Shared Pass 1 (effective `ram_base` adjustment + Pass 1a/1b static global placement) for
/// both full Uchiguri allocation and VMIR address-aware page-contained array indexing.
fn place_static_globals(
    program: &IrProgram,
    requested_ram_base: u16,
) -> Result<PlacedGlobals, String> {
    // If `requested_ram_base` falls inside a switchable `bank_group` window (e.g. PC-88 HighWindow
    // at 0xC000..0xFFFF), automatically pick an unbanked RAM base inside the primary `space`
    // strictly above any `overlay_slot` and below `stack` so switching banks never unmaps locals!
    let mut ram_base = requested_ram_base;
    if let Some(target) = &program.target {
        let in_bank_window = target
            .bank_groups
            .iter()
            .any(|bg| ram_base >= bg.start && ram_base <= bg.end);
        if in_bank_window {
            let min_above_overlays = target
                .overlay_slots
                .iter()
                .map(|s| s.end.saturating_add(1))
                .max()
                .unwrap_or(0x8000);
            let space_start = target
                .spaces
                .first()
                .map(|s| s.start as u16)
                .unwrap_or(0x0100);
            ram_base = align_up(
                min_above_overlays.max(space_start.saturating_add(0x2000)),
                256,
            );
        }
    }

    let mut cursor = ram_base;
    let mut bank_cursors: HashMap<String, (u16, u16)> = HashMap::new();
    if let Some(target) = &program.target {
        for sp in target.spaces.iter().skip(1) {
            bank_cursors.insert(sp.name.clone(), (sp.start as u16, sp.end as u16));
        }
        for bg in &target.bank_groups {
            for b in &bg.banks {
                bank_cursors.insert(b.name.clone(), (b.start, b.end));
            }
        }
    }

    let mut global_addrs = HashMap::new();
    let mut global_entries = Vec::new();

    // 1. Place persistent globals: ROM constants and extern statics take 0 RAM;
    //    Pass 1a packs non-zero-initialized unbanked RAM globals contiguously at `ram_base..init_ram_end`
    //    so `--format sdasz80` can emit `.area _INITIALIZED` / `.area _INITIALIZER`.
    //    Pass 1b places fixed-address, banked, and zero-initialized RAM globals afterwards.
    let mut init_bytes: Vec<u8> = Vec::new();
    let banked_spaces: HashSet<String> = bank_cursors.keys().cloned().collect();
    let is_nonzero_init_ram = |g: &IrGlobal| -> bool {
        !g.in_rom
            && !g.is_extern
            && g.fixed_addr.is_none()
            && g.owner_state.is_none()
            && g.space.as_ref().is_none_or(|s| !banked_spaces.contains(s))
            && g.init.iter().any(|&b| b != 0)
    };
    for (gid, g) in program.globals.iter().enumerate() {
        if !is_nonzero_init_ram(g) {
            continue;
        }
        let align = g.align.max(1);
        let size = program.type_size(&g.ty).max(1);
        let placed = align_up(cursor, align);
        let pad = placed.saturating_sub(cursor) as usize;
        if pad > 0 {
            init_bytes.resize(init_bytes.len() + pad, 0);
        }
        let start_len = init_bytes.len();
        init_bytes.resize(start_len + size as usize, 0);
        let copy_len = g.init.len().min(size as usize);
        init_bytes[start_len..start_len + copy_len].copy_from_slice(&g.init[..copy_len]);
        cursor = placed.wrapping_add(size);
        global_addrs.insert(gid as u32, placed);
        global_entries.push(GlobalRamEntry {
            global_id: gid as u32,
            name: g.name.clone(),
            addr: placed,
            size,
            space: g.space.clone(),
            owner_state: g.owner_state.map(|(m, s)| {
                let md = &program.machines[m as usize];
                format!("{}::{}", md.name, md.states[s as usize].name)
            }),
        });
    }
    let init_ram_end = cursor;

    for (gid, g) in program.globals.iter().enumerate() {
        if g.in_rom || g.is_extern || g.owner_state.is_some() || is_nonzero_init_ram(g) {
            continue;
        }
        let align = g.align.max(1);
        let size = program.type_size(&g.ty).max(1);
        let addr = if let Some(fa) = g.fixed_addr {
            fa as u16
        } else if let Some(ref space_name) = g.space
            && let Some((bcur, bend)) = bank_cursors.get_mut(space_name)
        {
            let placed = align_up(*bcur, align);
            let end = placed.saturating_add(size).saturating_sub(1);
            if end > *bend {
                return Err(format!(
                    "bank `{space_name}` overflow: global `{}` ({size}B) exceeds 0x{bend:04X}",
                    g.name
                ));
            }
            *bcur = placed.saturating_add(size);
            placed
        } else {
            cursor = align_up(cursor, align);
            let placed = cursor;
            cursor = cursor.wrapping_add(size);
            placed
        };
        global_addrs.insert(gid as u32, addr);
        global_entries.push(GlobalRamEntry {
            global_id: gid as u32,
            name: g.name.clone(),
            addr,
            size,
            space: g.space.clone(),
            owner_state: g.owner_state.map(|(m, s)| {
                let md = &program.machines[m as usize];
                format!("{}::{}", md.name, md.states[s as usize].name)
            }),
        });
    }

    Ok(PlacedGlobals {
        ram_base,
        cursor,
        init_ram_end,
        bank_cursors,
        banked_spaces,
        global_addrs,
        global_entries,
        init_bytes,
    })
}

/// Computes exact static RAM addresses for non-state-scoped globals (`owner_state.is_none()`)
/// using the exact same Pass 1 placement as [`allocate_uchiguri_with_overlay_plan`].
pub(crate) fn compute_static_global_addrs(
    program: &IrProgram,
    ram_base: u16,
) -> Result<HashMap<u32, u16>, String> {
    Ok(place_static_globals(program, ram_base)?.global_addrs)
}

/// Allocates Uchiguri RAM using precomputed `ProgramAnalysis` and an optional `OverlayPlan`.
/// When `overlay_plan` has `#[swap_boundary]` blobs sharing the primary address space with
/// `ram_base`, each boundary's own state buffers and boundary-local function frames are packed
/// downward from that boundary's window ceiling instead of inflating global `__aun_ram` (#778).
pub fn allocate_uchiguri_with_overlay_plan(
    program: &IrProgram,
    analysis: &crate::analysis::ProgramAnalysis,
    requested_ram_base: u16,
    overlay_plan: Option<&aun_ir::overlay::OverlayPlan>,
) -> Result<RamLayout, String> {
    let _t_uch = aun_ir::timings::phase_detail("z80::uchiguri", || {
        format!("{} fns", program.functions.len())
    });
    let PlacedGlobals {
        ram_base,
        mut cursor,
        init_ram_end,
        mut bank_cursors,
        banked_spaces,
        mut global_addrs,
        mut global_entries,
        init_bytes,
    } = place_static_globals(program, requested_ram_base)?;

    // #778: Identify primary-space `#[swap_boundary]` boundaries that share the same address
    // space as `ram_base` (and belong to a single machine) so their state-scoped `static mut`
    // buffers and boundary-local function frames can be packed downward from each boundary's
    // own window ceiling instead of inflating Resident `__aun_ram`.
    let primary_space_info = program.target.as_ref().and_then(|t| {
        t.spaces
            .first()
            .map(|s| (s.name.as_str(), s.start as u16, s.end as u16))
    });
    let (primary_space_name, primary_sp_start, primary_sp_end) =
        primary_space_info.unwrap_or(("MainRam", 0x0000, 0xFFFF));
    let mut primary_boundaries: HashSet<(u32, u8)> = HashSet::new();
    let mut fn_to_boundary: HashMap<usize, (u32, u8)> = HashMap::new();
    if let Some(plan) = overlay_plan
        && ram_base >= primary_sp_start
        && ram_base <= primary_sp_end
    {
        let mut boundary_machines: HashSet<u32> = HashSet::new();
        for blob in &plan.blobs {
            let st = &program.machines[blob.machine_id as usize].states[blob.state_id as usize];
            if blob.space_name == primary_space_name
                && blob.origin_hint.is_none()
                && st.swap_boundary
            {
                primary_boundaries.insert((blob.machine_id, blob.state_id));
                boundary_machines.insert(blob.machine_id);
            }
        }
        if boundary_machines.len() != 1 {
            primary_boundaries.clear();
        } else {
            for blob in &plan.blobs {
                let key = (blob.machine_id, blob.state_id);
                if primary_boundaries.contains(&key) {
                    for &fid in &blob.fn_ids {
                        fn_to_boundary.insert(fid, key);
                    }
                }
            }
        }
    }
    let enclosing_primary_boundary = |mid: u32, sid: u8| -> Option<(u32, u8)> {
        if primary_boundaries.is_empty() {
            return None;
        }
        let mdef = &program.machines[mid as usize];
        let mut cur = Some(sid);
        while let Some(s) = cur {
            if primary_boundaries.contains(&(mid, s)) {
                return Some((mid, s));
            }
            cur = mdef.states[s as usize].parent;
        }
        None
    };
    let parent_primary_boundary = |mid: u32, b_sid: u8| -> Option<(u32, u8)> {
        let mdef = &program.machines[mid as usize];
        let mut cur = mdef.states[b_sid as usize].parent;
        while let Some(s) = cur {
            if primary_boundaries.contains(&(mid, s)) {
                return Some((mid, s));
            }
            cur = mdef.states[s as usize].parent;
        }
        None
    };

    // Pass 1c: tree-DFS Uchiguri layout for state-scoped `static mut` buffers (`owner_state.is_some()`).
    // Ancestors occupy lower offsets and mutually exclusive siblings share the exact same sub-range
    // inside their target space (named bank or main Uchiguri RAM).
    let mut state_globals_by_space: BTreeMap<(Option<String>, usize), Vec<Vec<usize>>> =
        BTreeMap::new();
    let mut boundary_state_globals: HashMap<(u32, u8), Vec<Vec<usize>>> = HashMap::new();
    for (gid, g) in program.globals.iter().enumerate() {
        if g.in_rom || g.is_extern || g.fixed_addr.is_some() {
            continue;
        }
        let Some((mid_u32, st_idx_u8)) = g.owner_state else {
            continue;
        };
        let mid = mid_u32 as usize;
        let st_idx = st_idx_u8 as usize;
        let space_key = g
            .space
            .as_ref()
            .filter(|s| banked_spaces.contains(*s))
            .cloned();
        let st_count = program.machines[mid].states.len();
        if space_key.is_none()
            && !g.init.iter().any(|&b| b != 0)
            && let Some(b_key) = enclosing_primary_boundary(mid_u32, st_idx_u8)
        {
            let entry = boundary_state_globals
                .entry(b_key)
                .or_insert_with(|| vec![Vec::new(); st_count]);
            entry[st_idx].push(gid);
            continue;
        }
        let entry = state_globals_by_space
            .entry((space_key, mid))
            .or_insert_with(|| vec![Vec::new(); st_count]);
        entry[st_idx].push(gid);
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc_state_buffer_subtree(
        program: &IrProgram,
        mdef: &MachineDef,
        state_idx: usize,
        cur_start: u16,
        space_name: Option<&str>,
        space_end: Option<u16>,
        state_globals: &[Vec<usize>],
        global_addrs: &mut HashMap<u32, u16>,
        global_entries: &mut Vec<GlobalRamEntry>,
    ) -> Result<u16, String> {
        let mut cur = cur_start;
        for &gid in &state_globals[state_idx] {
            let g = &program.globals[gid];
            let align = g.align.max(1);
            let size = program.type_size(&g.ty).max(1);
            let placed = align_up(cur, align);
            let end = placed.saturating_add(size).saturating_sub(1);
            if let Some(bend) = space_end
                && end > bend
            {
                return Err(format!(
                    "space `{}` overflow: state buffer `{}` ({size}B) at 0x{placed:04X} exceeds 0x{bend:04X}",
                    space_name.unwrap_or("Ram"),
                    g.name
                ));
            }
            global_addrs.insert(gid as u32, placed);
            global_entries.push(GlobalRamEntry {
                global_id: gid as u32,
                name: g.name.clone(),
                addr: placed,
                size,
                space: g.space.clone(),
                owner_state: g.owner_state.map(|(m, s)| {
                    let md = &program.machines[m as usize];
                    format!("{}::{}", md.name, md.states[s as usize].name)
                }),
            });
            cur = placed.wrapping_add(size);
        }
        let mut max_end = cur;
        for (child_idx, st) in mdef.states.iter().enumerate() {
            if st.parent == Some(state_idx as u8) {
                let child_end = alloc_state_buffer_subtree(
                    program,
                    mdef,
                    child_idx,
                    cur,
                    space_name,
                    space_end,
                    state_globals,
                    global_addrs,
                    global_entries,
                )?;
                max_end = max_end.max(child_end);
            }
        }
        Ok(max_end)
    }

    for ((space_key, mid), state_globals) in state_globals_by_space {
        let mdef = &program.machines[mid];
        let (base_cur, space_end) = match space_key.as_deref() {
            Some(sp) => {
                let &(bcur, bend) = &bank_cursors[sp];
                (bcur, Some(bend))
            }
            None => (cursor, None),
        };
        let mut max_end = base_cur;
        for (st_idx, st) in mdef.states.iter().enumerate() {
            if st.parent.is_none() {
                let sub_end = alloc_state_buffer_subtree(
                    program,
                    mdef,
                    st_idx,
                    base_cur,
                    space_key.as_deref(),
                    space_end,
                    &state_globals,
                    &mut global_addrs,
                    &mut global_entries,
                )?;
                max_end = max_end.max(sub_end);
            }
        }
        if let Some(sp) = space_key {
            bank_cursors.get_mut(&sp).unwrap().0 = max_end;
        } else {
            cursor = max_end;
        }
    }

    let has_any_boundary = program.machines.iter().any(|m| {
        m.states
            .iter()
            .any(|s| s.swap_boundary || s.overlay_slot.is_some())
    });
    let max_machine_payload = program
        .machines
        .iter()
        .map(|m| m.total_size.saturating_sub(m.payload_offset))
        .max()
        .unwrap_or(0);
    let machine_stage_addr = if has_any_boundary && max_machine_payload > 0 {
        let addr = cursor;
        cursor = cursor.wrapping_add(max_machine_payload);
        Some(addr)
    } else {
        None
    };

    // Allocate one canonical shared parameter block per multi-state dispatched
    // `(machine, method)` that takes args 1..N (#68). All implementing state handlers
    // bind their param slots 1..param_count to these identical addresses so
    // `StateDispatch` writes each argument exactly once with zero partial overlap.
    let mut canonical_slot_override: HashMap<(u32, SlotId), u16> = HashMap::new();
    for mdef in &program.machines {
        let mut method_fids: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for st in &mdef.states {
            for (mname, &fid) in &st.methods {
                let entry = method_fids.entry(mname.as_str()).or_default();
                if !entry.contains(&(fid as usize)) {
                    entry.push(fid as usize);
                }
            }
        }
        for (mname, fids) in &method_fids {
            if fids.len() < 2 {
                continue;
            }
            let max_params = fids
                .iter()
                .filter_map(|&fid| program.functions.get(fid))
                .map(|f| f.param_count)
                .max()
                .unwrap_or(0);
            let self_dropped = analysis
                .smc_self_dropped
                .contains(&(mdef.id, (*mname).to_string()));
            let start_pidx = if self_dropped {
                let all_reg_p1 = fids
                    .iter()
                    .all(|&fid| analysis.fns.get(fid).is_some_and(|fa| fa.uses_reg_param1));
                if all_reg_p1 { 2 } else { 1 }
            } else {
                1
            };
            if max_params <= start_pidx {
                continue;
            }
            for pidx in start_pidx..max_params {
                let mut max_sz = 0u16;
                for &fid in fids {
                    if let Some(f) = program.functions.get(fid)
                        && let Some(slot) = f.locals.get(pidx)
                    {
                        max_sz = max_sz.max(program.type_size(&slot.ty));
                    }
                }
                if max_sz == 0 {
                    continue;
                }
                let addr = cursor;
                cursor = cursor.wrapping_add(max_sz);
                for &fid in fids {
                    if let Some(f) = program.functions.get(fid)
                        && let Some(slot) = f.locals.get(pidx)
                    {
                        canonical_slot_override.insert((f.id, slot.id), addr);
                    }
                }
            }
        }
    }

    let overlay_base = cursor;

    // 2. Build static call graph over internal functions and detect extern calls
    let n = program.functions.len();
    let addr_taken = AddrTakenTargets::collect(program);
    let mut callees: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut calls_callback_extern = vec![false; n];
    let swap_and_load_fids: Vec<usize> = program
        .target
        .as_ref()
        .map(|target| {
            let mut names: HashSet<&str> = HashSet::new();
            if let Some(ref sfn) = target.on_swap_fn {
                names.insert(sfn.as_str());
            }
            for slot in &target.overlay_slots {
                if let Some(ref lfn) = slot.load_fn {
                    names.insert(lfn.as_str());
                }
            }
            program
                .functions
                .iter()
                .filter(|f| !f.is_test && names.contains(f.name.as_str()))
                .map(|f| f.id as usize)
                .collect()
        })
        .unwrap_or_default();
    for (i, f) in program.functions.iter().enumerate() {
        let mut seen = HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::Call { func, .. } => {
                        let c = *func as usize;
                        if seen.insert(c) {
                            callees[i].push(c);
                        }
                    }
                    IrInst::CallIndirect { sig, .. } => {
                        calls_callback_extern[i] = true;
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
                        let entered = match from_state {
                            Some(from) => mdef.entered_states(*from, *to_state),
                            None => mdef.ancestors(*to_state),
                        };
                        for s in entered {
                            if let Some(enter_fn) = mdef.states[s as usize].on_enter {
                                let c = enter_fn as usize;
                                if seen.insert(c) {
                                    callees[i].push(c);
                                }
                            }
                        }
                        if let Some(from) = from_state {
                            for s in mdef.left_states(*from, *to_state) {
                                if let Some(exit_fn) = mdef.states[s as usize].on_exit {
                                    let c = exit_fn as usize;
                                    if seen.insert(c) {
                                        callees[i].push(c);
                                    }
                                }
                            }
                        } else {
                            for st in &mdef.states {
                                if let Some(exit_fn) = st.on_exit {
                                    let c = exit_fn as usize;
                                    if seen.insert(c) {
                                        callees[i].push(c);
                                    }
                                }
                            }
                        }
                        if mdef
                            .states
                            .iter()
                            .any(|s| s.swap_boundary || s.overlay_slot.is_some())
                        {
                            for &c in &swap_and_load_fids {
                                if seen.insert(c) {
                                    callees[i].push(c);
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
                                if seen.insert(c) {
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
                                        if c != i && seen.insert(c) {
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
                                    if scan.has_unknown
                                        && !program
                                            .externs
                                            .get(seid as usize)
                                            .is_some_and(|ef| ef.no_callback)
                                    {
                                        calls_callback_extern[i] = true;
                                    }
                                }
                            }
                        }
                    }
                    IrInst::ExternCall { extern_fn, .. } => {
                        let ef = &program.externs[*extern_fn as usize];
                        if let Some(scan) = scan_extern_call_targets(program, *extern_fn) {
                            for c in scan.callees {
                                if c != i && seen.insert(c) {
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
                            if !ef.no_callback && scan.has_unknown {
                                calls_callback_extern[i] = true;
                            }
                        } else if !ef.no_callback {
                            let em = crate::regalloc::extern_clobber_mask(ef);
                            if em.contains(crate::regalloc::RegMask::BC) {
                                calls_callback_extern[i] = true;
                            }
                        }
                    }
                    IrInst::InlineAsm(asm) => {
                        let scan = scan_asm_call_targets(program, &asm.template);
                        for c in scan.callees {
                            if c != i && seen.insert(c) {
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
                        if scan.has_unknown {
                            calls_callback_extern[i] = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // 3. Compute frame sizes per function. A compiled function needs RAM only for its surviving
    // frame slots; `local_rel_offsets` tells callers where its parameters in memory live.
    let mut frame_sizes = vec![0u16; n];
    let mut local_rel_offsets: Vec<Vec<Option<u16>>> = vec![Vec::new(); n];
    for (i, f) in program.functions.iter().enumerate() {
        let Some(vf) = analysis.vmir_fns.get(&f.id) else {
            (local_rel_offsets[i], frame_sizes[i]) =
                uncompiled_fn_slots(program, f, &analysis.fns[i]);
            continue;
        };
        let mut rel = vec![None; f.locals.len()];
        for slot in &vf.vmir.frame_slots {
            if let crate::vmir::FrameSlotKind::Local(lid) = slot.kind
                && let Some(&off) = vf.slot_offsets.get(&slot.id)
                && (lid as usize) < rel.len()
            {
                rel[lid as usize] = Some(off);
            }
        }
        local_rel_offsets[i] = rel;
        frame_sizes[i] = vf.frame_bytes;
    }

    // 4. Bottom-up call-tree RAM overlay offsets, retaining recursion checks.
    // For Resident RAM, boundary-owned functions have effective size 0 (their frames live
    // in disjoint per-boundary RAM regions), while DFS still traverses through them so
    // `Resident -> Boundary -> Resident` call chains never overlap (#778).
    let res_frame_sizes: Vec<u16> = (0..n)
        .map(|i| {
            if fn_to_boundary.contains_key(&i) {
                0
            } else {
                frame_sizes[i]
            }
        })
        .collect();
    let mut state = vec![0u8; n];
    let mut fn_overlay_offset = vec![0u16; n];
    fn dfs(
        u: usize,
        program: &IrProgram,
        callees: &[Vec<usize>],
        frame_sizes: &[u16],
        state: &mut [u8],
        fn_overlay_offset: &mut [u16],
    ) -> Result<(), String> {
        if state[u] == 2 {
            return Ok(());
        }
        if state[u] == 1 {
            if !program.functions[u].is_reentrant {
                return Err(format!(
                    "recursion detected in non-#[reentrant] function `{}`",
                    program.functions[u].name
                ));
            }
            return Ok(());
        }
        state[u] = 1;
        let mut max_child_end = 0u16;
        for &v in &callees[u] {
            dfs(v, program, callees, frame_sizes, state, fn_overlay_offset)?;
            max_child_end = max_child_end.max(fn_overlay_offset[v].saturating_add(frame_sizes[v]));
        }
        fn_overlay_offset[u] = max_child_end;
        state[u] = 2;
        Ok(())
    }

    for i in 0..n {
        if !program.functions[i].is_test {
            dfs(
                i,
                program,
                &callees,
                &res_frame_sizes,
                &mut state,
                &mut fn_overlay_offset,
            )?;
        }
    }

    // 4b. Extern callback isolation: any function that can reach a caller-saved (BC-clobbering)
    //     extern call or indirect call must not overlap its Uchiguri RAM frame with `pub fn`
    //     entry points that external C/ASM code may call back into.
    let mut trans_callback_extern = calls_callback_extern;
    loop {
        let mut changed = false;
        for u in 0..n {
            if !trans_callback_extern[u] && callees[u].iter().any(|&v| trans_callback_extern[v]) {
                trans_callback_extern[u] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let is_ext_callback_root = |f: &IrFunction| -> bool {
        !f.is_test
            && !program.is_isr_root(f)
            && f.name != "main"
            && (f.is_pub || f.export_name.is_some())
    };
    let pub_callbacks: Vec<usize> = (0..n)
        .filter(|&v| is_ext_callback_root(&program.functions[v]))
        .collect();
    if !pub_callbacks.is_empty() {
        for u in 0..n {
            let f = &program.functions[u];
            if f.is_test || program.is_isr_root(f) || !trans_callback_extern[u] {
                continue;
            }
            let cb_max_end = pub_callbacks
                .iter()
                .filter(|&&v| {
                    v != u
                        && (!is_ext_callback_root(f)
                            || f.name == "main"
                            || !trans_callback_extern[v])
                })
                .map(|&v| fn_overlay_offset[v].saturating_add(res_frame_sizes[v]))
                .max()
                .unwrap_or(0);
            fn_overlay_offset[u] = fn_overlay_offset[u].max(cb_max_end);
        }
        for _ in 0..n {
            let mut changed = false;
            for u in 0..n {
                for &v in &callees[u] {
                    let req = fn_overlay_offset[v].saturating_add(res_frame_sizes[v]);
                    if req > fn_overlay_offset[u] {
                        fn_overlay_offset[u] = req;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    // 5. Partition ISR-reachable functions (grouped by interrupt priority) from main-thread
    //    functions (including non-main `pub fn` roots in library mode) and reject shared callees!
    let mut main_reachable = vec![false; n];
    let mut isr_groups: BTreeMap<u8, Vec<bool>> = BTreeMap::new();
    for i in 0..n {
        let f = &program.functions[i];
        if f.is_test {
            continue;
        }
        if let Some(prio) = program.isr_priority(f) {
            let flags = isr_groups.entry(prio).or_insert_with(|| vec![false; n]);
            mark_reach(i, &callees, flags);
        } else if f.name == "main" || f.is_pub || f.export_name.is_some() {
            mark_reach(i, &callees, &mut main_reachable);
        }
    }
    let mut in_any_isr = vec![false; n];
    for flags in isr_groups.values() {
        for i in 0..n {
            if flags[i] {
                in_any_isr[i] = true;
            }
        }
    }
    for i in 0..n {
        let isr_ctx_count = isr_groups.values().filter(|g| g[i]).count();
        if main_reachable[i] && in_any_isr[i] {
            if !program.functions[i].is_reentrant {
                return Err(format!(
                    "re-entrancy hazard: non-#[reentrant] function `{}` is reachable from both `main`/`pub` and an ISR",
                    program.functions[i].name
                ));
            }
            return Err(format!(
                "re-entrancy hazard: shared #[reentrant] function `{}` could not be isolated into separate main/ISR copies",
                program.functions[i].name
            ));
        }
        if isr_ctx_count >= 2 {
            if !program.functions[i].is_reentrant {
                return Err(format!(
                    "re-entrancy hazard: non-#[reentrant] function `{}` is reachable from multiple ISR priority levels",
                    program.functions[i].name
                ));
            }
            return Err(format!(
                "re-entrancy hazard: shared #[reentrant] function `{}` could not be isolated across multiple ISR priority levels",
                program.functions[i].name
            ));
        }
    }

    // 6. Assign final concrete addresses: main-thread overlay first, then per-priority isolated ISR regions
    let mut slot_addrs = HashMap::new();
    let mut fn_frames = Vec::new();
    let mut placed_res_main: Vec<(usize, u16, u16)> = Vec::new();
    let mut main_end = overlay_base;

    for i in 0..n {
        if program.functions[i].is_test || in_any_isr[i] || fn_to_boundary.contains_key(&i) {
            continue;
        }
        let func = &program.functions[i];
        let fn_base = overlay_base.wrapping_add(fn_overlay_offset[i]);
        for (slot_idx, &rel_opt) in local_rel_offsets[i].iter().enumerate() {
            let sid = slot_idx as SlotId;
            if let Some(addr) = canonical_slot_override
                .get(&(func.id, sid))
                .copied()
                .or_else(|| rel_opt.map(|rel| fn_base.wrapping_add(rel)))
            {
                slot_addrs.insert((func.id, sid), addr);
            }
        }
        let fn_end = fn_base.wrapping_add(frame_sizes[i]);
        if frame_sizes[i] > 0 {
            placed_res_main.push((i, fn_base, fn_end));
        }
        main_end = main_end.max(fn_end);
        fn_frames.push(FnRamFrame {
            func_id: func.id,
            name: func.name.clone(),
            locals_base: fn_base,
            locals_size: frame_sizes[i],
            scratch_base: fn_base.wrapping_add(frame_sizes[i]),
            scratch_size: 0,
            stack_depth: None,
        });
    }

    // Place each ISR priority group strictly after main and other ISR priority groups
    let mut cur_isr_base = main_end;
    let mut max_end = main_end;
    for group_reach in isr_groups.values() {
        let mut group_end = cur_isr_base;
        for i in 0..n {
            if program.functions[i].is_test || !group_reach[i] {
                continue;
            }
            let func = &program.functions[i];
            let fn_base = cur_isr_base.wrapping_add(fn_overlay_offset[i]);
            for (slot_idx, &rel_opt) in local_rel_offsets[i].iter().enumerate() {
                let sid = slot_idx as SlotId;
                if let Some(addr) = canonical_slot_override
                    .get(&(func.id, sid))
                    .copied()
                    .or_else(|| rel_opt.map(|rel| fn_base.wrapping_add(rel)))
                {
                    slot_addrs.insert((func.id, sid), addr);
                }
            }
            let fn_end = fn_base.wrapping_add(frame_sizes[i]);
            group_end = group_end.max(fn_end);
            fn_frames.push(FnRamFrame {
                func_id: func.id,
                name: func.name.clone(),
                locals_base: fn_base,
                locals_size: frame_sizes[i],
                scratch_base: fn_base.wrapping_add(frame_sizes[i]),
                scratch_size: 0,
                stack_depth: None,
            });
        }
        cur_isr_base = group_end;
        max_end = max_end.max(group_end);
    }

    // Verify unbanked Uchiguri RAM does not collide with any declared `stack` or `bank_group`
    if let Some(target) = &program.target
        && max_end > ram_base
    {
        let ram_last = max_end.saturating_sub(1);
        for st in &target.stacks {
            if ram_base <= st.end as u16 && (st.start as u16) <= ram_last {
                return Err(format!(
                    "Uchiguri RAM (0x{ram_base:04X}..0x{max_end:04X}) overlaps stack `{}` (0x{:04X}..0x{:04X})",
                    st.name, st.start, st.end
                ));
            }
        }
        for bg in &target.bank_groups {
            if ram_base <= bg.end && bg.start <= ram_last {
                return Err(format!(
                    "Uchiguri RAM (0x{ram_base:04X}..0x{max_end:04X}) overlaps switchable bank_group `{}` (0x{:04X}..0x{:04X})",
                    bg.name, bg.start, bg.end
                ));
            }
        }
    }

    // 7. Pack per-`#[swap_boundary]` primary-space RAM regions (state buffers + boundary-local
    //    function frames) downward from each boundary's window ceiling (`ram_base` for top-level
    //    boundaries, or `parent_boundary_ram_base` for nested child boundaries, #778).
    //    #854: Boundary-local main-thread functions first reuse non-conflicting dead gaps inside
    //    Resident's main-thread frame pool (`overlay_base..main_end`) and strict ancestor
    //    boundaries' overflow frame pools before allocating new downward boundary RAM, preserving
    //    ISR isolation, state buffers, and active caller/callee frames.
    let mut boundary_ram_regions: HashMap<(u32, u8), (u16, u16)> = HashMap::new();
    if !primary_boundaries.is_empty() {
        let mut reach: Vec<Vec<bool>> = vec![vec![false; n]; n];
        for (u, r_u) in reach.iter_mut().enumerate() {
            let mut stack: Vec<usize> = callees[u].clone();
            while let Some(v) = stack.pop() {
                if !r_u[v] {
                    r_u[v] = true;
                    stack.extend_from_slice(&callees[v]);
                }
            }
        }
        let mut cb_reachable = vec![false; n];
        for &v in &pub_callbacks {
            mark_reach(v, &callees, &mut cb_reachable);
        }
        let cb_conflict = |u: usize, v: usize| -> bool {
            if pub_callbacks.is_empty() || !trans_callback_extern[u] || !cb_reachable[v] {
                return false;
            }
            let f = &program.functions[u];
            !is_ext_callback_root(f) || f.name == "main" || !trans_callback_extern[v]
        };
        let frames_conflict = |u: usize, v: usize| -> bool {
            u == v || reach[u][v] || reach[v][u] || cb_conflict(u, v) || cb_conflict(v, u)
        };
        let find_first_fit =
            |pool_lo: u16, pool_hi: u16, size: u16, forbidden: &[(u16, u16)]| -> Option<u16> {
                if size == 0 || pool_hi <= pool_lo || pool_hi - pool_lo < size {
                    return None;
                }
                let mut ivs: Vec<(u16, u16)> = forbidden
                    .iter()
                    .filter_map(|&(lo, hi)| {
                        if hi <= pool_lo || lo >= pool_hi {
                            None
                        } else {
                            Some((lo.max(pool_lo), hi.min(pool_hi)))
                        }
                    })
                    .collect();
                ivs.sort_unstable();
                let mut cur = pool_lo;
                for (flo, fhi) in ivs {
                    if flo >= cur && flo - cur >= size {
                        return Some(cur);
                    }
                    if fhi > cur {
                        cur = fhi;
                    }
                }
                if pool_hi >= cur && pool_hi - cur >= size {
                    Some(cur)
                } else {
                    None
                }
            };

        type PlacedFrame = (usize, u16, u16);
        let mut boundary_placed: HashMap<(u32, u8), Vec<PlacedFrame>> = HashMap::new();
        let mut boundary_frame_pools: HashMap<(u32, u8), (u16, u16)> = HashMap::new();
        let mut sorted_boundaries: Vec<(u32, u8)> = primary_boundaries.iter().copied().collect();
        sorted_boundaries.sort_by_key(|&(mid, sid)| {
            (
                program.machines[mid as usize].ancestors(sid).len(),
                mid,
                sid,
            )
        });
        for b_key @ (mid, b_sid) in sorted_boundaries {
            let b_ceiling = parent_primary_boundary(mid, b_sid)
                .and_then(|p| boundary_ram_regions.get(&p).map(|&(base, _)| base))
                .unwrap_or(ram_base);
            let mdef = &program.machines[mid as usize];

            // 7a. Relative layout of boundary state buffers (tree-overlaid within this boundary).
            let mut rel_global_addrs: HashMap<u32, u16> = HashMap::new();
            let mut rel_global_entries: Vec<GlobalRamEntry> = Vec::new();
            let mut max_b_align: u16 = 1;
            let state_bufs_end = if let Some(b_state_globals) = boundary_state_globals.get(&b_key) {
                for gids in b_state_globals {
                    for &gid in gids {
                        max_b_align = max_b_align.max(program.globals[gid].align.max(1));
                    }
                }
                alloc_state_buffer_subtree(
                    program,
                    mdef,
                    b_sid as usize,
                    0,
                    None,
                    None,
                    b_state_globals,
                    &mut rel_global_addrs,
                    &mut rel_global_entries,
                )?
            } else {
                0
            };

            // 7b. Place boundary-local main-thread frames: first-fit into dead gaps of Resident's
            //     main-thread frame pool and strict ancestor boundary frame pools (#854),
            //     overflowing only the remaining frames into this boundary's downward RAM region.
            let mut reusable_pools: Vec<(u16, u16)> = Vec::new();
            if main_end > overlay_base {
                reusable_pools.push((overlay_base, main_end));
            }
            let mut anc_placed: Vec<(usize, u16, u16)> = placed_res_main.clone();
            let mut cur_anc = parent_primary_boundary(mid, b_sid);
            while let Some(p_key) = cur_anc {
                if let Some(&pool) = boundary_frame_pools.get(&p_key)
                    && pool.1 > pool.0
                {
                    reusable_pools.push(pool);
                }
                if let Some(p_placed) = boundary_placed.get(&p_key) {
                    anc_placed.extend_from_slice(p_placed);
                }
                cur_anc = parent_primary_boundary(p_key.0, p_key.1);
            }

            let mut b_fns: Vec<usize> = (0..n)
                .filter(|&i| {
                    !program.functions[i].is_test
                        && !in_any_isr[i]
                        && fn_to_boundary.get(&i) == Some(&b_key)
                        && frame_sizes[i] > 0
                })
                .collect();
            b_fns.sort_by_key(|&i| (std::cmp::Reverse(frame_sizes[i]), i));

            let mut reused_addrs: HashMap<usize, u16> = HashMap::new();
            let mut b_placed_abs: Vec<(usize, u16, u16)> = Vec::new();
            let mut overflow_rel: Vec<(usize, u16, u16)> = Vec::new();
            let mut overflow_rel_map: HashMap<usize, u16> = HashMap::new();
            for &u in &b_fns {
                let sz = frame_sizes[u];
                let mut forb_abs: Vec<(u16, u16)> = Vec::new();
                for &(v, lo, hi) in anc_placed.iter().chain(b_placed_abs.iter()) {
                    if frames_conflict(u, v) {
                        forb_abs.push((lo, hi));
                    }
                }
                let mut placed = None;
                for &(pool_lo, pool_hi) in &reusable_pools {
                    if let Some(addr) = find_first_fit(pool_lo, pool_hi, sz, &forb_abs) {
                        placed = Some(addr);
                        break;
                    }
                }
                if let Some(addr) = placed {
                    reused_addrs.insert(u, addr);
                    b_placed_abs.push((u, addr, addr.wrapping_add(sz)));
                } else {
                    let mut forb_rel: Vec<(u16, u16)> = Vec::new();
                    for &(v, rlo, rhi) in &overflow_rel {
                        if frames_conflict(u, v) {
                            forb_rel.push((rlo, rhi));
                        }
                    }
                    let rel = find_first_fit(0, u16::MAX, sz, &forb_rel).unwrap_or(0);
                    overflow_rel.push((u, rel, rel.saturating_add(sz)));
                    overflow_rel_map.insert(u, rel);
                }
            }
            let b_frames_size: u16 = overflow_rel.iter().map(|&(_, _, hi)| hi).max().unwrap_or(0);

            let b_size = state_bufs_end.saturating_add(b_frames_size);
            let b_ram_base = if b_size == 0 {
                b_ceiling
            } else {
                let raw_base = b_ceiling.saturating_sub(b_size);
                let aligned_base = raw_base & !(max_b_align.max(1) - 1);
                aligned_base.max(primary_sp_start)
            };

            for (gid, rel) in rel_global_addrs {
                global_addrs.insert(gid, b_ram_base.wrapping_add(rel));
            }
            for mut ge in rel_global_entries {
                ge.addr = b_ram_base.wrapping_add(ge.addr);
                global_entries.push(ge);
            }
            let b_frames_base = b_ram_base.wrapping_add(state_bufs_end);
            let mut this_placed: Vec<(usize, u16, u16)> = Vec::with_capacity(b_fns.len());
            for i in 0..n {
                if program.functions[i].is_test
                    || in_any_isr[i]
                    || fn_to_boundary.get(&i) != Some(&b_key)
                {
                    continue;
                }
                let func = &program.functions[i];
                let fn_base = if let Some(&addr) = reused_addrs.get(&i) {
                    addr
                } else if let Some(&rel) = overflow_rel_map.get(&i) {
                    b_frames_base.wrapping_add(rel)
                } else {
                    b_frames_base
                };
                if frame_sizes[i] > 0 {
                    this_placed.push((i, fn_base, fn_base.wrapping_add(frame_sizes[i])));
                }
                for (slot_idx, &rel_opt) in local_rel_offsets[i].iter().enumerate() {
                    let sid = slot_idx as SlotId;
                    if let Some(addr) = canonical_slot_override
                        .get(&(func.id, sid))
                        .copied()
                        .or_else(|| rel_opt.map(|rel| fn_base.wrapping_add(rel)))
                    {
                        slot_addrs.insert((func.id, sid), addr);
                    }
                }
                fn_frames.push(FnRamFrame {
                    func_id: func.id,
                    name: func.name.clone(),
                    locals_base: fn_base,
                    locals_size: frame_sizes[i],
                    scratch_base: fn_base.wrapping_add(frame_sizes[i]),
                    scratch_size: 0,
                    stack_depth: None,
                });
            }
            boundary_placed.insert(b_key, this_placed);
            if b_frames_size > 0 {
                boundary_frame_pools.insert(
                    b_key,
                    (b_frames_base, b_frames_base.wrapping_add(b_frames_size)),
                );
            }
            boundary_ram_regions.insert(b_key, (b_ram_base, b_ceiling));
        }
    }

    Ok(RamLayout {
        ram_base,
        init_ram_end,
        overlay_base,
        ram_end: max_end,
        init_bytes,
        global_addrs: Arc::new(global_addrs),
        slot_addrs,
        global_entries,
        fn_frames,
        machine_stage_addr,
        boundary_ram_regions,
    })
}

/// Places the locals of a function that has no compiled body one after another: the hand-written
/// BCD helpers read only the parameters that do not arrive in a register. A function without any
/// instruction keeps all of its locals.
pub(crate) fn uncompiled_fn_slots(
    program: &IrProgram,
    func: &IrFunction,
    fa: &crate::analysis::FnAnalysis,
) -> (Vec<Option<u16>>, u16) {
    let is_empty = func.blocks.iter().all(|b| b.insts.is_empty());
    let in_register = |p: usize| {
        p == 0
            || (p == 1 && fa.uses_reg_param1)
            || (p == 2 && fa.uses_reg_param2)
            || fa.extra_reg_params.iter().any(|&(q, _)| q == p)
    };
    let mut end = 0u16;
    let slots = func
        .locals
        .iter()
        .enumerate()
        .map(|(p, local)| {
            if !is_empty && (p >= func.param_count || in_register(p)) {
                return None;
            }
            let at = end;
            end = end.saturating_add(program.type_size(&local.ty).max(1));
            Some(at)
        })
        .collect();
    (slots, end)
}

fn align_up(addr: u16, align: u16) -> u16 {
    let rem = addr % align;
    if rem == 0 {
        addr
    } else {
        addr.wrapping_add(align - rem)
    }
}

#[cfg(test)]
mod tests;
