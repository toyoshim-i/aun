//! Memory layout, XIP/SRAM code placement, and `r9`-relative *Uchiguri* static frame
//! allocation for ARM Cortex-M33 (RP2350 / Raspberry Pi Pico 2).

use aun_ir::{ArmVariant, IrAddrSpace, IrGlobal, IrProgram, IrType, TargetCpu, ValueId};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Whether a function executes from XIP Flash or is copied into an SRAM code space at startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeSpace {
    Xip,
    /// Index into `LayoutArm::sram_code_spaces`.
    Sram(usize),
}

/// An SRAM code region declared via `sram_code` in the target block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SramCodeSpace {
    pub name: String,
    pub start: u32,
    pub end: u32,
}

impl LayoutArm {
    /// Returns `true` if a Thumb-2 `bl` (signed ±16 MiB PC-relative range) is guaranteed to reach
    /// from any address in `caller` to any address in `callee`.
    pub fn spaces_within_bl_range(&self, caller: CodeSpace, callee: CodeSpace) -> bool {
        if caller == callee {
            return true;
        }
        let range = |sp: CodeSpace| -> Option<(u32, u32)> {
            match sp {
                CodeSpace::Xip => Some((self.xip_origin, self.xip_end)),
                CodeSpace::Sram(idx) => self.sram_code_spaces.get(idx).map(|s| (s.start, s.end)),
            }
        };
        let (Some((a_start, a_end)), Some((b_start, b_end))) = (range(caller), range(callee))
        else {
            return false;
        };
        // Worst-case `target - (pc + 4)`:
        // - max positive: b_end - (a_start + 4) <= 16_777_214 (0x00FF_FFFE)
        // - max negative: b_start - (a_end + 4) >= -16_777_216 (-0x0100_0000)
        let max_pos = (b_end as i64) - (a_start as i64 + 4);
        let max_neg = (b_start as i64) - (a_end as i64 + 4);
        max_pos <= 16_777_214 && max_neg >= -16_777_216
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalLoc {
    Ram(u32),
    Rom(usize),
}

#[derive(Debug, Clone)]
pub struct LayoutArm {
    pub variant: ArmVariant,
    pub xip_origin: u32,
    pub xip_end: u32,
    /// Primary SRAM code space `(start, end)` for zero-wait-state hot code / ISRs / overlays.
    pub sram_code_range: Option<(u32, u32)>,
    /// All declared `sram_code` spaces (index 0 is the primary space used for `#[hot]` / ISRs / overlays).
    pub sram_code_spaces: Vec<SramCodeSpace>,
    /// Start of SRAM data / Uchiguri state-frame region.
    pub ram_start: u32,
    /// End of allocated non-fixed RAM globals (`.bss` zero-fill range is `ram_start..ram_bss_end`).
    pub ram_bss_end: u32,
    pub ram_end: u32,
    pub ram_used_end: u32,
    /// Base address held permanently in `r9` for single-cycle `[r9, #imm12]` frame accesses.
    pub frame_base: u32,
    /// Initial MSP (top of hardware stack, 8-byte aligned).
    pub stack_top: u32,
    pub stack_budget: u32,
    pub max_stack_bytes: u32,
    pub(crate) overlays: crate::overlay::Plan,
    /// Per-function execution space (`Xip` vs `Sram`).
    pub fn_code_space: Vec<CodeSpace>,
    pub global_locs: HashMap<usize, GlobalLoc>,
    /// Non-zero RAM global initializers `(ram_addr, init_bytes)` copied at startup.
    pub ram_inits: Vec<(u32, Vec<u8>)>,
    pub slot_addrs: Vec<Vec<u32>>,
    pub val_addrs: HashMap<(u32, ValueId), u32>,
    pub val_sizes: HashMap<(u32, ValueId), u16>,
    /// Per-function static return buffer for `> 4B` and `3B` aggregate return values
    /// (disjoint between `main` and each ISR call tree to prevent preemption corruption).
    pub fn_ret_buf: Vec<u32>,
    /// Per-function hardware SP-relative frame size in bytes for `#[reentrant]` functions
    /// (`None` for static `r9`-relative Uchiguri functions).
    pub fn_sp_frame_size: Vec<Option<u32>>,
    /// Maps NVIC vector byte offset (e.g. `0x40` for IRQ 0) -> ISR function index.
    pub irq_vectors: BTreeMap<u32, usize>,
}

impl LayoutArm {
    /// Returns a map of static RAM global IDs to their assigned SRAM byte addresses.
    pub fn ram_global_addrs(&self) -> HashMap<u32, u32> {
        self.global_locs
            .iter()
            .filter_map(|(&gid, &loc)| match loc {
                GlobalLoc::Ram(addr) => Some((gid as u32, addr)),
                _ => None,
            })
            .collect()
    }
}

pub fn resolve_variant(program: &IrProgram) -> ArmVariant {
    if let Some(t) = &program.target
        && let Ok(TargetCpu::Arm(v)) = t.resolved_cpu()
    {
        return v;
    }
    ArmVariant::CortexM33
}

pub fn type_size(program: &IrProgram, ty: &IrType) -> u16 {
    program.type_size(ty)
}

/// Number of leading scalar parameters passed in `r0..r3` for internal ARM32 calls (#266).
pub fn reg_param_count(program: &IrProgram, fid: u32) -> usize {
    let f = &program.functions[fid as usize];
    if program.is_isr_root(f) {
        return 0;
    }
    let mut n = 0;
    for i in 0..f.param_count.min(4) {
        let sz = type_size(program, &f.locals[i].ty);
        if matches!(sz, 1 | 2 | 4) {
            n += 1;
        } else {
            break;
        }
    }
    n
}

/// Stack-passed overflow argument layout `(aligned_total_bytes, Vec<(param_idx, sp_off, byte_size)>)`
/// for `#[reentrant]` callees whose parameters exceed `r0..r3` or include aggregates (#533).
pub fn reentrant_stack_args(program: &IrProgram, fid: u32) -> (u32, Vec<(usize, u32, u16)>) {
    let f = &program.functions[fid as usize];
    let reg_n = reg_param_count(program, fid);
    let mut cur = 0u32;
    let mut args = Vec::new();
    for i in reg_n..f.param_count {
        let sz = type_size(program, &f.locals[i].ty);
        args.push((i, cur, sz));
        cur += align_up(u32::from(sz).max(1), 4);
    }
    (align_up(cur, 8), args)
}

fn validate_arm_isr_reachability(
    program: &IrProgram,
    callees: &[Vec<usize>],
    main_roots: &[usize],
    isr_roots: &[usize],
    fn_sp_frame_size: &[Option<u32>],
) -> Result<(), String> {
    let n = program.functions.len();
    if n == 0 || isr_roots.is_empty() {
        return Ok(());
    }
    let mut main_reach = vec![false; n];
    for &r in main_roots {
        if r < n {
            aun_ir::call_graph::mark_reachable(r, callees, &mut main_reach);
        }
    }
    let mut isr_reaches: Vec<Vec<bool>> = Vec::with_capacity(isr_roots.len());
    for &r in isr_roots {
        let mut flags = vec![false; n];
        if r < n {
            aun_ir::call_graph::mark_reachable(r, callees, &mut flags);
        }
        isr_reaches.push(flags);
    }
    for i in 0..n {
        let f = &program.functions[i];
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        // A hardware-SP `#[reentrant]` function with no static aggregate return buffer and no
        // non-atomic depth-counter global is safe to share across `main` and ISRs (#533).
        let rsz = type_size(program, &f.ret_ty);
        let uses_static_ret_buf = rsz == 3 || rsz > 4;
        let has_depth_global = program.reentrant_budgets.contains_key(&f.id);
        if fn_sp_frame_size[i].is_some() && !uses_static_ret_buf && !has_depth_global {
            continue;
        }
        let isr_count = isr_reaches.iter().filter(|flags| flags[i]).count();
        if main_reach[i] && isr_count > 0 {
            return Err(format!(
                "re-entrancy hazard: function `{}` is reachable from both `main` and an ISR (mark non-recursive helpers `#[reentrant]` so they can be cloned)",
                f.name
            ));
        }
        if isr_count >= 2 {
            return Err(format!(
                "re-entrancy hazard: function `{}` is reachable from multiple ISRs",
                f.name
            ));
        }
    }
    Ok(())
}

/// Cycle-aware ARM call-tree placement (#533):
/// - Non-reentrant functions receive static `r9`-pinned *Uchiguri* frames (`fn_ram_base`).
/// - `#[reentrant]` functions allocate hardware SP frames (`fn_sp_frame_size`), consuming 0 bytes
///   of static `r9` SRAM and allowing recursion when every function in a cycle is `#[reentrant]`.
/// - Returns `(worst_case_stack_bytes, unresolved_outer_cycle_backedges)`.
#[allow(clippy::too_many_arguments)]
fn place_arm_call_tree(
    fn_idx: usize,
    is_isr_root: bool,
    program: &IrProgram,
    callees: &[Vec<usize>],
    fn_ram_size: &[u32],
    fn_sp_frame_size: &[Option<u32>],
    fn_stack_args_size: &[u32],
    cur_ram: u32,
    ram_limit: u32,
    fn_ram_base: &mut [Option<u32>],
    ram_peak: &mut u32,
    visit_stack: &mut Vec<usize>,
) -> Result<(u32, Vec<(usize, u32)>), String> {
    if let Some(pos) = visit_stack.iter().position(|&w| w == fn_idx) {
        let cycle = &visit_stack[pos..];
        for &w in cycle {
            if fn_sp_frame_size[w].is_none() {
                return Err(format!(
                    "recursive call detected without #[reentrant] on ARM (function `{}`)",
                    program.functions[w].name
                ));
            }
        }
        let cycle_per_iter_stack: u32 = cycle.iter().fold(0u32, |acc, &w| {
            acc.saturating_add(32)
                .saturating_add(fn_sp_frame_size[w].unwrap_or(0))
                .saturating_add(fn_stack_args_size[w])
        });
        let enforced_min = cycle
            .iter()
            .filter_map(|&w| program.reentrant_budgets.get(&program.functions[w].id))
            .filter(|b| b.enforced)
            .map(|b| u32::from(b.max_depth))
            .min();
        let any_min = cycle
            .iter()
            .filter_map(|&w| program.reentrant_budgets.get(&program.functions[w].id))
            .map(|b| u32::from(b.max_depth))
            .min();
        let depth_mult = enforced_min.or(any_min).unwrap_or(1);
        return Ok((
            0,
            vec![(pos, depth_mult.saturating_mul(cycle_per_iter_stack))],
        ));
    }

    let eff_end = if fn_sp_frame_size[fn_idx].is_some() {
        cur_ram
    } else {
        let actual_base = align_up(cur_ram, 4);
        let eff = fn_ram_base[fn_idx].map_or(actual_base, |p| p.max(actual_base));
        let end = eff
            .checked_add(fn_ram_size[fn_idx])
            .ok_or_else(|| "RAM address overflow during ARM Uchiguri placement".to_string())?;
        let limit_excl = u64::from(ram_limit) + 1;
        if u64::from(end) > limit_excl {
            return Err(format!(
                "RAM overflow during ARM Uchiguri placement (need 0x{end:06X}, limit 0x{ram_limit:06X})"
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
    for &child in &callees[fn_idx] {
        let arg_bytes = if fn_sp_frame_size[child].is_some() {
            fn_stack_args_size[child]
        } else {
            0
        };
        let (child_stk, child_backedges) = place_arm_call_tree(
            child,
            false,
            program,
            callees,
            fn_ram_size,
            fn_sp_frame_size,
            fn_stack_args_size,
            eff_end,
            ram_limit,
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
        32u32.saturating_add(fn_sp_frame_size[fn_idx].unwrap_or(0))
    };
    let total = self_frame_stack
        .saturating_add(self_cycle_extra)
        .saturating_add(max_child_stack);
    Ok((total, outer_backedges))
}

fn eval_init_bytes_le(program: &IrProgram, g: &IrGlobal) -> Vec<u8> {
    let sz = program.type_size_u32(&g.ty) as usize;
    let mut raw = vec![0u8; sz];
    let n = g.init.len().min(sz);
    raw[..n].copy_from_slice(&g.init[..n]);
    raw
}

fn is_zero_bytes(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

fn align_up(addr: u32, align: u32) -> u32 {
    if align <= 1 {
        return addr;
    }
    (addr + align - 1) & !(align - 1)
}

fn space_is_xip(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l.contains("xip") || l.contains("flash") || l.contains("rom") || l == "code"
}

fn space_is_sram_code(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l == "sramcode"
        || l == "sram_code"
        || l == "ramcode"
        || l == "ram_code"
        || l == "fastcode"
        || l == "fast_code"
}

fn space_is_state_frame(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l == "scratchx" || l == "scratch_x" || l == "stateram" || l == "state_ram"
}

fn space_is_ram(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    !space_is_xip(name)
        && !space_is_sram_code(name)
        && (l.contains("ram") || l.contains("scratch") || l.contains("data") || l.contains("bss"))
}

pub fn compute_layout(program: &aun_ir::pipeline::PreparedIr) -> Result<LayoutArm, String> {
    let variant = resolve_variant(program);

    // Default RP2350 (Raspberry Pi Pico 2) memory map:
    // - XIP Flash: 0x1000_0000..=0x103F_FFFF (4 MiB)
    // - SRAM Data / State Frame: 0x2000_0000..=0x2007_FFFF (512 KiB)
    // - Hardware Stack: 0x2008_0000..=0x2008_1FFC (8 KiB Scratch X/Y)
    let mut xip_origin = 0x1000_0000u32;
    let mut xip_end = 0x103F_FFFFu32;
    let mut sram_code_spaces: Vec<SramCodeSpace> = Vec::new();
    let mut ram_start = 0x2000_0000u32;
    let mut ram_limit = 0x2007_FFFFu32;
    let mut dedicated_frame_range: Option<(u32, u32)> = None;
    let mut stack_top = 0x2008_1FF8u32;
    let mut stack_budget = 0x1000u32;

    let mut xip_space_name: Option<String> = None;
    let mut state_frame_space_name: Option<String> = None;
    let mut ram_space_name: Option<String> = None;

    if let Some(t) = &program.target {
        let mut found_ram = false;
        for sp in &t.spaces {
            let is_xip = sp.kind == IrAddrSpace::Code
                || (sp.kind == IrAddrSpace::Flat && space_is_xip(&sp.name));
            let is_sram_code = sp.kind == IrAddrSpace::SramCode
                || (sp.kind == IrAddrSpace::Flat && space_is_sram_code(&sp.name));
            let is_state_frame = sp.kind == IrAddrSpace::StateFrame
                || (sp.kind == IrAddrSpace::Flat && space_is_state_frame(&sp.name));
            let is_ram = matches!(
                sp.kind,
                IrAddrSpace::Ram | IrAddrSpace::Data | IrAddrSpace::IData | IrAddrSpace::XData
            ) || (sp.kind == IrAddrSpace::Flat && space_is_ram(&sp.name));

            if is_xip {
                xip_origin = sp.start;
                xip_end = sp.end;
                xip_space_name = Some(sp.name.clone());
            } else if is_sram_code {
                sram_code_spaces.push(SramCodeSpace {
                    name: sp.name.clone(),
                    start: align_up(sp.start, 4),
                    end: sp.end,
                });
            } else if is_state_frame {
                dedicated_frame_range = Some((sp.start, sp.end));
                state_frame_space_name = Some(sp.name.clone());
            } else if is_ram && !found_ram {
                ram_start = sp.start;
                ram_limit = sp.end;
                ram_space_name = Some(sp.name.clone());
                found_ram = true;
            }
        }
        if !found_ram && let Some((fs, fe)) = dedicated_frame_range {
            ram_start = fs;
            ram_limit = fe;
            ram_space_name = state_frame_space_name.take();
            dedicated_frame_range = None;
        }
        if let Some(stk) = t.stacks.first() {
            stack_top = (stk.end.saturating_add(1)) & !7;
            stack_budget = stk.end.saturating_sub(stk.start).saturating_add(1);
        }
    }
    let sram_code_range = sram_code_spaces.first().map(|s| (s.start, s.end));
    let primary_sram_code_name = sram_code_spaces.first().map(|s| s.name.as_str());

    // Decide XIP vs SRAM code placement for each function:
    // Explicit `#[space(Name)]` takes precedence; otherwise when an `SramCode` space is
    // declared, `#[hot]` functions and `#[interrupt]` handlers default to the primary SRAM
    // code space. `#[space(Name, recursive)]` propagates transitively across the call graph,
    // stopping at any callee with an explicit `#[space(...)]` or `#[cold]`.
    let callees = aun_ir::call_graph::build_call_graph(program);
    let mut fn_code_space = Vec::with_capacity(program.functions.len());
    for f in &program.functions {
        let cs = if let Some(sp_name) = program.fn_spaces.get(&f.id) {
            if let Some(idx) = sram_code_spaces.iter().position(|s| s.name == *sp_name) {
                CodeSpace::Sram(idx)
            } else if xip_space_name.as_deref() == Some(sp_name.as_str()) {
                CodeSpace::Xip
            } else {
                return Err(format!(
                    "ARM function `{}` cannot be placed in non-code space `{sp_name}`",
                    f.name
                ));
            }
        } else if !sram_code_spaces.is_empty() && (f.is_hot || program.is_isr_root(f)) {
            CodeSpace::Sram(0)
        } else {
            CodeSpace::Xip
        };
        fn_code_space.push(cs);
    }

    // Transitive propagation for `#[space(Name, recursive)]` roots (#263).
    for (root_idx, f) in program.functions.iter().enumerate() {
        if !program.fn_spaces_recursive.contains(&f.id) {
            continue;
        }
        let target_cs = fn_code_space[root_idx];
        let mut stack = vec![root_idx];
        let mut visited = HashSet::new();
        visited.insert(root_idx);
        while let Some(cur) = stack.pop() {
            for &callee_idx in &callees[cur] {
                if !visited.insert(callee_idx) {
                    continue;
                }
                let cf = &program.functions[callee_idx];
                // Stop propagation at callees with explicit `#[space(...)]` or `#[cold]`.
                if program.fn_spaces.contains_key(&cf.id) || program.fn_cold.contains(&cf.id) {
                    continue;
                }
                fn_code_space[callee_idx] = target_cs;
                stack.push(callee_idx);
            }
        }
    }

    let overlays = crate::overlay::Plan::build(
        program,
        &callees,
        primary_sram_code_name,
        &mut fn_code_space,
    )?;
    // Place globals (ROM consts in XIP Flash, fixed-address MMIO as-is, mutable statics in RAM
    // or explicitly requested `state_frame` space).
    let mut ram_cur = align_up(ram_start, 4);
    let mut frame_static_cur = dedicated_frame_range.map(|(fs, _)| align_up(fs, 4));
    let mut global_locs = HashMap::new();
    let mut ram_inits = Vec::new();
    for (idx, g) in program.globals.iter().enumerate() {
        let sz = program.type_size_u32(&g.ty).max(1);
        if let Some(fixed) = g.fixed_addr {
            global_locs.insert(idx, GlobalLoc::Ram(fixed));
            if g.mutable && !g.in_rom && !g.volatile {
                let bytes = eval_init_bytes_le(program, g);
                ram_inits.push((fixed, bytes));
            }
            continue;
        }
        if g.in_rom || !g.mutable {
            global_locs.insert(idx, GlobalLoc::Rom(idx));
        } else {
            let align = if sz >= 4 {
                4
            } else if sz >= 2 {
                2
            } else {
                1
            };
            let place_in_frame = if let Some(ref gsp) = g.space {
                if state_frame_space_name.as_deref() == Some(gsp.as_str()) {
                    true
                } else if ram_space_name.as_deref() == Some(gsp.as_str()) {
                    false
                } else if xip_space_name.as_deref() == Some(gsp.as_str())
                    || sram_code_spaces.iter().any(|s| s.name == *gsp)
                {
                    return Err(format!(
                        "ARM mutable static `{}` cannot be placed in code space `{gsp}`",
                        g.name
                    ));
                } else {
                    false
                }
            } else {
                false
            };

            if place_in_frame
                && let (Some(fcur), Some((_, flim))) =
                    (frame_static_cur.as_mut(), dedicated_frame_range)
            {
                let addr = align_up(*fcur, align);
                if addr.saturating_add(sz) > flim.saturating_add(1) {
                    return Err(format!(
                        "ARM state_frame overflow placing global `{}` ({sz} bytes)",
                        g.name
                    ));
                }
                global_locs.insert(idx, GlobalLoc::Ram(addr));
                let bytes = eval_init_bytes_le(program, g);
                // Dedicated state_frame is outside `ram_start..ram_bss_end`, so always initialize.
                ram_inits.push((addr, bytes));
                *fcur = addr + sz;
            } else {
                let addr = align_up(ram_cur, align);
                if addr.saturating_add(sz) > ram_limit.saturating_add(1) {
                    return Err(format!(
                        "ARM SRAM overflow placing global `{}` ({sz} bytes)",
                        g.name
                    ));
                }
                global_locs.insert(idx, GlobalLoc::Ram(addr));
                let bytes = eval_init_bytes_le(program, g);
                if !is_zero_bytes(&bytes) {
                    ram_inits.push((addr, bytes));
                }
                ram_cur = addr + sz;
            }
        }
    }

    let ram_bss_end = ram_cur;

    // If a dedicated state-frame space (e.g. RP2350 `ScratchX : state_frame @ 0x20080000..0x20080FFF`)
    // was declared, pin `r9` to its base and place Uchiguri frames after any explicit globals there.
    let (frame_base, frame_region_start, frame_region_limit) =
        if let Some((fs, fe)) = dedicated_frame_range {
            let base = align_up(fs, 4);
            let start = align_up(frame_static_cur.unwrap_or(base), 4);
            (base, start, fe)
        } else {
            let base = align_up(ram_cur, 4);
            (base, base, ram_limit)
        };
    let mut frame_cur = frame_region_start;

    // Per-function local slots and SSA values via liveness-colored frame allocation.
    // Non-reentrant functions use static `r9`-pinned Uchiguri SRAM frames; `#[reentrant]`
    // functions allocate hardware SP-relative frames (#533) and consume 0 static `r9` bytes.
    let mut fn_ram_size = vec![0u32; program.functions.len()];
    let mut fn_sp_frame_size: Vec<Option<u32>> = vec![None; program.functions.len()];
    let mut fn_stack_args_size = vec![0u32; program.functions.len()];
    let mut fn_slot_rel: Vec<Vec<u32>> = Vec::with_capacity(program.functions.len());
    let mut fn_val_rel: Vec<Vec<(ValueId, u16, u32)>> = Vec::with_capacity(program.functions.len());

    for (fid, f) in program.functions.iter().enumerate() {
        let fl = aun_ir::frame_alloc::layout_function_frame(program, f, 4, 4);
        if f.is_reentrant && !f.is_test && !f.blocks.is_empty() && !program.is_isr_root(f) {
            fn_sp_frame_size[fid] = Some(align_up(fl.frame_size, 8));
            fn_ram_size[fid] = 0;
            fn_stack_args_size[fid] = reentrant_stack_args(program, fid as u32).0;
        } else {
            fn_ram_size[fid] = fl.frame_size;
        }
        fn_slot_rel.push(fl.slot_offs);
        fn_val_rel.push(fl.val_offs);
    }

    // Call graph already built above (`callees`, includes `StateDispatch` edges).
    let main_idx = program
        .entry_fn
        .map(|id| id as usize)
        .filter(|&i| i < program.functions.len() && !program.functions[i].blocks.is_empty())
        .or_else(|| {
            program
                .functions
                .iter()
                .position(|f| f.name == "main" && !f.is_test && !f.blocks.is_empty())
        });

    let mut isr_roots = Vec::new();
    let mut irq_vectors: BTreeMap<u32, usize> = BTreeMap::new();
    for (idx, f) in program.functions.iter().enumerate() {
        if program.is_isr_root(f) && !f.blocks.is_empty() {
            isr_roots.push(idx);
            if let Some(src_name) = &f.interrupt_source
                && let Some(t) = &program.target
                && let Some(vec_off) = t
                    .interrupt_controllers
                    .iter()
                    .flat_map(|ic| ic.sources.iter())
                    .find(|s| s.name == *src_name)
                    .map(|s| s.vector_addr as u32)
            {
                if !(8..68 * 4).contains(&vec_off) || (vec_off & 3) != 0 {
                    return Err(format!(
                        "ARM interrupt vector offset 0x{vec_off:04X} for `{}` out of range (expected 4-byte aligned 0x0008..0x010C)",
                        f.name
                    ));
                }
                irq_vectors.insert(vec_off, idx);
            }
        }
    }

    let pre_init_idx = program
        .pre_init_fn
        .map(|id| id as usize)
        .filter(|&i| i < program.functions.len() && !program.functions[i].blocks.is_empty());

    // Validate `#[pre_init]` safety: it runs before SRAM code copy, `.bss` zero-fill, and
    // `.data` initializer copy, so it and all transitively reachable callees must remain in
    // XIP Flash, make no indirect calls, and never access non-fixed RAM globals (#929).
    if let Some(pi) = pre_init_idx {
        let mut visited = HashSet::new();
        let mut stack = vec![pi];
        while let Some(u) = stack.pop() {
            if !visited.insert(u) {
                continue;
            }
            let f = &program.functions[u];
            if fn_code_space[u] != CodeSpace::Xip {
                return Err(format!(
                    "`#[pre_init]` cannot reach SRAM-resident function `{}` (runs before SRAM code copy)",
                    f.name
                ));
            }
            for bb in &f.blocks {
                for inst in &bb.insts {
                    match inst {
                        aun_ir::IrInst::CallIndirect { .. } => {
                            return Err(format!(
                                "`#[pre_init]` function `{}` (or callee `{}`) cannot perform indirect calls",
                                program.functions[pi].name, f.name
                            ));
                        }
                        aun_ir::IrInst::AddrGlobal { global, .. } => {
                            let g = &program.globals[*global as usize];
                            if !g.in_rom && g.fixed_addr.is_none() {
                                return Err(format!(
                                    "`#[pre_init]` cannot access RAM global `{}` (called via `{}` before `.bss`/`.data` initialization)",
                                    g.name, f.name
                                ));
                            }
                        }
                        _ => {}
                    }
                }
            }
            for &v in &callees[u] {
                if !visited.contains(&v) {
                    stack.push(v);
                }
            }
        }
    }

    let mut main_roots: Vec<usize> = main_idx.into_iter().collect();
    if let Some(pi) = pre_init_idx
        && !main_roots.contains(&pi)
    {
        main_roots.push(pi);
    }
    validate_arm_isr_reachability(
        program,
        &callees,
        &main_roots,
        &isr_roots,
        &fn_sp_frame_size,
    )?;

    // Partition functions into contexts (0 = main/default, 1 + i = isr_roots[i]) so each
    // context gets its own disjoint aggregate return buffer (`> 4B` and `3B` returns).
    let mut fn_ctx = vec![0usize; program.functions.len()];
    for (i, &root) in isr_roots.iter().enumerate() {
        let mut stack = vec![root];
        while let Some(u) = stack.pop() {
            if fn_ctx[u] == 1 + i {
                continue;
            }
            fn_ctx[u] = 1 + i;
            for &v in &callees[u] {
                if fn_ctx[v] != 1 + i {
                    stack.push(v);
                }
            }
        }
    }
    let mut ctx_max_ret = vec![0u32; 1 + isr_roots.len()];
    for (fid, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        let rsz = type_size(program, &f.ret_ty) as u32;
        if rsz == 3 || rsz > 4 {
            let c = fn_ctx[fid];
            ctx_max_ret[c] = ctx_max_ret[c].max(rsz);
        }
    }
    let mut ctx_ret_buf = vec![frame_base; 1 + isr_roots.len()];
    if ctx_max_ret[0] > 0 {
        let end = align_up(frame_cur + ctx_max_ret[0], 4);
        if end > frame_region_limit.saturating_add(1) {
            return Err("ARM SRAM overflow reserving aggregate return buffer".to_string());
        }
        ctx_ret_buf[0] = frame_cur;
        frame_cur = end;
    }

    let mut fn_ram_base: Vec<Option<u32>> = vec![None; program.functions.len()];
    let mut frame_peak = frame_cur;
    let mut visit_stack = Vec::new();

    // Each non-ISR call pushes `{used r4..r8,r10..r11, lr}` (up to 32 bytes) onto MSP,
    // plus any SP-relative frame & outgoing stack args for `#[reentrant]` functions (#533).
    let mut max_main_stack = if let Some(m) = main_idx {
        place_arm_call_tree(
            m,
            false,
            program,
            &callees,
            &fn_ram_size,
            &fn_sp_frame_size,
            &fn_stack_args_size,
            frame_cur,
            frame_region_limit,
            &mut fn_ram_base,
            &mut frame_peak,
            &mut visit_stack,
        )?
        .0
    } else {
        0
    };
    if let Some(pi) = pre_init_idx {
        let pi_stack = place_arm_call_tree(
            pi,
            false,
            program,
            &callees,
            &fn_ram_size,
            &fn_sp_frame_size,
            &fn_stack_args_size,
            frame_cur,
            frame_region_limit,
            &mut fn_ram_base,
            &mut frame_peak,
            &mut visit_stack,
        )?
        .0;
        max_main_stack = max_main_stack.max(pi_stack);
    }

    // Place each ISR tree disjointly after `frame_peak`.
    // Cortex-M33 hardware exception frame = 32 bytes (r0-r3, r12, lr, pc, xpsr)
    // + up to 4 bytes ARMv8-M CCR.STKALIGN 8-byte alignment padding = 36 bytes,
    // plus ISR prologue `push {r4, r5, r6, r7, r9, lr}` = 24 bytes -> 60 bytes per ISR level.
    let mut isr_stack = 0u32;
    for (i, isr_root) in isr_roots.iter().copied().enumerate() {
        let mut isr_start = align_up(frame_peak, 4);
        if ctx_max_ret[1 + i] > 0 {
            let end = align_up(isr_start + ctx_max_ret[1 + i], 4);
            if end > frame_region_limit.saturating_add(1) {
                return Err("ARM SRAM overflow reserving ISR aggregate return buffer".to_string());
            }
            ctx_ret_buf[1 + i] = isr_start;
            isr_start = end;
            frame_peak = frame_peak.max(end);
        }
        let depth = place_arm_call_tree(
            isr_root,
            true,
            program,
            &callees,
            &fn_ram_size,
            &fn_sp_frame_size,
            &fn_stack_args_size,
            isr_start,
            frame_region_limit,
            &mut fn_ram_base,
            &mut frame_peak,
            &mut visit_stack,
        )?
        .0;
        let extra_high_bytes =
            crate::codegen::inline_asm::isr_extra_high_saved_count(&program.functions[isr_root])
                * 4;
        isr_stack += 60 + extra_high_bytes + depth;
    }

    let fn_ret_buf: Vec<u32> = fn_ctx.iter().map(|&c| ctx_ret_buf[c]).collect();

    // Place any remaining unreached non-reentrant functions (e.g. `pub` library exports).
    for idx in 0..program.functions.len() {
        let f = &program.functions[idx];
        if f.is_test
            || f.blocks.is_empty()
            || fn_ram_base[idx].is_some()
            || fn_sp_frame_size[idx].is_some()
        {
            continue;
        }
        let base = align_up(frame_peak, 4);
        let end = base + fn_ram_size[idx];
        if end > frame_region_limit.saturating_add(1) {
            return Err(format!(
                "ARM SRAM overflow placing function `{}` (need 0x{end:08X}, limit 0x{frame_region_limit:08X})",
                f.name
            ));
        }
        fn_ram_base[idx] = Some(base);
        frame_peak = frame_peak.max(end);
    }

    let uses_div_fixed32 = program.functions.iter().any(|f| {
        !f.is_test
            && f.blocks.iter().any(|b| {
                b.insts.iter().any(|i| {
                    matches!(
                        i,
                        aun_ir::IrInst::BinOp {
                            op: aun_ir::IrBinOp::Div,
                            ty: IrType::Fixed {
                                base: aun_ir::IntType::I32 | aun_ir::IntType::U32,
                                frac_bits,
                            },
                            ..
                        } if *frac_bits > 0
                    )
                })
            })
    });
    let helper_stack = if uses_div_fixed32 { 24 } else { 0 };
    let max_stack_bytes = max_main_stack + isr_stack + helper_stack + 4;
    if max_stack_bytes > stack_budget {
        return Err(format!(
            "ARM hardware stack overflow: worst-case {max_stack_bytes} bytes exceeds stack budget {stack_budget} bytes"
        ));
    }

    let mut slot_addrs = Vec::with_capacity(program.functions.len());
    let mut val_addrs = HashMap::new();
    let mut val_sizes = HashMap::new();
    for idx in 0..program.functions.len() {
        if fn_sp_frame_size[idx].is_some() {
            slot_addrs.push(fn_slot_rel[idx].clone());
            for &(vid, sz, rel) in &fn_val_rel[idx] {
                val_addrs.insert((idx as u32, vid), rel);
                val_sizes.insert((idx as u32, vid), sz);
            }
        } else {
            let rb = fn_ram_base[idx].unwrap_or(frame_base);
            slot_addrs.push(fn_slot_rel[idx].iter().map(|&rel| rb + rel).collect());
            for &(vid, sz, rel) in &fn_val_rel[idx] {
                val_addrs.insert((idx as u32, vid), rb + rel);
                val_sizes.insert((idx as u32, vid), sz);
            }
        }
    }

    let ram_used_end = if dedicated_frame_range.is_some() {
        ram_cur
    } else {
        frame_peak
    };

    Ok(LayoutArm {
        variant,
        xip_origin,
        xip_end,
        sram_code_range,
        sram_code_spaces,
        ram_start,
        ram_bss_end,
        ram_end: ram_limit,
        ram_used_end,
        frame_base,
        stack_top,
        stack_budget,
        max_stack_bytes,
        overlays,
        fn_code_space,
        global_locs,
        ram_inits,
        slot_addrs,
        val_addrs,
        val_sizes,
        fn_ret_buf,
        fn_sp_frame_size,
        irq_vectors,
    })
}
