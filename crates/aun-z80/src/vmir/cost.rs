//! Exact post-peephole LIR cost of the ways to compile a function with VMIR.
//!
//! Every candidate is lowered to typed LIR, run through the real per-function Z80 peepholes and
//! `relax_jp_to_jr`, and compared on exact code bytes and loop-weighted T-states.

use crate::CompileOptions;
use crate::analysis::{ProgramAnalysis, RematProgramInfo, z80_sym};
use crate::codegen::SharedHelpers;
use crate::features::ShadowOptIn;
use crate::lir::{LirEmission, LirInst, LirItem, LirLine, relax_jp_to_jr};
use crate::overlay::{OverlayOwner, OverlayPlan};
use crate::peephole::{ModuleCalleeSummaries, SingleFnSummary};
use crate::regalloc::RegMask;
use crate::uchiguri::{FnRamFrame, RamLayout};
use crate::vmir::isel::VmirCompiledFn;
use crate::vmir::regalloc::{RegAllocConfig, RegAllocStats};
use aun_ir::{IrProgram, OptGoal};
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

/// Exact post-peephole, post-`relax_jp_to_jr` cost metrics for one Z80 function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FnLirCost {
    /// Final encoded Z80 code + inline jump-table size in bytes.
    pub bytes: u32,
    /// Loop-depth-weighted Z80 T-states (`10^min(depth, 3)` per basic block).
    pub weighted_tstates: u64,
    /// Static Uchiguri frame bytes (`VmirCompiledFn::frame_bytes`).
    pub frame_bytes: u16,
    /// Number of shadow bank-switch instructions (`exx` / `ex af, af'`), which still constrain
    /// split points and hoisting/sinking across bank boundaries in `outliner` under `OptGoal::Size`.
    pub shadow_switches: u32,
}

/// Result of measuring an alternate VMIR candidate (e.g. main-bank-only fallback).
pub(crate) struct VmirProbeResult {
    pub cost: FnLirCost,
    pub summary: Option<SingleFnSummary>,
}

/// All that the cost of a compiled variant depends on besides its function.
#[derive(PartialEq)]
struct PeepholeInput {
    lines: Vec<LirLine>,
    private: Vec<(u16, u16)>,
    clobbers_bc: bool,
    frame_bytes: u16,
}

/// Costs of the variants of one function measured so far. Many allocator settings lead to the same
/// code, and optimizing it takes most of the time of a trial.
#[derive(Default)]
pub(crate) struct MeasuredVariants(RefCell<Vec<(PeepholeInput, FnLirCost)>>);

/// Reusable immutable (`Sync`) layout + resident overlay plan for parallel single-function
/// cost probing (#1016).
pub(crate) struct VmirCostProbe {
    layout: RamLayout,
    helpers: SharedHelpers,
    in_overlay: Vec<bool>,
    remat_info: RematProgramInfo,
    probe_fn_base: u16,
    any_fn_allows_shadow: bool,
    #[cfg(test)]
    callee_dummy_base: u16,
}

fn collect_fixed_global_ranges(program: &IrProgram) -> Vec<(u32, u32)> {
    program
        .globals
        .iter()
        .filter_map(|g| {
            let fa = g.fixed_addr?;
            let sz = u32::from(program.type_size(&g.ty).max(1));
            Some((fa, fa.saturating_add(sz)))
        })
        .collect()
}

/// Picks a synthetic 256-byte-aligned `ram_base` with generous headroom (`>= 0x1800` bytes
/// below `0xFFFF` and free of fixed-address globals in `[base .. base + 0x1400)`) so
/// `probe_fn_base` and dummy callee slots are guaranteed `>= ram_base` and never wrap `u16`
/// even on programs with hundreds of functions (#995).
fn choose_synthetic_ram_base(fixed_ranges: &[(u32, u32)]) -> u16 {
    for cand in [0x4000u16, 0x2000, 0x6000, 0x8000, 0x1000, 0x0400] {
        let lo = u32::from(cand);
        let hi = lo + 0x1400;
        if fixed_ranges.iter().all(|&(fs, fe)| fe <= lo || fs >= hi) {
            return cand;
        }
    }
    0x4000
}

impl VmirCostProbe {
    /// Builds a deterministic synthetic [`RamLayout`] once per program in $O(G + L)$ time
    /// so individual candidate functions can be lowered and cost-compared on demand without
    /// ever wrapping `u16` RAM addresses (#995).
    pub(crate) fn new(
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        opts: &CompileOptions,
    ) -> Self {
        let fixed_ranges = collect_fixed_global_ranges(program);
        let ram_base = choose_synthetic_ram_base(&fixed_ranges);
        // Synthetic memory map (strictly monotonic, zero u16 wrap for arbitrary function counts):
        // - `[ram_base + 0x0010 .. ram_base + 0x0FFF]`: active probed function's frame + scratch
        //   (`addr - ram_base` always in `0x0010..0x0FFF`, so `fmt_uchiguri_imm` ALWAYS emits
        //   positive `SymExpr::SymOffset("__aun_ram", off)` for every private-RAM peephole).
        // - `[ram_base + 0x1000 .. ram_base + 0x13FF]`: shared dummy callee param/scratch region
        //   disjoint from `probe_fn_base` (never accumulates all functions sequentially).
        // - `[ram_base + 0x1400 .. ram_base + 0x7EFF]`: machine stage + non-fixed globals
        //   (strictly `< ram_base + 0x8000` so every `__aun_ram + off` offset stays positive `i16`).
        let machine_has_boundaries: Vec<bool> = program
            .machines
            .iter()
            .map(|m| {
                m.states
                    .iter()
                    .any(|s| s.swap_boundary || s.overlay_slot.is_some())
            })
            .collect();
        let max_machine_payload = program
            .machines
            .iter()
            .map(|m| m.total_size.saturating_sub(m.payload_offset))
            .max()
            .unwrap_or(0);
        let stage_reserve = max_machine_payload.clamp(0x10, 0x1000);
        let probe_fn_base = ram_base.saturating_add(0x0010);
        let callee_dummy_base = ram_base.saturating_add(0x1000);
        let globals_start = align_up(
            ram_base
                .saturating_add(0x1400)
                .saturating_add(stage_reserve),
            256,
        );
        let globals_limit = u32::from(ram_base).saturating_add(0x7F00).min(0xFF00);

        let machine_stage_addr = if program.machines.is_empty() {
            None
        } else {
            Some(ram_base.saturating_add(0x1400))
        };

        let mut cursor = globals_start;
        let mut global_addrs = HashMap::with_capacity(program.globals.len());
        for (gid, g) in program.globals.iter().enumerate() {
            if g.in_rom || g.is_extern {
                continue;
            }
            let align = g.align.max(1);
            let size = program.type_size(&g.ty).max(1);
            let addr = if let Some(fa) = g.fixed_addr {
                fa as u16
            } else {
                let mut cand = u32::from(align_up(cursor, align));
                // Skip past any fixed-address global range so synthetic globals never alias MMIO.
                for _ in 0..fixed_ranges.len() {
                    if let Some(&(_, fe)) = fixed_ranges
                        .iter()
                        .find(|&&(fs, fe)| cand < fe && cand.saturating_add(u32::from(size)) > fs)
                    {
                        let rem = fe % u32::from(align);
                        cand = if rem == 0 {
                            fe
                        } else {
                            fe.saturating_add(u32::from(align) - rem)
                        };
                    } else {
                        break;
                    }
                }
                // Keep synthetic non-fixed globals strictly in `[globals_start .. globals_limit)`
                // so `addr - ram_base` is always a positive `i16` (`< 0x8000`).
                let placed = if cand < u32::from(globals_start)
                    || cand.saturating_add(u32::from(size)) >= globals_limit
                {
                    globals_start
                } else {
                    cand as u16
                };
                cursor = placed
                    .saturating_add(size)
                    .min(globals_limit.saturating_sub(1) as u16);
                placed
            };
            global_addrs.insert(gid as u32, addr);
        }

        // Map every function's dummy parameter/local slots into the shared `callee_dummy_base`
        // window so any memory-passed `Call` resolves to valid `__aun_ram + off` addresses
        // without colliding with `probe_fn_base` or wrapping `u16`.
        let mut slot_addrs = HashMap::new();
        let mut fn_frames = Vec::with_capacity(program.functions.len());
        for f in &program.functions {
            let mut foff = 0u16;
            for local in &f.locals {
                let sz = program.type_size(&local.ty).max(1);
                let rel = foff.min(0x01F0);
                slot_addrs.insert((f.id, local.id), callee_dummy_base.saturating_add(rel));
                foff = foff.saturating_add(sz).min(0x01F0);
            }
            fn_frames.push(FnRamFrame {
                func_id: f.id,
                name: f.name.clone(),
                locals_base: callee_dummy_base,
                locals_size: foff,
                scratch_base: callee_dummy_base.saturating_add(0x0200),
                scratch_size: 0,
                stack_depth: None,
            });
        }

        let layout = RamLayout {
            ram_base,
            init_ram_end: ram_base,
            overlay_base: probe_fn_base,
            ram_end: cursor.max(globals_start),
            init_bytes: Vec::new(),
            global_addrs: Arc::new(global_addrs),
            slot_addrs,
            global_entries: Vec::new(),
            fn_frames,
            machine_stage_addr,
            boundary_ram_regions: HashMap::new(),
        };

        let all_resident = OverlayPlan {
            machine_has_boundaries,
            fn_owner: vec![OverlayOwner::Resident; program.functions.len()],
            rom_global_owner: vec![OverlayOwner::Resident; program.globals.len()],
            ext_asm_owner: Vec::new(),
            ext_fn_owner: vec![OverlayOwner::Resident; program.externs.len()],
            blobs: Vec::new(),
            state_blob_indices: HashMap::new(),
            fn_resident_reasons: HashMap::new(),
        };

        // Helpers follow the real placement: overlay blobs are assembled without the shared
        // constant multiplies.
        let placement = crate::overlay::partition_program(program, &[]).ok();
        let in_overlay = (0..program.functions.len())
            .map(|fi| placement.as_ref().is_some_and(|p| p.is_fn_in_overlay(fi)))
            .collect();
        let helpers = SharedHelpers::compute(
            program,
            analysis,
            &layout,
            placement.as_ref().unwrap_or(&all_resident),
            opts,
        );
        let remat_info = analysis.remat_info(program, &layout);
        let any_fn_allows_shadow = crate::features::Z80FeatureSet::resolve(program, opts)
            .is_ok_and(|f| f.any_fn_allows_shadow(program));

        Self {
            layout,
            helpers,
            in_overlay,
            remat_info,
            probe_fn_base,
            any_fn_allows_shadow,
            #[cfg(test)]
            callee_dummy_base,
        }
    }

    /// Builds a lightweight single-function `RamLayout` for thread-safe parallel probing (#1016):
    /// contains only globals, `func.id`'s frame, and dummy `slot_addrs` for direct callees /
    /// HSM targets referenced by `func`.
    /// Constant-multiply helpers available where `func` is placed.
    pub(crate) fn shared_muls_for(&self, func: &aun_ir::IrFunction) -> &BTreeSet<u16> {
        static NONE: BTreeSet<u16> = BTreeSet::new();
        if self.in_overlay[func.id as usize] {
            &NONE
        } else {
            &self.helpers.shared_muls
        }
    }

    fn build_fn_probe_layout(&self, program: &IrProgram, func: &aun_ir::IrFunction) -> RamLayout {
        let mut seen_callees: HashSet<u32> = HashSet::new();
        let mut slot_addrs = HashMap::with_capacity(func.locals.len() + 8);
        let mut add_callee = |cid: u32| {
            if cid != func.id
                && seen_callees.insert(cid)
                && let Some(cf) = program.functions.get(cid as usize)
            {
                for local in &cf.locals {
                    if let Some(&addr) = self.layout.slot_addrs.get(&(cf.id, local.id)) {
                        slot_addrs.insert((cf.id, local.id), addr);
                    }
                }
            }
        };
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    aun_ir::IrInst::Call { func: cid, .. } => add_callee(*cid),
                    aun_ir::IrInst::StateDispatch {
                        machine_id, method, ..
                    } => {
                        if let Some(m) = program.machines.get(*machine_id as usize) {
                            for st in &m.states {
                                if let Some(&fid) = st.methods.get(method) {
                                    add_callee(fid);
                                }
                            }
                        }
                    }
                    aun_ir::IrInst::StateTransition { machine_id, .. } => {
                        if let Some(m) = program.machines.get(*machine_id as usize) {
                            for st in &m.states {
                                if let Some(fid) = st.on_enter {
                                    add_callee(fid);
                                }
                                if let Some(fid) = st.on_exit {
                                    add_callee(fid);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        RamLayout {
            ram_base: self.layout.ram_base,
            init_ram_end: self.layout.init_ram_end,
            overlay_base: self.probe_fn_base,
            ram_end: self.layout.ram_end,
            init_bytes: Vec::new(),
            global_addrs: Arc::clone(&self.layout.global_addrs),
            slot_addrs,
            global_entries: Vec::new(),
            fn_frames: vec![FnRamFrame {
                func_id: func.id,
                name: func.name.clone(),
                locals_base: self.probe_fn_base,
                locals_size: 0,
                scratch_base: self.probe_fn_base,
                scratch_size: 0,
                stack_depth: None,
            }],
            machine_stage_addr: self.layout.machine_stage_addr,
            boundary_ram_regions: HashMap::new(),
        }
    }

    /// Runs the per-function peepholes on a hand-written BCD helper to get its [`SingleFnSummary`]
    /// for the functions that call it (#1016).
    fn summarize_bcd_fn(
        &self,
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        opts: &CompileOptions,
        fi: usize,
        full_summaries: Arc<ModuleCalleeSummaries>,
    ) -> Option<SingleFnSummary> {
        let func = &program.functions[fi];
        let fa = &analysis.fns[fi];
        let sym = z80_sym(&func.name);
        let mut layout = self.build_fn_probe_layout(program, func);
        let (slots, size) = crate::uchiguri::uncompiled_fn_slots(program, func, fa);
        let mut private = Vec::new();
        for (local, rel) in func.locals.iter().zip(slots) {
            if let Some(rel) = rel {
                let addr = self.probe_fn_base.saturating_add(rel);
                layout.slot_addrs.insert((func.id, local.id), addr);
                private.push((addr, addr.saturating_add(program.type_size(&local.ty))));
            }
        }
        layout.fn_frames[0].locals_size = size;
        layout.ram_end = layout
            .ram_end
            .max(self.probe_fn_base.saturating_add(size).saturating_add(16));
        let mut raw = LirEmission::new();
        raw.emit_item(LirItem::Equ("__aun_ram".to_string(), layout.ram_base))
            .ok()?;
        if !crate::codegen::bcd::try_emit_bcd_fast_fn(opts, func, fa, &layout, &mut raw) {
            return None;
        }
        let mut no_bc = HashSet::new();
        if !analysis.fn_clobbers[fi].contains(RegMask::BC) {
            no_bc.insert(sym.clone());
        }
        Some(crate::peephole::summarize_single_fn_for_probe(
            raw,
            &HashMap::from([(sym, private)]),
            &no_bc,
            Some(&self.remat_info),
            full_summaries,
        ))
    }

    /// Measures the exact post-peephole LIR cost of one compiled candidate.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn measure_vmir_with_summaries(
        &self,
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        opts: &CompileOptions,
        fi: usize,
        compiled: &VmirCompiledFn,
        full_summaries: Arc<ModuleCalleeSummaries>,
        need_summary: bool,
        seen: Option<&MeasuredVariants>,
    ) -> Option<VmirProbeResult> {
        let func = &program.functions[fi];
        let sym = z80_sym(&func.name);
        self.emit_and_measure_vmir(
            program,
            analysis,
            opts,
            fi,
            func,
            &sym,
            compiled,
            full_summaries,
            need_summary,
            seen,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_and_measure_vmir(
        &self,
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        opts: &CompileOptions,
        fn_idx: usize,
        func: &aun_ir::IrFunction,
        sym: &str,
        compiled: &VmirCompiledFn,
        full_summaries: Arc<ModuleCalleeSummaries>,
        need_summary: bool,
        seen: Option<&MeasuredVariants>,
    ) -> Option<VmirProbeResult> {
        let (vmir_raw, fn_layout) = self.emit_vmir(program, analysis, fn_idx, compiled)?;
        let vmir_priv_vec = crate::peephole::collect_vmir_private_ranges(
            compiled,
            func.id,
            self.probe_fn_base,
            &fn_layout,
        );
        let clobbers_bc = compiled.clobber_mask.contains(RegMask::BC);
        let input = seen.map(|_| PeepholeInput {
            lines: vmir_raw.lines().to_vec(),
            private: vmir_priv_vec.clone(),
            clobbers_bc,
            frame_bytes: compiled.frame_bytes,
        });
        if let Some(seen) = seen
            && let Some((_, cost)) = seen
                .0
                .borrow()
                .iter()
                .find(|(k, _)| Some(k) == input.as_ref())
        {
            return Some(VmirProbeResult {
                cost: *cost,
                summary: None,
            });
        }
        let mut vmir_priv = HashMap::new();
        vmir_priv.insert(sym.to_string(), vmir_priv_vec);
        let mut vmir_no_bc = HashSet::new();
        if !clobbers_bc {
            vmir_no_bc.insert(sym.to_string());
        }
        let (vmir_opt, summary) = crate::peephole::optimize_single_fn_for_probe(
            vmir_raw,
            &vmir_priv,
            &vmir_no_bc,
            Some(&self.remat_info),
            full_summaries,
            need_summary,
        );
        let empty_callees = HashSet::new();
        let mut vmir_items =
            extract_and_superopt_fn_items(sym, &empty_callees, vmir_opt, opts.release);
        relax_jp_to_jr(&mut vmir_items);
        let cost = measure_lir_cost(&vmir_items, compiled.frame_bytes);
        if let (Some(seen), Some(input)) = (seen, input) {
            seen.0.borrow_mut().push((input, cost));
        }
        Some(VmirProbeResult { cost, summary })
    }

    fn emit_vmir(
        &self,
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        fn_idx: usize,
        compiled: &VmirCompiledFn,
    ) -> Option<(LirEmission, RamLayout)> {
        let func = &program.functions[fn_idx];
        let fn_base = self.probe_fn_base;
        let mut fn_layout = self.build_fn_probe_layout(program, func);
        fn_layout.fn_frames[0].locals_base = fn_base;
        fn_layout.fn_frames[0].locals_size = compiled.frame_bytes;
        fn_layout.fn_frames[0].scratch_base = fn_base.saturating_add(compiled.frame_bytes);
        fn_layout.fn_frames[0].scratch_size = 0;
        fn_layout.ram_end = fn_layout.ram_end.max(
            fn_base
                .saturating_add(compiled.frame_bytes)
                .saturating_add(16),
        );
        // Align `layout.slot_addrs` for local frame slots with VMIR's packed frame offsets so
        // `emit_vmir_compiled_fn_with_ctx` and `vmir_priv_vec` agree on every local address.
        for slot in &compiled.vmir.frame_slots {
            if let crate::vmir::FrameSlotKind::Local(lid) = slot.kind
                && let Some(&rel_off) = compiled.slot_offsets.get(&slot.id)
            {
                fn_layout
                    .slot_addrs
                    .insert((func.id, lid), fn_base.saturating_add(rel_off));
            }
        }
        let isr_frame = if func.interrupt_source.is_some() {
            let clobber_mask = analysis
                .fn_clobbers
                .get(fn_idx)
                .copied()
                .unwrap_or(compiled.clobber_mask)
                .union(compiled.clobber_mask);
            Some(
                crate::codegen::func::IsrFramePlan::compute(
                    func,
                    clobber_mask,
                    false,
                    false,
                    self.any_fn_allows_shadow,
                )
                .ok()?,
            )
        } else {
            None
        };
        let mut vmir_raw = LirEmission::new();
        vmir_raw
            .emit_item(LirItem::Equ("__aun_ram".to_string(), fn_layout.ram_base))
            .ok()?;
        let emit_ctx = crate::vmir::lower::VmirEmitCtx {
            overlay: None,
            isr_frame,
            shared_muls: Some(self.shared_muls_for(func)),
        };
        crate::vmir::lower::emit_vmir_compiled_fn_with_ctx(
            program,
            compiled,
            &fn_layout,
            &emit_ctx,
            &mut vmir_raw,
        )
        .ok()?;
        Some((vmir_raw, fn_layout))
    }
}

/// Partitions a call graph (`callees[u]` = direct callees of `u`) into bottom-up DAG waves
/// via iterative Tarjan SCC so every function's callees appear strictly in earlier waves
/// (mutually recursive SCCs are serialized deterministically at their topological level) (#1016).
pub(crate) fn partition_bottom_up_waves(callees: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = callees.len();
    if n == 0 {
        return Vec::new();
    }
    let mut index = vec![usize::MAX; n];
    let mut lowlink = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::with_capacity(n);
    let mut cur_index = 0usize;
    let mut sccs: Vec<Vec<usize>> = Vec::new();
    let mut scc_of = vec![usize::MAX; n];

    for root in 0..n {
        if index[root] != usize::MAX {
            continue;
        }
        let mut call_stack: Vec<(usize, usize)> = vec![(root, 0)];
        index[root] = cur_index;
        lowlink[root] = cur_index;
        cur_index += 1;
        tarjan_stack.push(root);
        on_stack[root] = true;

        while let Some((u, ci)) = call_stack.last_mut() {
            let u = *u;
            if *ci < callees[u].len() {
                let v = callees[u][*ci];
                *ci += 1;
                if v >= n {
                    continue;
                }
                if index[v] == usize::MAX {
                    index[v] = cur_index;
                    lowlink[v] = cur_index;
                    cur_index += 1;
                    tarjan_stack.push(v);
                    on_stack[v] = true;
                    call_stack.push((v, 0));
                } else if on_stack[v] {
                    lowlink[u] = lowlink[u].min(index[v]);
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[u]);
                }
                if lowlink[u] == index[u] {
                    let scc_id = sccs.len();
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        scc_of[w] = scc_id;
                        comp.push(w);
                        if w == u {
                            break;
                        }
                    }
                    comp.sort_unstable();
                    sccs.push(comp);
                }
            }
        }
    }

    let mut scc_level = vec![0usize; sccs.len()];
    let mut max_level = 0usize;
    for (sid, comp) in sccs.iter().enumerate() {
        let mut lvl = 0usize;
        for &u in comp {
            for &v in &callees[u] {
                if v < n {
                    let tv = scc_of[v];
                    if tv != sid {
                        lvl = lvl.max(scc_level[tv] + 1);
                    }
                }
            }
        }
        scc_level[sid] = lvl;
        max_level = max_level.max(lvl);
    }

    let mut parallel_at_level: Vec<Vec<usize>> = vec![Vec::new(); max_level + 1];
    let mut cyclic_at_level: Vec<Vec<Vec<usize>>> = vec![Vec::new(); max_level + 1];
    for (sid, comp) in sccs.into_iter().enumerate() {
        let lvl = scc_level[sid];
        if comp.len() == 1 {
            parallel_at_level[lvl].push(comp[0]);
        } else {
            cyclic_at_level[lvl].push(comp);
        }
    }

    let mut waves: Vec<Vec<usize>> = Vec::new();
    for lvl in 0..=max_level {
        if !parallel_at_level[lvl].is_empty() {
            parallel_at_level[lvl].sort_unstable();
            waves.push(std::mem::take(&mut parallel_at_level[lvl]));
        }
        cyclic_at_level[lvl].sort_by_key(|c| c[0]);
        for comp in &cyclic_at_level[lvl] {
            for &fi in comp {
                waves.push(vec![fi]);
            }
        }
    }
    waves
}

fn adopt_vmir_fn(
    program: &IrProgram,
    analysis: &mut ProgramAnalysis,
    normal_isrs_reaching: &HashMap<usize, Vec<usize>>,
    vmir_clobber_overrides: &mut HashMap<u32, RegMask>,
    fi: usize,
    compiled: VmirCompiledFn,
) {
    let fid = program.functions[fi].id;
    let chosen_sh = RegMask(compiled.clobber_mask.0 & RegMask::SHADOW_ALL.0);
    if chosen_sh != RegMask::NONE
        && let Some(reaching_isrs) = normal_isrs_reaching.get(&fi)
    {
        for &isr_idx in reaching_isrs {
            analysis.fn_clobbers[isr_idx] = analysis.fn_clobbers[isr_idx].union(chosen_sh);
        }
    }
    vmir_clobber_overrides.insert(fid, compiled.clobber_mask);
    analysis.vmir_fns.insert(fid, compiled);
}

/// Runs wave-parallel bottom-up VMIR compilation and exact single-function cost probing across
/// `program`, mutating `analysis.vmir_fns` and `analysis.fn_clobbers` deterministically (#1016).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_vmir_wave_probing(
    program: &IrProgram,
    analysis: &mut ProgramAnalysis,
    opts: &CompileOptions,
    features: crate::features::Z80FeatureSet,
    ix_reserved: bool,
    iy_reserved: bool,
    must_preserve_ix: &[bool],
    addr_taken_fns: &HashSet<usize>,
) {
    let n = program.functions.len();
    let fn_flags: Vec<(bool, bool)> =
        aun_ir::parallel::par_map_indexed(&program.functions, |fi, func| {
            if func.is_test
                || func.blocks.is_empty()
                || crate::codegen::bcd::is_bcd_fast_fn(opts, func, &analysis.fns[fi])
            {
                return (true, true);
            }
            (false, false)
        });
    if fn_flags.iter().all(|&(_, skip)| skip) {
        return;
    }

    let full_call_graph = aun_ir::call_graph::build_call_graph(program);
    let mut needs_summary = vec![false; n];
    let mut dfs_stack: Vec<usize> = fn_flags
        .iter()
        .enumerate()
        .filter_map(|(u, &(_, skip))| (!skip).then_some(u))
        .collect();
    while let Some(u) = dfs_stack.pop() {
        for &v in &full_call_graph[u] {
            if v < n && v != u && !fn_flags[v].0 && !needs_summary[v] {
                needs_summary[v] = true;
                dfs_stack.push(v);
            }
        }
    }

    // Only unconditional calls can amortize a new save on every interrupt.
    // Follow direct calls in entry blocks transitively as a conservative proof.
    let mut every_tick = HashSet::new();
    let mut normal_isrs_reaching: HashMap<usize, Vec<usize>> = HashMap::new();
    for (isr_idx, isr_fn) in program.functions.iter().enumerate() {
        if isr_fn.interrupt_source.is_none() || isr_fn.isr_using == Some(aun_ir::ISR_USING_SHADOW) {
            continue;
        }
        let mut mandatory = vec![isr_idx];
        while let Some(u) = mandatory.pop() {
            if !every_tick.insert((isr_idx, u)) {
                continue;
            }
            if let Some(entry) = program.functions[u].blocks.first() {
                mandatory.extend(entry.insts.iter().filter_map(|inst| match inst {
                    aun_ir::IrInst::Call { func, .. } if (*func as usize) < n => {
                        Some(*func as usize)
                    }
                    _ => None,
                }));
            }
        }
        let mut seen = vec![false; n];
        let mut stack = vec![isr_idx];
        seen[isr_idx] = true;
        while let Some(u) = stack.pop() {
            normal_isrs_reaching.entry(u).or_default().push(isr_idx);
            for &v in &full_call_graph[u] {
                if !seen[v] {
                    seen[v] = true;
                    stack.push(v);
                }
            }
        }
    }
    let waves = partition_bottom_up_waves(&full_call_graph);
    let Some(last_candidate_wave) = waves
        .iter()
        .rposition(|wave| wave.iter().any(|&fi| !fn_flags[fi].1))
    else {
        return;
    };
    let machine_has_boundaries: Vec<bool> = program
        .machines
        .iter()
        .map(|m| {
            m.states
                .iter()
                .any(|s| s.swap_boundary || s.overlay_slot.is_some())
        })
        .collect();
    let mut memzero_sites = program
        .globals
        .iter()
        .filter(|g| {
            g.zero_on_enter
                && !g.in_rom
                && !g.is_extern
                && g.owner_state.is_some()
                && program.type_size(&g.ty) >= 5
        })
        .count();
    for f in &program.functions {
        if f.is_test
            || f.blocks.is_empty()
            || program.fn_opt_goal(f.id) != OptGoal::Size
            || f.cycle_budget.is_some()
        {
            continue;
        }
        let zero_vals: HashSet<aun_ir::ValueId> = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter_map(|i| {
                matches!(i, aun_ir::IrInst::ConstInt { val: 0, .. })
                    .then(|| i.dst())
                    .flatten()
            })
            .collect();
        memzero_sites += f.blocks.iter().flat_map(|b| &b.insts)
            .filter(|i| matches!(i, aun_ir::IrInst::MemSet { val, len, .. } if *len >= 4 && zero_vals.contains(val)))
            .count();
    }
    let use_memzero_helper = memzero_sites >= 2;
    let use_cmp_s16_helper = crate::vmir::isel::program_uses_cmp_s16_helper(program, &analysis.fns);

    enum SwapCallee {
        Fn(usize),
        Fixed(RegMask),
    }
    let mut swap_callees: Vec<SwapCallee> = Vec::new();
    if let Some(target) = &program.target {
        let resolve_swap = |name: &str| {
            if let Some(pos) = program.functions.iter().position(|f| f.name == name) {
                SwapCallee::Fn(pos)
            } else if let Some(ef) = program.externs.iter().find(|e| e.name == name) {
                SwapCallee::Fixed(crate::regalloc::extern_clobber_mask(ef))
            } else {
                SwapCallee::Fixed(RegMask::MAIN_CALLER_SAVED.union(RegMask::SHADOW_ALL))
            }
        };
        if let Some(swap_name) = target.on_swap_fn.as_deref() {
            swap_callees.push(resolve_swap(swap_name));
        } else {
            for slot in &target.overlay_slots {
                if let Some(load_name) = slot.load_fn.as_deref() {
                    swap_callees.push(resolve_swap(load_name));
                }
            }
        }
    }

    let _t_vmir_probe = aun_ir::timings::phase_detail("z80::analysis::vmir_probe", || {
        format!("{n} fns, {} waves", waves.len())
    });
    let mut vmir_clobber_overrides: HashMap<u32, RegMask> = HashMap::new();
    let static_global_addrs = (!opts.relocatable_ram && !opts.auto_ram_base)
        .then(|| crate::uchiguri::compute_static_global_addrs(program, opts.ram_base).ok())
        .flatten();
    let static_global_addrs_ref = static_global_addrs.as_ref();
    let cost_probe = VmirCostProbe::new(program, analysis, opts);
    let mut callee_summaries = Arc::new(ModuleCalleeSummaries::new_full());

    enum WaveOutcome {
        Skipped {
            summary: Option<SingleFnSummary>,
        },
        Decided {
            fi: usize,
            compiled: Result<Box<VmirCompiledFn>, String>,
            winning_summary: Option<SingleFnSummary>,
        },
    }

    for (wave_idx, wave) in waves.iter().enumerate().take(last_candidate_wave + 1) {
        let active_wave: Vec<usize> = wave
            .iter()
            .copied()
            .filter(|&fi| !fn_flags[fi].1 || (needs_summary[fi] && wave_idx < last_candidate_wave))
            .collect();
        if active_wave.is_empty() {
            continue;
        }
        // Downstream peepholes only respect `no_bc_fns` and may scratch `A`, `DE`, `HL` inside
        // callees, while `BC`, `IX`, `IY`, and shadow regs stay strictly
        // exact via IPRA. Keep `analysis.fn_clobbers` exact for ISR frame plans and `no_bc_fns`.
        let vmir_call_clobbers: Vec<RegMask> = analysis
            .fn_clobbers
            .iter()
            .map(|&m| m.union(RegMask::A).union(RegMask::DE).union(RegMask::HL))
            .collect();
        let wave_swap_clobbers = swap_callees.iter().fold(RegMask::NONE, |acc, sc| {
            let m = match *sc {
                SwapCallee::Fn(pos) => vmir_call_clobbers
                    .get(pos)
                    .copied()
                    .unwrap_or(RegMask::MAIN_CALLER_SAVED.union(RegMask::SHADOW_ALL)),
                SwapCallee::Fixed(mask) => mask,
            };
            acc.union(m)
        });
        let wave_summaries = Arc::clone(&callee_summaries);
        let analysis_ref = &*analysis;
        let probe_ref = &cost_probe;
        let isr_reach_ref = &normal_isrs_reaching;

        let outcomes: Vec<WaveOutcome> =
            aun_ir::parallel::par_map_indexed(&active_wave, |_, &fi| {
                let func = &program.functions[fi];
                let need_summary = needs_summary[fi] && wave_idx < last_candidate_wave;
                if fn_flags[fi].1 {
                    let summary = need_summary
                        .then(|| {
                            probe_ref.summarize_bcd_fn(
                                program,
                                analysis_ref,
                                opts,
                                fi,
                                Arc::clone(&wave_summaries),
                            )
                        })
                        .flatten();
                    return WaveOutcome::Skipped { summary };
                }

                let scope = features.fn_shadow_opt_in_scope(func);
                let mut cfg = RegAllocConfig::from_features_for_fn(
                    features,
                    func,
                    ix_reserved,
                    must_preserve_ix[fi],
                    iy_reserved,
                );
                if scope == ShadowOptIn::Default && addr_taken_fns.contains(&fi) {
                    cfg.allowed_shadow_mask = RegMask::NONE;
                }
                if scope != ShadowOptIn::Function && isr_reach_ref.contains_key(&fi) {
                    cfg.allowed_shadow_mask = RegMask::NONE;
                }
                if func.isr_using == Some(aun_ir::ISR_USING_SHADOW) {
                    cfg.allowed_shadow_mask = RegMask::NONE;
                }
                let goal = program.fn_opt_goal(func.id);
                let isel_opts = crate::vmir::isel::VmirIselOpts {
                    check_bounds: opts.check_bounds,
                    check_overflow: opts.check_overflow,
                    check_transitions: opts.check_transitions,
                    check_asserts: opts.check_asserts,
                    check_range: opts.check_range,
                    check_bank: opts.check_bank,
                    smc_self_dropped: &analysis_ref.smc_self_dropped,
                    truthy_only_params: Some(&analysis_ref.truthy_only_params),
                    machine_has_boundaries: &machine_has_boundaries,
                    use_memzero_helper: use_memzero_helper
                        && goal == OptGoal::Size
                        && func.cycle_budget.is_none(),
                    use_cmp_s16_helper,
                    swap_callee_clobbers: Some(wave_swap_clobbers),
                    static_global_addrs: static_global_addrs_ref,
                    globals_placed_at_emission: !opts.relocatable_ram,
                    shared_muls: cost_probe.shared_muls_for(func),
                };
                let compiler = VariantCompiler {
                    program,
                    analysis: analysis_ref,
                    opts,
                    probe: probe_ref,
                    call_clobbers: &vmir_call_clobbers,
                    summaries: &wave_summaries,
                };
                let compare_main =
                    cfg.allowed_shadow_mask != RegMask::NONE && scope != ShadowOptIn::Function;
                let compiled_opt = compiler.compile_best(fi, &cfg, goal, isel_opts, compare_main);
                let compiled = match compiled_opt {
                    Ok(Some((compiled, ..))) => Ok(compiled),
                    Ok(None) => Err(format!(
                        "`{}` contains an operation that the Z80 backend cannot compile",
                        func.name
                    )),
                    Err(e) => Err(e),
                };
                let winning_summary =
                    compiled
                        .as_ref()
                        .ok()
                        .filter(|_| need_summary)
                        .and_then(|f| {
                            probe_ref
                                .measure_vmir_with_summaries(
                                    program,
                                    analysis_ref,
                                    opts,
                                    fi,
                                    f,
                                    Arc::clone(&wave_summaries),
                                    true,
                                    None,
                                )?
                                .summary
                        });
                WaveOutcome::Decided {
                    fi,
                    compiled: compiled.map(Box::new),
                    winning_summary,
                }
            });

        // Serial: keep the results in canonical order.
        let mut wave_adopted = false;
        let mut pending_summaries: Vec<SingleFnSummary> = Vec::new();
        for outcome in outcomes {
            match outcome {
                WaveOutcome::Skipped { summary } => {
                    if let Some(s) = summary {
                        pending_summaries.push(s);
                    }
                }
                WaveOutcome::Decided {
                    fi,
                    compiled,
                    winning_summary,
                } => {
                    match compiled {
                        Ok(compiled) => {
                            adopt_vmir_fn(
                                program,
                                analysis,
                                &normal_isrs_reaching,
                                &mut vmir_clobber_overrides,
                                fi,
                                *compiled,
                            );
                            wave_adopted = true;
                        }
                        Err(e) => {
                            analysis.vmir_errors.insert(program.functions[fi].id, e);
                        }
                    }
                    if let Some(s) = winning_summary {
                        pending_summaries.push(s);
                    }
                }
            }
        }
        drop(wave_summaries);
        if !pending_summaries.is_empty() {
            debug_assert_eq!(Arc::strong_count(&callee_summaries), 1);
            let summaries_mut = Arc::make_mut(&mut callee_summaries);
            for s in pending_summaries {
                summaries_mut.merge(s);
            }
        }
        if wave_adopted {
            analysis.fn_clobbers = crate::regalloc::compute_fn_clobbers(
                program,
                &analysis.fns,
                must_preserve_ix,
                &vmir_clobber_overrides,
            );
        }
    }
}

type CompiledVariant = (
    VmirCompiledFn,
    RegAllocStats,
    crate::vmir::shadow_bank::ShadowSwitchStats,
);
type CompileResult = Result<Option<CompiledVariant>, String>;

/// `true` when `a` beats `b`: relative size and time added up, the optimization goal counting twice.
fn is_cheaper(a: FnLirCost, b: FnLirCost, goal: OptGoal) -> bool {
    let (a, b) = relative_cost(a, b, goal);
    a < b
}

/// `true` when `a` costs at most about 3% more than `b`, which a search may make up for.
fn is_near(a: FnLirCost, b: FnLirCost, goal: OptGoal) -> bool {
    let (a, b) = relative_cost(a, b, goal);
    a <= b + b / 32
}

/// Costs of `a` and `b` on a common scale.
fn relative_cost(a: FnLirCost, b: FnLirCost, goal: OptGoal) -> (u128, u128) {
    let (wb, wt) = if goal == OptGoal::Size {
        (2, 1)
    } else {
        (1, 2)
    };
    let (ab, at) = (u128::from(a.bytes), u128::from(a.weighted_tstates));
    let (bb, bt) = (
        u128::from(b.bytes).max(1),
        u128::from(b.weighted_tstates).max(1),
    );
    (wb * ab * bt + wt * at * bb, (wb + wt) * bb * bt)
}

/// Compiles one function of a wave and measures it against the summaries of earlier waves.
struct VariantCompiler<'a> {
    program: &'a IrProgram,
    analysis: &'a ProgramAnalysis,
    opts: &'a CompileOptions,
    probe: &'a VmirCostProbe,
    call_clobbers: &'a [RegMask],
    summaries: &'a Arc<ModuleCalleeSummaries>,
}

impl VariantCompiler<'_> {
    /// Compiles `fi` under `cfg`; a release build searches allocation variants.
    ///
    /// Prepares VMIR and shares the post-peephole cost cache once across both shadow-enabled and
    /// main-only allocations. When `compare_main` is set, tries `cfg` first and compares against
    /// `allowed_shadow_mask = NONE` only if at least one trial actually used shadow registers
    /// (or errored); pure-main trials are identical to main-only and need no second search.
    fn compile_best(
        &self,
        fi: usize,
        cfg: &RegAllocConfig,
        goal: OptGoal,
        isel_opts: crate::vmir::isel::VmirIselOpts<'_>,
        compare_main: bool,
    ) -> CompileResult {
        let prepare_raw = |cfg: &RegAllocConfig| {
            crate::vmir::isel::prepare_vmir_fn(
                self.program,
                &self.program.functions[fi],
                &self.analysis.fns[fi],
                &self.analysis.fns,
                self.call_clobbers,
                cfg,
                isel_opts,
            )
        };
        let Some((prepared, others)) = prepare_raw(cfg)? else {
            return Ok(None);
        };
        let allocate = crate::vmir::isel::allocate_prepared_fn;
        let seen = MeasuredVariants::default();
        let measure = |compiled: &VmirCompiledFn| {
            self.probe
                .measure_vmir_with_summaries(
                    self.program,
                    self.analysis,
                    self.opts,
                    fi,
                    compiled,
                    Arc::clone(self.summaries),
                    false,
                    Some(&seen),
                )
                .map(|r| r.cost)
        };
        let main_cfg = RegAllocConfig {
            allowed_shadow_mask: RegMask::NONE,
            ..*cfg
        };
        if !self.opts.release {
            let first = allocate(prepared.clone(), cfg).map(Some);
            if cfg.allowed_shadow_mask == RegMask::NONE {
                return first;
            }
            match first {
                Ok(Some((_, stats, _))) if !stats.shadow_influenced => return first,
                Ok(Some(shadow_v)) if compare_main => {
                    let main_res = allocate(prepared, &main_cfg).map(Some);
                    let shadow_cost = measure(&shadow_v.0);
                    let main_cost = main_res
                        .as_ref()
                        .ok()
                        .and_then(|o| o.as_ref())
                        .and_then(|(f, ..)| measure(f));
                    return match (shadow_cost, main_cost) {
                        (Some(s), Some(m)) if is_cheaper(s, m, goal) => Ok(Some(shadow_v)),
                        (Some(_), None) => Ok(Some(shadow_v)),
                        _ => main_res,
                    };
                }
                Err(e) => return allocate(prepared, &main_cfg).map(Some).map_err(|_| e),
                other => return other,
            }
        }

        let versions: Vec<(Option<crate::vmir::opt::Version>, crate::vmir::VmirFunction)> =
            std::iter::once((None, prepared))
                .chain(others.into_iter().map(|(version, f)| (Some(version), f)))
                .collect();
        let prep_cache: RefCell<HashMap<(bool, bool), Option<crate::vmir::isel::PreparedFn>>> =
            RefCell::new(HashMap::new());
        let has_unroll_hints = self.program.functions[fi]
            .unroll_hints
            .values()
            .any(|&p| p > 0);
        let run_search = |search_cfg: &RegAllocConfig| -> Result<
            (Option<CompiledVariant>, Option<FnLirCost>, bool),
            String,
        > {
            let any_shadow_used = std::cell::Cell::new(false);
            let mut best: Result<(Option<CompiledVariant>, Option<FnLirCost>), String> =
                Ok((None, None));
            for (version, prepared) in &versions {
                let compile = |next: &RegAllocConfig| {
                    let res = if (next.reserved_ix, next.reserved_iy)
                        == (cfg.reserved_ix, cfg.reserved_iy)
                    {
                        allocate(prepared.clone(), next).map(Some)
                    } else if has_unroll_hints {
                        // Requested unrolling enters its copy run through IY; it is not ours to drop.
                        Ok(None)
                    } else {
                        let key = (next.reserved_ix, next.reserved_iy);
                        if !prep_cache.borrow().contains_key(&key) {
                            let built = prepare_raw(next)?;
                            prep_cache.borrow_mut().insert(key, built);
                        }
                        let borrowed = prep_cache.borrow();
                        let picked = borrowed.get(&key).and_then(|o| o.as_ref()).map(|(f, others)| {
                            others
                                .iter()
                                .find(|(v, _)| Some(*v) == *version)
                                .map_or_else(|| f.clone(), |(_, f)| f.clone())
                        });
                        drop(borrowed);
                        picked.map(|f| allocate(f, next)).transpose()
                    };
                    match &res {
                        Ok(Some((_, stats, _))) if stats.shadow_influenced => {
                            any_shadow_used.set(true);
                        }
                        Err(_) => any_shadow_used.set(true),
                        _ => {}
                    }
                    res
                };
                // Copied pointers pay only once the search has found them an index register.
                let rival = best.as_ref().ok().and_then(|(_, cost)| *cost);
                let rival = rival.filter(|_| !version.is_some_and(|v| v.copied_pointers));
                let found = search_allocations(search_cfg, goal, rival, compile, measure);
                let better = match (&found, &best) {
                    (Ok((Some(_), Some(t))), Ok((Some(_), Some(c)))) => is_cheaper(*t, *c, goal),
                    (Ok((Some(_), _)), best) => !matches!(best, Ok((Some(_), _))),
                    _ => best.is_ok() && version.is_none(),
                };
                if better {
                    best = found;
                }
            }
            let (chosen, chosen_cost) = choose_layout(best?, goal, measure);
            Ok((chosen, chosen_cost, any_shadow_used.get()))
        };

        let shadow_res = run_search(cfg);
        if cfg.allowed_shadow_mask == RegMask::NONE {
            return shadow_res.map(|(best, ..)| best);
        }
        if !compare_main {
            return match shadow_res {
                Ok((best, ..)) => Ok(best),
                Err(e) => run_search(&main_cfg).map(|(best, ..)| best).map_err(|_| e),
            };
        }
        match shadow_res {
            Ok((best, _, false)) => Ok(best),
            Ok((shadow_best, shadow_cost, true)) => {
                let main_res = run_search(&main_cfg);
                let shadow_cost =
                    shadow_cost.or_else(|| shadow_best.as_ref().and_then(|(f, ..)| measure(f)));
                let (main_best, main_cost) = match main_res {
                    Ok((mb, mc, _)) => {
                        let mc = mc.or_else(|| mb.as_ref().and_then(|(f, ..)| measure(f)));
                        (Ok(mb), mc)
                    }
                    Err(e) => (Err(e), None),
                };
                match (shadow_cost, main_cost) {
                    (Some(s), Some(m)) if is_cheaper(s, m, goal) => Ok(shadow_best),
                    (Some(_), None) => Ok(shadow_best),
                    _ => main_best,
                }
            }
            Err(e) => run_search(&main_cfg).map(|(best, ..)| best).map_err(|_| e),
        }
    }
}

/// `true` when both results are the same code, which needs no second measurement.
fn same_allocation(a: &CompileResult, b: &CompileResult) -> bool {
    matches!((a, b), (Ok(Some((a, ..))), Ok(Some((b, ..))))
        if a.vmir.blocks == b.vmir.blocks && a.vmir.allocated == b.vmir.allocated)
}

/// Values that a search moves from the stack to RAM one after another.
const MAX_UNPARKED: usize = 6;

/// Starts with the best of [`RegAllocConfig::copy_heuristics`], since how copies pull values into
/// registers decides most of the rest. Then walks [`RegAllocConfig::neighbor`] once, moving
/// whenever the measured cost drops, unless the start is hopeless against the cost of a `rival`.
fn search_allocations(
    cfg: &RegAllocConfig,
    goal: OptGoal,
    rival: Option<FnLirCost>,
    compile: impl Fn(&RegAllocConfig) -> CompileResult,
    measure: impl Fn(&VmirCompiledFn) -> Option<FnLirCost>,
) -> Result<(Option<CompiledVariant>, Option<FnLirCost>), String> {
    // Compiles `next` if that gives something cheaper than `best`.
    let attempt = |next: &RegAllocConfig, best: &CompileResult, cost: &mut Option<FnLirCost>| {
        let trial = compile(next);
        if same_allocation(best, &trial) {
            return None;
        }
        let trial = trial.ok().flatten()?;
        if let Ok(Some((b, ..))) = best {
            *cost = cost.or_else(|| measure(b));
        }
        let trial_cost = measure(&trial.0);
        let better = match (trial_cost, *cost) {
            (Some(t), Some(c)) => is_cheaper(t, c, goal),
            (Some(_), None) => true,
            _ => best.is_err(),
        };
        better.then_some((trial, trial_cost))
    };
    let mut at = *cfg;
    let mut best = compile(cfg);
    let mut cost = match &best {
        Ok(Some((f, ..))) => measure(f),
        _ => None,
    };
    for next in cfg.copy_heuristics() {
        if let Some((trial, trial_cost)) = attempt(&next, &best, &mut cost) {
            (best, cost, at) = (Ok(Some(trial)), trial_cost, next);
        }
    }
    if let (Some(c), Some(r)) = (cost, rival)
        && !is_near(c, r, goal)
    {
        return Ok((best?, cost));
    }
    let run_unpark =
        |best: &mut CompileResult, cost: &mut Option<FnLirCost>, at: &mut RegAllocConfig| {
            let mut tried = Vec::new();
            while let Ok(Some((_, stats, _))) = best {
                let mut parked = stats.parked.iter().flatten();
                let Some(&v) = parked.find(|v| !tried.contains(*v)) else {
                    break;
                };
                if tried.len() == MAX_UNPARKED {
                    break;
                }
                tried.push(v);
                let from = *at;
                for next in from.unparked(v) {
                    if let Some((trial, trial_cost)) = attempt(&next, best, cost) {
                        (*best, *cost, *at) = (Ok(Some(trial)), trial_cost, next);
                    }
                }
            }
        };
    let fallback_stats = |at: &RegAllocConfig| RegAllocStats {
        offloads: 1,
        stack_splits: 1,
        uses_index_regs: true,
        shadow_assigned: u32::from(at.allowed_shadow_mask != RegMask::NONE),
        shadow_influenced: at.allowed_shadow_mask != RegMask::NONE,
        has_outer_carried_shadow: at.allowed_shadow_mask != RegMask::NONE,
        has_depth0_shadow: at.allowed_shadow_mask != RegMask::NONE,
        has_loop_shadow: at.allowed_shadow_mask != RegMask::NONE,
        has_call_shadow: at.allowed_shadow_mask != RegMask::NONE,
        uses_shadow_gpr: at.allowed_shadow_mask.intersects(RegMask::SHADOW_GPR),
        ..RegAllocStats::default()
    };

    // Phase 1: complete base search (neighbors + unparking) under the initial shadow scope so
    // full-shadow allocations reach their true optimum before shadow-narrowing moves run.
    for k in 0..RegAllocConfig::BASE_NEIGHBORS {
        let stats = match &best {
            Ok(Some((_, stats, _))) => *stats,
            _ => fallback_stats(&at),
        };
        if let Some(next) = at.neighbor(k, &stats)
            && let Some((trial, trial_cost)) = attempt(&next, &best, &mut cost)
        {
            (best, cost, at) = (Ok(Some(trial)), trial_cost, next);
        }
    }
    run_unpark(&mut best, &mut cost, &mut at);

    // Phase 2: shadow-partitioning restrictions (depth scopes, call policy, bank subsets,
    // Main-width Briggs coalescing).
    let mut shadow_restricted = false;
    let mut retry_no_idx_under: Option<RegAllocConfig> = None;
    for k in RegAllocConfig::BASE_NEIGHBORS..RegAllocConfig::NEIGHBORS {
        let stats = match &best {
            Ok(Some((_, stats, _))) => *stats,
            _ => fallback_stats(&at),
        };
        if let Some(next) = at.neighbor(k, &stats) {
            let trial = compile(&next);
            if same_allocation(&best, &trial) {
                if stats.uses_index_regs
                    && !next.reserved_ix
                    && next.strategy.shadow_scope != at.strategy.shadow_scope
                {
                    retry_no_idx_under = Some(next);
                }
                continue;
            }
            if let Ok(Some(trial)) = trial {
                if let Ok(Some((b, ..))) = &best {
                    cost = cost.or_else(|| measure(b));
                }
                let trial_cost = measure(&trial.0);
                let better = match (trial_cost, cost) {
                    (Some(t), Some(c)) => is_cheaper(t, c, goal),
                    (Some(_), None) => true,
                    _ => best.is_err(),
                };
                if better {
                    (best, cost, at) = (Ok(Some(trial)), trial_cost, next);
                    shadow_restricted = true;
                }
            }
        }
    }
    // If a narrower shadow scope tied while `IX`/`IY` was active, retry dropping index registers
    // under that tighter scope (dropping `IX` under `ShadowScope::All` can be masked by `HL'`
    // spills that the tighter scope forbids).
    if !shadow_restricted
        && let Some(tighter) = retry_no_idx_under
        && let Ok(Some((_, stats, _))) = &best
        && let Some(no_idx) = tighter.neighbor(2, stats)
        && let Some((trial, trial_cost)) = attempt(&no_idx, &best, &mut cost)
    {
        (best, cost, at) = (Ok(Some(trial)), trial_cost, no_idx);
        shadow_restricted = true;
    }
    // Phase 3: when a narrower shadow scope or bank subset beat full shadow, give copy heuristics,
    // base stack/index neighbors, and unparking one follow-up sweep on the hybrid allocation.
    if shadow_restricted {
        let from = at;
        for next in from.copy_heuristics() {
            if let Some((trial, trial_cost)) = attempt(&next, &best, &mut cost) {
                (best, cost, at) = (Ok(Some(trial)), trial_cost, next);
            }
        }
        for k in 0..RegAllocConfig::BASE_NEIGHBORS {
            let Ok(Some((_, stats, _))) = &best else {
                break;
            };
            let stats = *stats;
            if let Some(next) = at.neighbor(k, &stats)
                && let Some((trial, trial_cost)) = attempt(&next, &best, &mut cost)
            {
                (best, cost, at) = (Ok(Some(trial)), trial_cost, next);
            }
        }
        run_unpark(&mut best, &mut cost, &mut at);
    }
    Ok((best?, cost))
}

/// Tries the other places for the second arms of branches, which leaves the allocation alone.
fn choose_layout(
    (best, mut cost): (Option<CompiledVariant>, Option<FnLirCost>),
    goal: OptGoal,
    measure: impl Fn(&VmirCompiledFn) -> Option<FnLirCost>,
) -> (Option<CompiledVariant>, Option<FnLirCost>) {
    use crate::vmir::ArmLayout;
    use crate::vmir::liveness::VmirCfg;
    use crate::vmir::lower::analysis::compute_vmir_emit_order;
    let Some(mut best) = best else {
        return (None, cost);
    };
    let vcfg = VmirCfg::build(&best.0.vmir);
    let order = |f: &VmirCompiledFn| compute_vmir_emit_order(&f.vmir, &vcfg);
    let mut seen = vec![order(&best.0)];
    for layout in [ArmLayout::OutOfLine, ArmLayout::Inline] {
        let mut trial = best.0.clone();
        trial.vmir.arm_layout = layout;
        let placed = order(&trial);
        if seen.contains(&placed) {
            continue;
        }
        seen.push(placed);
        cost = cost.or_else(|| measure(&best.0));
        let trial_cost = measure(&trial);
        if let (Some(t), Some(c)) = (trial_cost, cost)
            && is_cheaper(t, c, goal)
        {
            (best.0, cost) = (trial, trial_cost);
        }
    }
    (Some(best), cost)
}

/// Extracts only the items + annotations belonging to function `sym` (dropping trailing
/// appended callee stubs whose entry symbols are listed in `callee_entry_labels`) and
/// optionally runs `superopt::optimize_lir` (matching release codegen).
///
/// Stopping only at `callee_entry_labels` outside `AsmBegin..AsmEnd` guarantees compiler-
/// synthesized intra-function labels (`__aun_asm_*`, `__aun_sldi_*`, `__aun_ldi_run_*`,
/// `__aun_ldi8_*`, `__scan_cold_save_*`, `__scan_reenter_*`, etc.) never prematurely truncate
/// cost measurement (#1014).
fn extract_and_superopt_fn_items(
    sym: &str,
    callee_entry_labels: &HashSet<String>,
    stream: LirEmission,
    run_superopt: bool,
) -> Vec<LirItem> {
    let ix_sym = format!("{sym}__ix");
    let (all_items, all_annots) = crate::superopt::emission_parts(stream);
    let mut in_fn = false;
    let mut in_asm = false;
    let mut items = Vec::new();
    let mut annots = Vec::new();
    for (item, annot) in all_items.into_iter().zip(all_annots) {
        if matches!(item, LirItem::Region(crate::lir::LirRegion::AsmBegin)) {
            in_asm = true;
        }
        let is_asm_end = matches!(item, LirItem::Region(crate::lir::LirRegion::AsmEnd));
        if let LirItem::Label(ref lbl) = item {
            if !in_fn && (lbl == sym || lbl == &ix_sym) {
                in_fn = true;
            } else if in_fn && !in_asm && callee_entry_labels.contains(lbl) {
                break;
            }
        }
        if in_fn {
            items.push(item);
            annots.push(annot);
        }
        if is_asm_end {
            in_asm = false;
        }
    }
    if run_superopt && !items.is_empty() {
        crate::superopt::optimize_lir_quiet(&mut items, &mut annots);
    }
    items
}

fn align_up(addr: u16, align: u16) -> u16 {
    if align <= 1 {
        return addr;
    }
    let rem = addr % align;
    if rem == 0 {
        addr
    } else {
        addr.wrapping_add(align - rem)
    }
}

/// Computes exact natural-loop nesting weights (`10^min(depth, 3)`) directly on the final
/// post-peephole, post-relaxation LIR stream using dominator-verified back-edges, guaranteeing
/// the same weighting for every variant without false loops from cold-block
/// layout reordering.
fn compute_lir_loop_weights(items: &[LirItem]) -> Vec<u64> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    // 1. Partition `items` into basic blocks at every `Label` and after every terminator.
    let mut is_leader = vec![false; n];
    is_leader[0] = true;
    for (i, item) in items.iter().enumerate() {
        match item {
            LirItem::Label(_) => is_leader[i] = true,
            LirItem::Inst(
                LirInst::Jp { .. }
                | LirInst::Jr { .. }
                | LirInst::Djnz(_)
                | LirInst::JpInd(_)
                | LirInst::Ret(_)
                | LirInst::Reti
                | LirInst::Retn,
            ) => {
                if i + 1 < n {
                    is_leader[i + 1] = true;
                }
            }
            _ => {}
        }
    }
    let mut bb_ranges: Vec<(usize, usize)> = Vec::new();
    let mut item_to_bb = vec![0usize; n];
    let mut label_to_bb: HashMap<&str, usize> = HashMap::new();
    let mut start = 0usize;
    for i in 0..n {
        if i > 0 && is_leader[i] {
            bb_ranges.push((start, i));
            start = i;
        }
        let bi = bb_ranges.len();
        item_to_bb[i] = bi;
        if let LirItem::Label(lbl) = &items[i] {
            label_to_bb.insert(lbl.as_str(), bi);
        }
    }
    bb_ranges.push((start, n));
    let nb = bb_ranges.len();
    if nb <= 1 || nb > 256 {
        return vec![1u64; n];
    }

    // 2. Build intra-function CFG edges (`succs` and `preds`).
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (bi, &(s, e)) in bb_ranges.iter().enumerate() {
        let last_inst = items[s..e].iter().rev().find_map(|it| match it {
            LirItem::Inst(inst) => Some(inst),
            _ => None,
        });
        let mut add_edge = |to: usize| {
            if !succs[bi].contains(&to) {
                succs[bi].push(to);
                preds[to].push(bi);
            }
        };
        match last_inst {
            Some(LirInst::Jp { cond: None, target } | LirInst::Jr { cond: None, target }) => {
                if let Some(&t) = label_to_bb.get(target.as_str()) {
                    add_edge(t);
                }
            }
            Some(
                LirInst::Jp {
                    cond: Some(_),
                    target,
                }
                | LirInst::Jr {
                    cond: Some(_),
                    target,
                }
                | LirInst::Djnz(target),
            ) => {
                if let Some(&t) = label_to_bb.get(target.as_str()) {
                    add_edge(t);
                }
                if bi + 1 < nb {
                    add_edge(bi + 1);
                }
            }
            // Computed entry into a contiguous LDI run reaches its tail and
            // the loop latch. Unknown indirect jumps remain terminal.
            Some(LirInst::JpInd(crate::lir::Reg16::IY)) if matches!(items.get(e),Some(LirItem::Label(l)) if l.starts_with("__aun_ldi_run_") || l.starts_with("__aun_ldi8_")) => {
                add_edge(bi + 1)
            }
            Some(LirInst::Ret(None) | LirInst::Reti | LirInst::Retn | LirInst::JpInd(_)) => {}
            _ => {
                if bi + 1 < nb {
                    add_edge(bi + 1);
                }
            }
        }
    }

    // 3. Find reachable blocks from entry block `0`.
    let mut reachable = vec![false; nb];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(u) = stack.pop() {
        for &v in &succs[u] {
            if !reachable[v] {
                reachable[v] = true;
                stack.push(v);
            }
        }
    }

    // 4. Exact dominators over bitsets (`nb <= 256` -> 4x u64 words, converges in 2-4 iters).
    let words = nb.div_ceil(64);
    let mut all_bits = vec![!0u64; words];
    let rem = nb % 64;
    if rem != 0 {
        all_bits[words - 1] = (1u64 << rem) - 1;
    }
    let mut dom = vec![all_bits.clone(); nb];
    dom[0] = vec![0u64; words];
    dom[0][0] = 1u64;
    for _ in 0..32 {
        let mut changed = false;
        for b in 1..nb {
            if !reachable[b] {
                continue;
            }
            let mut next = all_bits.clone();
            let mut any_pred = false;
            for &p in &preds[b] {
                if !reachable[p] {
                    continue;
                }
                any_pred = true;
                for w in 0..words {
                    next[w] &= dom[p][w];
                }
            }
            if !any_pred {
                continue;
            }
            next[b / 64] |= 1u64 << (b % 64);
            if next != dom[b] {
                dom[b] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // 5. Collect true natural loops (back-edges `u -> h` where `h` dominates `u`), merging
    //    latches that share header `h`.
    let mut header_bodies: HashMap<usize, Vec<bool>> = HashMap::new();
    for u in 0..nb {
        if !reachable[u] {
            continue;
        }
        for &h in &succs[u] {
            if (dom[u][h / 64] & (1u64 << (h % 64))) != 0 {
                let body = header_bodies.entry(h).or_insert_with(|| vec![false; nb]);
                body[h] = true;
                if !body[u] {
                    body[u] = true;
                    let mut wl = vec![u];
                    while let Some(x) = wl.pop() {
                        for &p in &preds[x] {
                            if reachable[p] && !body[p] {
                                body[p] = true;
                                wl.push(p);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut bb_depth = vec![0u32; nb];
    for body in header_bodies.values() {
        for (bi, &in_loop) in body.iter().enumerate() {
            if in_loop {
                bb_depth[bi] = bb_depth[bi].saturating_add(1);
            }
        }
    }
    (0..n)
        .map(|i| 10u64.pow(bb_depth[item_to_bb[i]].min(3)))
        .collect()
}

fn inst_bytes_and_tstates(inst: &LirInst, dummy_syms: &HashMap<String, i32>) -> (u32, u32) {
    // Block repeat instructions (`ldir`/`lddr`/`cpir`/`cpdr`) represent an inner loop; model
    // them at the same 10-iteration representative count (`21T * 10 = 210T`) used for explicit
    // LIR backward-branch loops so `ldir` and scalar byte loops compare fairly.
    if matches!(inst, LirInst::Ldir | LirInst::Lddr) {
        return (2, 210);
    }
    if let LirInst::Raw(raw) = inst {
        let code = raw.split(';').next().unwrap_or(raw).trim();
        if code.eq_ignore_ascii_case("ldir") || code.eq_ignore_ascii_case("lddr") {
            return (2, 210);
        }
        let bytes = inst.byte_len() as u32;
        if let Some((mn, rest)) = code
            .split_once(char::is_whitespace)
            .map(|(m, r)| (m, r.trim()))
            .or_else(|| (!code.is_empty()).then_some((code, "")))
        {
            let ops: Vec<String> = if rest.is_empty() {
                Vec::new()
            } else {
                rest.split(',').map(|s| s.trim().to_string()).collect()
            };
            if let Ok((enc, ts)) = crate::asm::encode_inst(
                &mn.to_ascii_lowercase(),
                &ops,
                0,
                dummy_syms,
                "",
                None,
                false,
            ) {
                return (enc.len() as u32, ts as u32);
            }
        }
        return (bytes, 8);
    }
    match crate::asm::typed::encode_lir(inst, 0, dummy_syms, "", None, false) {
        Ok((enc, ts)) => (enc.len() as u32, ts as u32),
        Err(_) => (inst.byte_len() as u32, 8),
    }
}

/// T-states spent inside a shared runtime helper of fixed latency that `inst` calls. Without them,
/// any inline sequence would look slower than a call.
fn runtime_helper_tstates(inst: &LirInst) -> u32 {
    let LirInst::Call { target, .. } = inst else {
        return 0;
    };
    let target = target.to_string();
    if target == "__aun_cmp_s16" {
        // `or a; sbc hl, de; add hl, hl; ret po`; signed overflow is rare.
        return 4 + 15 + 11 + 11;
    }
    let (factor, widen) = match (
        target.strip_prefix("__aun_mul_a_"),
        target.strip_prefix("__aun_mul_hl_"),
    ) {
        (Some(k), _) => (k, 4 + 7),
        (_, Some(k)) => (k, 0),
        _ => return 0,
    };
    let Some(k) = factor.parse::<u16>().ok().filter(|k| *k > 1) else {
        return 0;
    };
    let doublings = 15 - k.leading_zeros();
    let copy = if k.is_power_of_two() { 0 } else { 8 };
    widen + copy + 11 * (doublings + k.count_ones() - 1) + 10
}

fn measure_lir_cost(items: &[LirItem], frame_bytes: u16) -> FnLirCost {
    let dummy_syms = HashMap::new();
    let weights = compute_lir_loop_weights(items);
    let mut bytes = 0u32;
    let mut weighted_tstates = 0u64;
    let mut shadow_switches = 0u32;
    for (i, item) in items.iter().enumerate() {
        match item {
            LirItem::Inst(inst) => {
                if matches!(inst, LirInst::Exx | LirInst::ExAf) {
                    shadow_switches = shadow_switches.saturating_add(1);
                }
                let (b, mut ts) = inst_bytes_and_tstates(inst, &dummy_syms);
                ts += runtime_helper_tstates(inst);
                bytes = bytes.saturating_add(b);
                weighted_tstates =
                    weighted_tstates.saturating_add(weights[i].saturating_mul(ts as u64));
            }
            LirItem::DataBytes(_) | LirItem::DataWords(_) => {
                bytes = bytes.saturating_add(item.byte_len() as u32);
            }
            _ => {}
        }
    }
    FnLirCost {
        bytes,
        weighted_tstates,
        frame_bytes,
        shadow_switches,
    }
}

#[cfg(test)]
mod tests;
