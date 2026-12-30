//! Exact post-peephole LIR cost comparison between VMIR and Legacy Z80 codegen.
//!
//! Replaces heuristic RAM-slot guesses and unconditional `target { allow_regs(...) }` adoption
//! with a single-function apples-to-apples probe: both candidates are lowered to typed LIR,
//! run through the real per-function Z80 peephole + `relax_jp_to_jr`, and compared on exact
//! code bytes, loop-depth-weighted Z80 T-states, and static frame RAM bytes.

use crate::CompileOptions;
use crate::analysis::{ProgramAnalysis, RematProgramInfo, z80_sym};
use crate::codegen::ProbeHelperConfig;
use crate::features::ShadowOptIn;
use crate::lir::{LirEmission, LirInst, LirItem, relax_jp_to_jr};
use crate::overlay::{OverlayOwner, OverlayPlan};
use crate::peephole::{ModuleCalleeSummaries, SingleFnSummary};
use crate::regalloc::RegMask;
use crate::uchiguri::{FnRamFrame, RamLayout};
use crate::vmir::isel::VmirCompiledFn;
use aun_ir::{IrProgram, OptGoal, SlotId};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Exact post-peephole, post-`relax_jp_to_jr` cost metrics for one Z80 function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FnLirCost {
    /// Final encoded Z80 code + inline jump-table size in bytes.
    pub bytes: u32,
    /// Loop-depth-weighted Z80 T-states (`10^min(depth, 3)` per basic block).
    pub weighted_tstates: u64,
    /// Static Uchiguri frame bytes (locals + scratch for Legacy; `frame_bytes` for VMIR).
    pub frame_bytes: u16,
    /// Number of shadow bank-switch instructions (`exx` / `ex af, af'`), which still constrain
    /// split points and hoisting/sinking across bank boundaries in `outliner` under `OptGoal::Size`.
    pub shadow_switches: u32,
}

/// Result of comparing Legacy vs VMIR for a single candidate function, including optional
/// post-Stage-1 callee summaries for incremental bottom-up wave propagation (#1016).
pub(crate) struct ProbeComparison {
    pub legacy: FnLirCost,
    pub legacy_summary: Option<SingleFnSummary>,
    pub vmir: FnLirCost,
    pub vmir_summary: Option<SingleFnSummary>,
}

/// Result of measuring an alternate VMIR candidate (e.g. main-bank-only fallback).
pub(crate) struct VmirProbeResult {
    pub cost: FnLirCost,
    pub summary: Option<SingleFnSummary>,
}

/// Reusable immutable (`Sync`) layout + resident overlay plan for parallel single-function
/// cost probing (#1016).
pub(crate) struct VmirCostProbe {
    layout: RamLayout,
    plan: OverlayPlan,
    helpers: ProbeHelperConfig,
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
            fn_scratch_bases: HashMap::new(),
            fn_sb_scratch_ranges: HashMap::new(),
            fn_outer_ix_spill_addrs: HashMap::new(),
            fn_val_offsets: HashMap::new(),
            global_entries: Vec::new(),
            fn_frames,
            machine_stage_addr,
            boundary_ram_regions: HashMap::new(),
        };

        let plan = OverlayPlan {
            machine_has_boundaries,
            fn_owner: vec![OverlayOwner::Resident; program.functions.len()],
            rom_global_owner: vec![OverlayOwner::Resident; program.globals.len()],
            ext_asm_owner: Vec::new(),
            ext_fn_owner: vec![OverlayOwner::Resident; program.externs.len()],
            blobs: Vec::new(),
            state_blob_indices: HashMap::new(),
            fn_resident_reasons: HashMap::new(),
        };

        let helpers = ProbeHelperConfig::compute(program, analysis, &layout, &plan, opts);
        let remat_info = analysis.remat_info(program, &layout);
        let any_fn_allows_shadow = crate::features::Z80FeatureSet::resolve(program, opts)
            .is_ok_and(|f| f.any_fn_allows_shadow(program));

        Self {
            layout,
            plan,
            helpers,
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
            fn_scratch_bases: HashMap::with_capacity(1),
            fn_sb_scratch_ranges: HashMap::with_capacity(1),
            fn_outer_ix_spill_addrs: HashMap::with_capacity(1),
            fn_val_offsets: HashMap::with_capacity(1),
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

    /// Populates Legacy locals/scratch layout and private/single-block ranges for `func` inside
    /// a dedicated per-worker `RamLayout`.
    #[allow(clippy::type_complexity)]
    fn prepare_legacy_probe_layout(
        &self,
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        fi: usize,
        func: &aun_ir::IrFunction,
        sym: &str,
    ) -> (
        RamLayout,
        u16,
        HashMap<String, Vec<(u16, u16)>>,
        HashMap<String, (u16, u16)>,
        HashSet<String>,
    ) {
        let fa = &analysis.fns[fi];
        let mut fn_layout = self.build_fn_probe_layout(program, func);
        let (rel_offs, loc_sz) = crate::uchiguri::color_fn_locals(program, func, fa);
        let (val_offs, scratch_sz, ded_bytes, outer_ix_spill_rel) =
            crate::uchiguri::color_fn_scratch(program, func, fa, &analysis.fn_clobbers);
        let fn_base = self.probe_fn_base;
        for (slot_idx, &rel_opt) in rel_offs.iter().enumerate() {
            if let Some(rel) = rel_opt {
                fn_layout
                    .slot_addrs
                    .insert((func.id, slot_idx as SlotId), fn_base.saturating_add(rel));
            }
        }
        let scratch_base = fn_base.saturating_add(loc_sz);
        debug_assert!(
            fn_base >= fn_layout.ram_base && scratch_base >= fn_layout.ram_base,
            "VmirCostProbe frame must stay >= ram_base for __aun_ram peepholes"
        );
        fn_layout.fn_scratch_bases.insert(func.id, scratch_base);
        fn_layout.fn_val_offsets.insert(func.id, val_offs);
        if let Some(rel) = outer_ix_spill_rel {
            fn_layout
                .fn_outer_ix_spill_addrs
                .insert(func.id, scratch_base.saturating_add(rel));
        }
        let sb_lo = scratch_base.saturating_add(ded_bytes);
        let sb_hi = scratch_base.saturating_add(scratch_sz);
        let mut legacy_sb: HashMap<String, (u16, u16)> = HashMap::new();
        if sb_hi > sb_lo {
            fn_layout
                .fn_sb_scratch_ranges
                .insert(func.id, (sb_lo, sb_hi));
            legacy_sb.insert(sym.to_string(), (sb_lo, sb_hi));
        }
        fn_layout.fn_frames[0].locals_base = fn_base;
        fn_layout.fn_frames[0].locals_size = loc_sz;
        fn_layout.fn_frames[0].scratch_base = scratch_base;
        fn_layout.fn_frames[0].scratch_size = scratch_sz;
        fn_layout.ram_end = fn_layout
            .ram_end
            .max(scratch_base.saturating_add(scratch_sz).saturating_add(16));

        let mut legacy_priv_vec: Vec<(u16, u16)> = Vec::new();
        if scratch_sz > 0 {
            legacy_priv_vec.push((scratch_base, scratch_base.saturating_add(scratch_sz)));
        }
        let escaped_ranges: Vec<(u16, u16)> = func
            .locals
            .iter()
            .enumerate()
            .filter_map(|(slot_idx, local)| {
                if fa.escaped_locals.get(slot_idx).copied().unwrap_or(false)
                    && let Some(&addr) = fn_layout.slot_addrs.get(&(func.id, local.id))
                {
                    let sz = program.type_size(&local.ty);
                    (sz > 0).then_some((addr, addr.saturating_add(sz)))
                } else {
                    None
                }
            })
            .collect();
        for (slot_idx, local) in func.locals.iter().enumerate() {
            if !fa.escaped_locals.get(slot_idx).copied().unwrap_or(true)
                && let Some(&addr) = fn_layout.slot_addrs.get(&(func.id, local.id))
            {
                let sz = program.type_size(&local.ty);
                if sz > 0 {
                    let end = addr.saturating_add(sz);
                    if !escaped_ranges.iter().any(|&(es, ee)| addr < ee && end > es) {
                        legacy_priv_vec.push((addr, end));
                    }
                }
            }
        }
        let mut legacy_priv = HashMap::new();
        legacy_priv.insert(sym.to_string(), legacy_priv_vec);
        let mut legacy_no_bc = HashSet::new();
        if !analysis.fn_clobbers[fi].contains(RegMask::BC) {
            legacy_no_bc.insert(sym.to_string());
        }
        (
            fn_layout,
            loc_sz.saturating_add(scratch_sz),
            legacy_priv,
            legacy_sb,
            legacy_no_bc,
        )
    }

    /// Runs Stage-1 intra-procedural peepholes on a non-candidate Legacy callee to extract its
    /// [`SingleFnSummary`] for higher-wave callers (#1016).
    pub(crate) fn summarize_legacy_fn(
        &self,
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        opts: &CompileOptions,
        fi: usize,
        full_summaries: Arc<ModuleCalleeSummaries>,
    ) -> Option<SingleFnSummary> {
        let func = &program.functions[fi];
        let sym = z80_sym(&func.name);
        let (fn_layout, _frame_bytes, legacy_priv, legacy_sb, legacy_no_bc) =
            self.prepare_legacy_probe_layout(program, analysis, fi, func, &sym);
        let legacy_raw = crate::codegen::emit_legacy_fn_for_probe(
            program,
            analysis,
            &fn_layout,
            &self.plan,
            opts,
            &self.helpers,
            func,
        )
        .ok()?;
        Some(crate::peephole::summarize_single_fn_for_probe(
            legacy_raw,
            &legacy_priv,
            &legacy_sb,
            &legacy_no_bc,
            Some(&self.remat_info),
            full_summaries,
        ))
    }

    /// Compares exact post-peephole LIR costs of Legacy vs VMIR for function `fi` using
    /// precomputed wave `full_summaries` without appending raw callee stubs (#1016).
    /// Thread-safe (`&self`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compare_fn_with_summaries(
        &self,
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        opts: &CompileOptions,
        fi: usize,
        compiled: &VmirCompiledFn,
        full_summaries: Arc<ModuleCalleeSummaries>,
        need_summary: bool,
    ) -> Option<ProbeComparison> {
        let func = &program.functions[fi];
        let sym = z80_sym(&func.name);
        let size_mode =
            program.fn_opt_goal(func.id) == OptGoal::Size && func.cycle_budget.is_none();

        // 1. Emit & peephole-optimize Legacy LIR (single function only, zero callee stubs).
        let (fn_layout, legacy_frame_bytes, legacy_priv, legacy_sb, legacy_no_bc) =
            self.prepare_legacy_probe_layout(program, analysis, fi, func, &sym);
        let legacy_raw = crate::codegen::emit_legacy_fn_for_probe(
            program,
            analysis,
            &fn_layout,
            &self.plan,
            opts,
            &self.helpers,
            func,
        )
        .ok()?;
        let (legacy_opt, legacy_summary) = crate::peephole::optimize_single_fn_for_probe(
            legacy_raw,
            &legacy_priv,
            &legacy_sb,
            &legacy_no_bc,
            Some(&self.remat_info),
            size_mode,
            Arc::clone(&full_summaries),
            need_summary,
        );
        let empty_callees = HashSet::new();
        let mut legacy_items =
            extract_and_superopt_fn_items(&sym, &empty_callees, legacy_opt, opts.release);
        relax_jp_to_jr(&mut legacy_items);
        let legacy = measure_lir_cost(&legacy_items, legacy_frame_bytes);

        // 2. Emit & peephole-optimize VMIR LIR (single function only, zero callee stubs).
        let vmir_res = self.emit_and_measure_vmir(
            program,
            analysis,
            opts,
            fi,
            func,
            &sym,
            size_mode,
            compiled,
            full_summaries,
            need_summary,
        )?;

        Some(ProbeComparison {
            legacy,
            legacy_summary,
            vmir: vmir_res.cost,
            vmir_summary: vmir_res.summary,
        })
    }

    /// Convenience wrapper for single-function unit tests.
    #[cfg(test)]
    pub(crate) fn compare_fn(
        &self,
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        opts: &CompileOptions,
        fi: usize,
        compiled: &VmirCompiledFn,
    ) -> Option<(FnLirCost, FnLirCost)> {
        let full = Arc::new(ModuleCalleeSummaries::new_full());
        let cmp =
            self.compare_fn_with_summaries(program, analysis, opts, fi, compiled, full, false)?;
        Some((cmp.legacy, cmp.vmir))
    }

    /// Measures exact post-peephole LIR cost for an alternate VMIR candidate (such as the
    /// main-bank-only fallback when a shadow-bank candidate is rejected) without re-probing Legacy.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn measure_vmir_only_with_summaries(
        &self,
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        opts: &CompileOptions,
        fi: usize,
        compiled: &VmirCompiledFn,
        full_summaries: Arc<ModuleCalleeSummaries>,
        need_summary: bool,
    ) -> Option<VmirProbeResult> {
        let func = &program.functions[fi];
        let sym = z80_sym(&func.name);
        let size_mode =
            program.fn_opt_goal(func.id) == OptGoal::Size && func.cycle_budget.is_none();
        self.emit_and_measure_vmir(
            program,
            analysis,
            opts,
            fi,
            func,
            &sym,
            size_mode,
            compiled,
            full_summaries,
            need_summary,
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
        size_mode: bool,
        compiled: &VmirCompiledFn,
        full_summaries: Arc<ModuleCalleeSummaries>,
        need_summary: bool,
    ) -> Option<VmirProbeResult> {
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
            shared_muls: Some(&self.helpers.shared_muls),
        };
        crate::vmir::lower::emit_vmir_compiled_fn_with_ctx(
            program,
            compiled,
            &fn_layout,
            &emit_ctx,
            &mut vmir_raw,
        )
        .ok()?;
        let vmir_priv_vec =
            crate::peephole::collect_vmir_private_ranges(compiled, func.id, fn_base, &fn_layout);
        let mut vmir_priv = HashMap::new();
        vmir_priv.insert(sym.to_string(), vmir_priv_vec);
        let mut vmir_no_bc = HashSet::new();
        if !compiled.clobber_mask.contains(RegMask::BC) {
            vmir_no_bc.insert(sym.to_string());
        }
        let empty_sb = HashMap::new();
        let (vmir_opt, summary) = crate::peephole::optimize_single_fn_for_probe(
            vmir_raw,
            &vmir_priv,
            &empty_sb,
            &vmir_no_bc,
            Some(&self.remat_info),
            size_mode,
            full_summaries,
            need_summary,
        );
        let empty_callees = HashSet::new();
        let mut vmir_items =
            extract_and_superopt_fn_items(sym, &empty_callees, vmir_opt, opts.release);
        relax_jp_to_jr(&mut vmir_items);
        Some(VmirProbeResult {
            cost: measure_lir_cost(&vmir_items, compiled.frame_bytes),
            summary,
        })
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
    bc_unlocked: &[bool],
) -> HashMap<u32, RegMask> {
    let n = program.functions.len();
    let fn_flags: Vec<(bool, bool)> =
        aun_ir::parallel::par_map_indexed(&program.functions, |fi, func| {
            if func.is_test
                || func.blocks.is_empty()
                || crate::codegen::bcd::is_bcd_fast_fn(opts, func, &analysis.fns[fi])
            {
                return (true, true);
            }
            let fn_shadow_mask = features.fn_allowed_shadow_mask(func);
            let scope = features.fn_shadow_opt_in_scope(func);
            let mut skip = fn_shadow_mask == RegMask::NONE && !opts.release;
            if !skip && (scope == ShadowOptIn::Default || fn_shadow_mask == RegMask::NONE) {
                let has_loop = func.blocks.len() >= 2
                    && !aun_ir::cfg::Cfg::build(func).natural_loops().is_empty();
                let fa = &analysis.fns[fi];
                let legacy_spilled_bytes: u16 = if has_loop {
                    0
                } else {
                    func.locals
                        .iter()
                        .enumerate()
                        .filter(|&(s, l)| {
                            let sid = s as SlotId;
                            let sz = program.type_size(&l.ty);
                            sz > 0
                                && sz <= 2
                                && !fa.escaped_locals.get(s).copied().unwrap_or(true)
                                && fa.reg_alloc.slot_reg(sid).is_none()
                                && !fa.is_ix_slot(sid)
                                && !fa.is_ix_alias_slot(sid)
                                && fa.iy_param_slot != Some(sid)
                                && !fa.is_iy_alias_slot(sid)
                                && !fa.is_iy_stepped_slot(sid)
                                && !fa.entry_direct_params.contains_key(&sid)
                                && !fa.remat_global_slots.contains_key(&sid)
                        })
                        .map(|(_, l)| program.type_size(&l.ty))
                        .sum()
                };
                if !has_loop && func.blocks.len() < 3 && legacy_spilled_bytes < 4 {
                    skip = true;
                }
            }
            (false, skip)
        });
    if fn_flags.iter().all(|&(_, skip)| skip) {
        return HashMap::new();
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

    let mut normal_isrs_reaching: HashMap<usize, Vec<usize>> = HashMap::new();
    for (isr_idx, isr_fn) in program.functions.iter().enumerate() {
        if isr_fn.interrupt_source.is_none() || isr_fn.isr_using == Some(aun_ir::ISR_USING_SHADOW) {
            continue;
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
        return HashMap::new();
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
            chosen: Option<Box<VmirCompiledFn>>,
            winning_summary: Option<SingleFnSummary>,
        },
        NeedsIsrGate(Box<IsrGatePending>),
    }

    struct IsrGatePending {
        fi: usize,
        cfg: crate::vmir::regalloc::RegAllocConfig,
        goal: OptGoal,
        scope: ShadowOptIn,
        legacy_cost: FnLirCost,
        legacy_summary: Option<SingleFnSummary>,
        shadow_compiled: VmirCompiledFn,
        shadow_cost: FnLirCost,
        shadow_summary: Option<SingleFnSummary>,
    }

    struct IsrMainFallback {
        fi: usize,
        main_cfg: crate::vmir::regalloc::RegAllocConfig,
        goal: OptGoal,
        legacy_cost: FnLirCost,
        legacy_summary: Option<SingleFnSummary>,
        need_summary: bool,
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
        // callees (both legacy and VMIR), while `BC`, `IX`, `IY`, and shadow regs stay strictly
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
                            probe_ref.summarize_legacy_fn(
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
                let mut cfg = crate::vmir::regalloc::RegAllocConfig::from_features_for_fn(
                    features,
                    func,
                    ix_reserved,
                    must_preserve_ix[fi],
                    iy_reserved,
                );
                if scope == ShadowOptIn::Default && addr_taken_fns.contains(&fi) {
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
                    machine_has_boundaries: &machine_has_boundaries,
                    use_memzero_helper: use_memzero_helper
                        && goal == OptGoal::Size
                        && func.cycle_budget.is_none(),
                    use_cmp_s16_helper,
                    swap_callee_clobbers: Some(wave_swap_clobbers),
                    static_global_addrs: static_global_addrs_ref,
                };
                let compiled_opt = crate::vmir::isel::compile_mir_fn_via_vmir_with_opts(
                    program,
                    func,
                    &analysis_ref.fns[fi],
                    &analysis_ref.fns,
                    &vmir_call_clobbers,
                    &cfg,
                    isel_opts,
                );
                let mut chosen: Option<VmirCompiledFn> = None;
                let mut winning_summary: Option<SingleFnSummary> = None;
                let mut rejected_shadow_legacy: Option<(FnLirCost, Option<SingleFnSummary>)> = None;
                match compiled_opt {
                    Ok(Some((compiled, _astats, _sstats))) => {
                        if let Some(cmp) = probe_ref.compare_fn_with_summaries(
                            program,
                            analysis_ref,
                            opts,
                            fi,
                            &compiled,
                            Arc::clone(&wave_summaries),
                            need_summary,
                        ) {
                            let uses_shadow = compiled.clobber_mask.intersects(RegMask::SHADOW_ALL);
                            let needs_isr_gate = uses_shadow
                                && (goal == OptGoal::Size || scope != ShadowOptIn::Function)
                                && isr_reach_ref.contains_key(&fi);
                            if needs_isr_gate {
                                return WaveOutcome::NeedsIsrGate(Box::new(IsrGatePending {
                                    fi,
                                    cfg,
                                    goal,
                                    scope,
                                    legacy_cost: cmp.legacy,
                                    legacy_summary: cmp.legacy_summary,
                                    shadow_compiled: compiled,
                                    shadow_cost: cmp.vmir,
                                    shadow_summary: cmp.vmir_summary,
                                }));
                            }
                            let adopt = if uses_shadow {
                                should_adopt_vmir(cmp.legacy, cmp.vmir, goal, scope)
                            } else {
                                should_adopt_vmir_main_only(cmp.legacy, cmp.vmir, goal)
                            };
                            if adopt {
                                chosen = Some(compiled);
                                winning_summary = cmp.vmir_summary;
                            } else if uses_shadow && opts.release {
                                rejected_shadow_legacy = Some((cmp.legacy, cmp.legacy_summary));
                            } else {
                                winning_summary = cmp.legacy_summary;
                            }
                        }
                    }
                    Err(_) if cfg.allowed_shadow_mask != RegMask::NONE && opts.release => {
                        let mut main_cfg = cfg;
                        main_cfg.allowed_shadow_mask = RegMask::NONE;
                        if let Ok(Some((main_compiled, _, _))) =
                            crate::vmir::isel::compile_mir_fn_via_vmir_with_opts(
                                program,
                                func,
                                &analysis_ref.fns[fi],
                                &analysis_ref.fns,
                                &vmir_call_clobbers,
                                &main_cfg,
                                isel_opts,
                            )
                            && let Some(cmp) = probe_ref.compare_fn_with_summaries(
                                program,
                                analysis_ref,
                                opts,
                                fi,
                                &main_compiled,
                                Arc::clone(&wave_summaries),
                                need_summary,
                            )
                        {
                            if should_adopt_vmir_main_only(cmp.legacy, cmp.vmir, goal) {
                                chosen = Some(main_compiled);
                                winning_summary = cmp.vmir_summary;
                            } else {
                                winning_summary = cmp.legacy_summary;
                            }
                        }
                    }
                    _ => {}
                }
                if chosen.is_none()
                    && let Some((legacy_cost, legacy_summary)) = rejected_shadow_legacy
                {
                    let mut main_cfg = cfg;
                    main_cfg.allowed_shadow_mask = RegMask::NONE;
                    winning_summary = legacy_summary;
                    if let Ok(Some((main_compiled, _, _))) =
                        crate::vmir::isel::compile_mir_fn_via_vmir_with_opts(
                            program,
                            func,
                            &analysis_ref.fns[fi],
                            &analysis_ref.fns,
                            &vmir_call_clobbers,
                            &main_cfg,
                            isel_opts,
                        )
                        && let Some(main_res) = probe_ref.measure_vmir_only_with_summaries(
                            program,
                            analysis_ref,
                            opts,
                            fi,
                            &main_compiled,
                            Arc::clone(&wave_summaries),
                            need_summary,
                        )
                        && should_adopt_vmir_main_only(legacy_cost, main_res.cost, goal)
                    {
                        chosen = Some(main_compiled);
                        winning_summary = main_res.summary;
                    }
                }
                if chosen.is_none() && winning_summary.is_none() && need_summary {
                    winning_summary = probe_ref.summarize_legacy_fn(
                        program,
                        analysis_ref,
                        opts,
                        fi,
                        Arc::clone(&wave_summaries),
                    );
                }
                WaveOutcome::Decided {
                    fi,
                    chosen: chosen.map(Box::new),
                    winning_summary,
                }
            });

        // Phase 1 (serial): apply Skipped / Decided / ISR-amortized shadow adoptions in canonical
        // order and collect rejected-shadow release fallbacks for parallel Phase 2.
        let mut wave_adopted = false;
        let mut pending_summaries: Vec<SingleFnSummary> = Vec::new();
        let mut isr_main_fallbacks: Vec<IsrMainFallback> = Vec::new();
        for outcome in outcomes {
            match outcome {
                WaveOutcome::Skipped { summary } => {
                    if let Some(s) = summary {
                        pending_summaries.push(s);
                    }
                }
                WaveOutcome::Decided {
                    fi,
                    chosen,
                    winning_summary,
                } => {
                    if let Some(compiled) = chosen {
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
                    if let Some(s) = winning_summary {
                        pending_summaries.push(s);
                    }
                }
                WaveOutcome::NeedsIsrGate(pending) => {
                    let IsrGatePending {
                        fi,
                        cfg,
                        goal,
                        scope,
                        legacy_cost,
                        legacy_summary,
                        shadow_compiled,
                        mut shadow_cost,
                        shadow_summary,
                    } = *pending;
                    let cand_sh = RegMask(shadow_compiled.clobber_mask.0 & RegMask::SHADOW_ALL.0);
                    if let Some(reaching_isrs) = normal_isrs_reaching.get(&fi) {
                        let mut isr_extra_bytes = 0u32;
                        let mut isr_extra_ts = 0u64;
                        for &isr_idx in reaching_isrs {
                            if isr_idx == fi {
                                continue;
                            }
                            let old_sh =
                                RegMask(analysis.fn_clobbers[isr_idx].0 & RegMask::SHADOW_ALL.0);
                            let new_sh = old_sh.union(cand_sh);
                            if new_sh != old_sh {
                                let (ob, ot) = isr_shadow_save_cost(old_sh);
                                let (nb, nt) = isr_shadow_save_cost(new_sh);
                                isr_extra_bytes =
                                    isr_extra_bytes.saturating_add(nb.saturating_sub(ob));
                                isr_extra_ts = isr_extra_ts.saturating_add(nt.saturating_sub(ot));
                            }
                        }
                        shadow_cost.bytes = shadow_cost.bytes.saturating_add(isr_extra_bytes);
                        shadow_cost.weighted_tstates = shadow_cost
                            .weighted_tstates
                            .saturating_add(isr_extra_ts.saturating_mul(10));
                    }
                    if should_adopt_vmir(legacy_cost, shadow_cost, goal, scope) {
                        adopt_vmir_fn(
                            program,
                            analysis,
                            &normal_isrs_reaching,
                            &mut vmir_clobber_overrides,
                            fi,
                            shadow_compiled,
                        );
                        wave_adopted = true;
                        if let Some(s) = shadow_summary {
                            pending_summaries.push(s);
                        }
                    } else if opts.release {
                        let mut main_cfg = cfg;
                        main_cfg.allowed_shadow_mask = RegMask::NONE;
                        isr_main_fallbacks.push(IsrMainFallback {
                            fi,
                            main_cfg,
                            goal,
                            legacy_cost,
                            legacy_summary,
                            need_summary: needs_summary[fi] && wave_idx < last_candidate_wave,
                        });
                    } else if let Some(s) = legacy_summary {
                        pending_summaries.push(s);
                    }
                }
            }
        }

        // Phase 2 (parallel): compile and probe main-bank fallbacks for rejected ISR-gated shadow fns.
        let fallback_results: Vec<Option<(Box<VmirCompiledFn>, Option<SingleFnSummary>)>> =
            if isr_main_fallbacks.is_empty() {
                Vec::new()
            } else {
                let analysis_ref = &*analysis;
                aun_ir::parallel::par_map_indexed(&isr_main_fallbacks, |_, fb| {
                    let func = &program.functions[fb.fi];
                    let isel_opts = crate::vmir::isel::VmirIselOpts {
                        check_bounds: opts.check_bounds,
                        check_overflow: opts.check_overflow,
                        check_transitions: opts.check_transitions,
                        check_asserts: opts.check_asserts,
                        check_range: opts.check_range,
                        check_bank: opts.check_bank,
                        smc_self_dropped: &analysis_ref.smc_self_dropped,
                        machine_has_boundaries: &machine_has_boundaries,
                        use_memzero_helper: use_memzero_helper
                            && fb.goal == OptGoal::Size
                            && func.cycle_budget.is_none(),
                        use_cmp_s16_helper,
                        swap_callee_clobbers: Some(wave_swap_clobbers),
                        static_global_addrs: static_global_addrs_ref,
                    };
                    let Ok(Some((main_compiled, _, _))) =
                        crate::vmir::isel::compile_mir_fn_via_vmir_with_opts(
                            program,
                            func,
                            &analysis_ref.fns[fb.fi],
                            &analysis_ref.fns,
                            &vmir_call_clobbers,
                            &fb.main_cfg,
                            isel_opts,
                        )
                    else {
                        return None;
                    };
                    let main_res = probe_ref.measure_vmir_only_with_summaries(
                        program,
                        analysis_ref,
                        opts,
                        fb.fi,
                        &main_compiled,
                        Arc::clone(&wave_summaries),
                        fb.need_summary,
                    )?;
                    should_adopt_vmir_main_only(fb.legacy_cost, main_res.cost, fb.goal)
                        .then_some((Box::new(main_compiled), main_res.summary))
                })
            };

        // Phase 3 (serial, canonical order): apply fallback adoptions, release shared wave `Arc`,
        // and merge all queued callee summaries in place with zero clone.
        for (fb, res) in isr_main_fallbacks.into_iter().zip(fallback_results) {
            if let Some((compiled, main_summary)) = res {
                adopt_vmir_fn(
                    program,
                    analysis,
                    &normal_isrs_reaching,
                    &mut vmir_clobber_overrides,
                    fb.fi,
                    *compiled,
                );
                wave_adopted = true;
                if let Some(s) = main_summary {
                    pending_summaries.push(s);
                }
            } else if let Some(s) = fb.legacy_summary {
                pending_summaries.push(s);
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
            analysis.fn_clobbers = crate::regalloc::compute_fn_clobbers_with_overrides(
                program,
                &analysis.fns,
                &vmir_clobber_overrides,
            );
            crate::analysis::apply_bc_unlocked_clobbers(
                program,
                &full_call_graph,
                bc_unlocked,
                &analysis.vmir_fns,
                &mut analysis.fn_clobbers,
            );
        }
    }
    vmir_clobber_overrides
}

/// Exact Resident code-byte and per-invocation T-state cost of saving/restoring shadow
/// register set `shadow_mask` in a normal (non-`using(shadow)`) Z80 `#[interrupt]` ISR
/// (`IsrFramePlan::emit_prologue` + `emit_epilogue`) (#995).
pub(crate) fn isr_shadow_save_cost(shadow_mask: RegMask) -> (u32, u64) {
    let mut bytes = 0u32;
    let mut ts = 0u64;
    if shadow_mask.intersects(RegMask::SHADOW_AF) {
        // `ex af, af'; push af; ex af, af'` (3B, 19T) + `ex af, af'; pop af; ex af, af'` (3B, 18T)
        bytes += 6;
        ts += 37;
    }
    if shadow_mask.intersects(RegMask::SHADOW_GPR) {
        // `exx ... exx` in prologue + epilogue (4B, 16T)
        bytes += 4;
        ts += 16;
        for pair in [RegMask::BC_ALT, RegMask::DE_ALT, RegMask::HL_ALT] {
            if shadow_mask.intersects(pair) {
                // `push rr` (1B, 11T) + `pop rr` (1B, 10T)
                bytes += 2;
                ts += 21;
            }
        }
    }
    (bytes, ts)
}

/// Strict Pareto-dominance adoption gate for main-bank-only VMIR (zero shadow register clobbers,
/// zero `exx`/`ex af, af'` switches, zero ISR shadow-save overhead). Guarantees zero code-size or
/// loop-speed regression in both `--no-shadow-regs` and default-ON modes.
pub(crate) fn should_adopt_vmir_main_only(
    legacy: FnLirCost,
    vmir: FnLirCost,
    goal: OptGoal,
) -> bool {
    debug_assert!(
        vmir.shadow_switches <= legacy.shadow_switches,
        "main-only VMIR introduced shadow switches: vmir={} legacy={}",
        vmir.shadow_switches,
        legacy.shadow_switches
    );
    if goal == OptGoal::Size {
        return vmir.bytes < legacy.bytes && vmir.weighted_tstates <= legacy.weighted_tstates;
    }
    (vmir.bytes <= legacy.bytes && vmir.weighted_tstates < legacy.weighted_tstates)
        || (vmir.bytes < legacy.bytes && vmir.weighted_tstates <= legacy.weighted_tstates)
}

/// Decides whether to adopt VMIR over Legacy based on exact post-peephole costs, optimization
/// goal (`OptGoal`), and whether shadow registers were enabled by default, target, or per-function.
pub(crate) fn should_adopt_vmir(
    legacy: FnLirCost,
    vmir: FnLirCost,
    goal: OptGoal,
    scope: ShadowOptIn,
) -> bool {
    if goal == OptGoal::Size {
        // Under OptGoal::Size (including per-function `#[opt(size)]`), guarantee strict code-size
        // reduction exceeding the outlining-fragmentation cost of introduced `exx` / `ex af, af'`
        // bank-boundary constraints, and refuse large loop speed regressions.
        if vmir.bytes >= legacy.bytes {
            return false;
        }
        let saved_bytes = legacy.bytes - vmir.bytes;
        let min_outline_margin = vmir.shadow_switches / 2;
        if saved_bytes <= min_outline_margin {
            return false;
        }
        if vmir.weighted_tstates <= legacy.weighted_tstates {
            return true;
        }
        let min_saved = (legacy.bytes / 10).max(4);
        let max_ts = legacy
            .weighted_tstates
            .saturating_add(legacy.weighted_tstates / 5);
        return saved_bytes >= min_saved && vmir.weighted_tstates <= max_ts;
    }

    // Strictly smaller or equal bytes with strictly faster weighted T-states (or strictly smaller
    // bytes with equal/better T-states) is always a clear win under every scope.
    if (vmir.bytes <= legacy.bytes && vmir.weighted_tstates < legacy.weighted_tstates)
        || (vmir.bytes < legacy.bytes && vmir.weighted_tstates <= legacy.weighted_tstates)
    {
        return true;
    }

    match scope {
        ShadowOptIn::Default | ShadowOptIn::Target => {
            // Allow bounded speed-vs-size expansion under OptGoal::Speed only when loop-weighted
            // T-states pay back strongly per extra byte:
            // - Small prologue-hoisting expansions (`<= 8 B`): require >= 80 weighted T-states
            //   saved and >= 20 T/extra byte (handles IX/IY loops where base T-states include
            //   fixed `(ix+d)` traffic).
            // - Larger expansions (`9..=max_extra_bytes`, up to `clamp(legacy/4, 16, 32)`):
            //   require >= 10% total loop speedup and >= 16 T/extra byte.
            let ts_saved = legacy
                .weighted_tstates
                .saturating_sub(vmir.weighted_tstates);
            let extra_bytes = vmir.bytes.saturating_sub(legacy.bytes);
            let max_extra_bytes = (legacy.bytes / 4).clamp(16, 32);
            if extra_bytes > max_extra_bytes || ts_saved < 80 {
                return false;
            }
            if extra_bytes <= 8 {
                ts_saved >= (extra_bytes as u64).saturating_mul(20)
            } else {
                let min_ts_gain = (legacy.weighted_tstates / 10).max(80);
                ts_saved >= min_ts_gain && ts_saved >= (extra_bytes as u64).saturating_mul(16)
            }
        }
        ShadowOptIn::Function => {
            // Per-function `#[allow_regs(...)]` expresses explicit local intent, while still
            // protecting against severe code-size bloat with no runtime or RAM benefit.
            let ts_saved = legacy
                .weighted_tstates
                .saturating_sub(vmir.weighted_tstates);
            let extra_bytes = vmir.bytes.saturating_sub(legacy.bytes);
            let max_extra_bytes = (legacy.bytes / 4).clamp(8, 36);
            extra_bytes <= max_extra_bytes
                && (ts_saved > 0
                    || vmir.frame_bytes < legacy.frame_bytes
                    || vmir.bytes <= legacy.bytes)
        }
    }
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
/// 100% apples-to-apples weighting between Legacy and VMIR without false loops from cold-block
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
                let (b, ts) = inst_bytes_and_tstates(inst, &dummy_syms);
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
mod tests {
    use super::*;

    #[test]
    fn main_only_gate_enforces_strict_pareto_dominance() {
        let legacy = FnLirCost {
            bytes: 100,
            weighted_tstates: 1000,
            frame_bytes: 4,
            shadow_switches: 0,
        };
        let tie = FnLirCost {
            bytes: 100,
            weighted_tstates: 1000,
            frame_bytes: 0,
            shadow_switches: 0,
        };
        assert!(!should_adopt_vmir_main_only(legacy, tie, OptGoal::Size));
        assert!(!should_adopt_vmir_main_only(legacy, tie, OptGoal::Speed));

        // Faster but larger: rejected in BOTH modes (strict Pareto, zero bloat).
        let faster_larger = FnLirCost {
            bytes: 101,
            weighted_tstates: 600,
            frame_bytes: 0,
            shadow_switches: 0,
        };
        assert!(!should_adopt_vmir_main_only(
            legacy,
            faster_larger,
            OptGoal::Size
        ));
        assert!(!should_adopt_vmir_main_only(
            legacy,
            faster_larger,
            OptGoal::Speed
        ));

        // Smaller but slower: rejected in BOTH modes (zero loop speed regression).
        let smaller_slower = FnLirCost {
            bytes: 90,
            weighted_tstates: 1001,
            frame_bytes: 0,
            shadow_switches: 0,
        };
        assert!(!should_adopt_vmir_main_only(
            legacy,
            smaller_slower,
            OptGoal::Size
        ));
        assert!(!should_adopt_vmir_main_only(
            legacy,
            smaller_slower,
            OptGoal::Speed
        ));

        // Equal bytes, strictly faster: accepted in Speed, rejected in Size.
        let same_bytes_faster = FnLirCost {
            bytes: 100,
            weighted_tstates: 950,
            frame_bytes: 0,
            shadow_switches: 0,
        };
        assert!(!should_adopt_vmir_main_only(
            legacy,
            same_bytes_faster,
            OptGoal::Size
        ));
        assert!(should_adopt_vmir_main_only(
            legacy,
            same_bytes_faster,
            OptGoal::Speed
        ));

        // Strictly smaller, equal or faster T-states: accepted in BOTH modes.
        let smaller_same_ts = FnLirCost {
            bytes: 98,
            weighted_tstates: 1000,
            frame_bytes: 0,
            shadow_switches: 0,
        };
        assert!(should_adopt_vmir_main_only(
            legacy,
            smaller_same_ts,
            OptGoal::Size
        ));
        assert!(should_adopt_vmir_main_only(
            legacy,
            smaller_same_ts,
            OptGoal::Speed
        ));
    }

    #[test]
    fn size_goal_never_permits_code_bloat_under_any_scope() {
        let legacy = FnLirCost {
            bytes: 100,
            weighted_tstates: 2000,
            frame_bytes: 8,
            shadow_switches: 0,
        };
        let bloated = FnLirCost {
            bytes: 101,
            weighted_tstates: 1200,
            frame_bytes: 0,
            shadow_switches: 2,
        };
        for scope in [
            ShadowOptIn::Default,
            ShadowOptIn::Target,
            ShadowOptIn::Function,
        ] {
            assert!(!should_adopt_vmir(legacy, bloated, OptGoal::Size, scope));
        }
        let smaller = FnLirCost {
            bytes: 98,
            weighted_tstates: 1950,
            frame_bytes: 4,
            shadow_switches: 2,
        };
        assert!(should_adopt_vmir(
            legacy,
            smaller,
            OptGoal::Size,
            ShadowOptIn::Default
        ));
        let slow_tiny_save = FnLirCost {
            bytes: 98,
            weighted_tstates: 3500,
            frame_bytes: 4,
            shadow_switches: 2,
        };
        assert!(!should_adopt_vmir(
            legacy,
            slow_tiny_save,
            OptGoal::Size,
            ShadowOptIn::Default
        ));
        // #995: scattered `exx`/`ex af, af'` switches fragment cross-function outlining under
        // OptGoal::Size, so tiny local byte savings must be rejected while large wins pass.
        let fragmented_tiny_save = FnLirCost {
            bytes: 96,
            weighted_tstates: 1800,
            frame_bytes: 0,
            shadow_switches: 16,
        };
        assert!(!should_adopt_vmir(
            legacy,
            fragmented_tiny_save,
            OptGoal::Size,
            ShadowOptIn::Default
        ));
        let genuine_large_save = FnLirCost {
            bytes: 86,
            weighted_tstates: 1800,
            frame_bytes: 0,
            shadow_switches: 16,
        };
        assert!(should_adopt_vmir(
            legacy,
            genuine_large_save,
            OptGoal::Size,
            ShadowOptIn::Default
        ));
    }

    #[test]
    fn speed_goal_rejects_bloated_target_allow_regs_and_accepts_real_loop_wins() {
        // Case A (#990): sp_xor8_fast-like bloat (+77B) must be rejected even under Target scope.
        let legacy_a = FnLirCost {
            bytes: 104,
            weighted_tstates: 1200,
            frame_bytes: 4,
            shadow_switches: 0,
        };
        let vmir_a = FnLirCost {
            bytes: 181,
            weighted_tstates: 1150,
            frame_bytes: 0,
            shadow_switches: 36,
        };
        assert!(!should_adopt_vmir(
            legacy_a,
            vmir_a,
            OptGoal::Speed,
            ShadowOptIn::Target
        ));
        assert!(!should_adopt_vmir(
            legacy_a,
            vmir_a,
            OptGoal::Speed,
            ShadowOptIn::Function
        ));

        // Hot loop win: +4B for 35% fewer loop T-states is accepted under Default and Target.
        let legacy_hot = FnLirCost {
            bytes: 80,
            weighted_tstates: 2000,
            frame_bytes: 6,
            shadow_switches: 0,
        };
        let vmir_hot = FnLirCost {
            bytes: 84,
            weighted_tstates: 1300,
            frame_bytes: 0,
            shadow_switches: 2,
        };
        assert!(should_adopt_vmir(
            legacy_hot,
            vmir_hot,
            OptGoal::Speed,
            ShadowOptIn::Default
        ));
        assert!(should_adopt_vmir(
            legacy_hot,
            vmir_hot,
            OptGoal::Speed,
            ShadowOptIn::Target
        ));
    }

    #[test]
    fn isr_shadow_save_cost_matches_exact_z80_frame_encoding() {
        assert_eq!(isr_shadow_save_cost(RegMask::NONE), (0, 0));
        assert_eq!(isr_shadow_save_cost(RegMask::A_ALT), (6, 37));
        assert_eq!(isr_shadow_save_cost(RegMask::SHADOW_AF), (6, 37));
        // Single 8-bit shadow GPR still requires full `exx; push rr; ...; pop rr; exx`.
        assert_eq!(isr_shadow_save_cost(RegMask::B_ALT), (6, 37));
        assert_eq!(
            isr_shadow_save_cost(
                RegMask::BC_ALT
                    .union(RegMask::DE_ALT)
                    .union(RegMask::HL_ALT)
            ),
            (10, 79)
        );
        assert_eq!(isr_shadow_save_cost(RegMask::SHADOW_ALL), (16, 116));
    }

    #[test]
    fn probe_layout_never_wraps_u16_with_high_ram_base_and_hundreds_of_functions() {
        use aun_ir::{IntType, IrGlobal, IrType, LocalSlot};

        let mut program = aun_front::compile_str(
            0,
            r#"
            static mut VRAM: [u8; 4096] @ 0xC000 = [0u8; 4096];
            pub fn main() -> u8 { VRAM[0] }
            "#,
        )
        .expect("front");
        for gi in 0..8u32 {
            program.globals.push(IrGlobal {
                name: format!("G{gi}"),
                ty: IrType::Array {
                    elem: Box::new(IrType::Int(IntType::U8)),
                    len: 64,
                },
                mutable: true,
                in_rom: false,
                init: Vec::new(),
                fixed_addr: None,
                volatile: false,
                space: None,
                owner_state: None,
                zero_on_enter: false,
                is_extern: false,
                align: 2,
                is_pub: false,
                export_name: None,
                soa: false,
                owned_by_irq: None,
                export_asm_layout: None,
            });
        }
        // 900 functions with 32 bytes of locals each (> 28,800 B sequential, which wrapped u16
        // from opts.ram_base = 0xBB57 in #995!).
        let template = program.functions[0].clone();
        for fi in 1..900u32 {
            let mut f = template.clone();
            f.id = fi;
            f.name = format!("f_{fi}");
            f.is_pub = false;
            f.locals = vec![LocalSlot::new(
                0,
                "buf".into(),
                IrType::Array {
                    elem: Box::new(IrType::Int(IntType::U8)),
                    len: 32,
                },
                true,
            )];
            program.functions.push(f);
        }
        let opts = CompileOptions {
            ram_base: 0xBB57,
            release: true,
            ..CompileOptions::default()
        };
        let analysis = ProgramAnalysis::analyze(&program);
        let probe = VmirCostProbe::new(&program, &analysis, &opts);
        let rb = probe.layout.ram_base;
        assert!(probe.probe_fn_base >= rb);
        assert!(probe.probe_fn_base < probe.callee_dummy_base);
        assert!(probe.callee_dummy_base.wrapping_sub(rb) < 0x8000);
        for (&(fid, sid), &addr) in &probe.layout.slot_addrs {
            assert!(
                addr >= rb && addr.wrapping_sub(rb) < 0x8000,
                "slot ({fid}, {sid}) wrapped out of positive __aun_ram range: addr={addr:#06X}, ram_base={rb:#06X}"
            );
            assert!(
                addr >= probe.callee_dummy_base,
                "callee dummy slot ({fid}, {sid}) collided with probe_fn_base: addr={addr:#06X}"
            );
        }
        for (&gid, &addr) in &*probe.layout.global_addrs {
            if program.globals[gid as usize].fixed_addr.is_none() {
                assert!(
                    addr >= rb && addr.wrapping_sub(rb) < 0x8000,
                    "global {gid} out of positive __aun_ram range: addr={addr:#06X}, ram_base={rb:#06X}"
                );
                assert!(
                    !(0xC000..0xD000).contains(&addr),
                    "global {gid} collided with fixed VRAM global: addr={addr:#06X}"
                );
            }
        }
    }

    #[test]
    fn issue1014_extract_keeps_body_past_aun_asm_and_sldi_labels_until_callee_stub() {
        use crate::lir::{Cond, LirInst, LirRegion, Op8, Reg8, Reg16, SymExpr};

        let mut em = LirEmission::new();
        em.emit_item(LirItem::Equ("__aun_ram".into(), 0xC000))
            .unwrap();
        em.emit_item(LirItem::Label("demo".into())).unwrap();
        // Small prefix before synthetic internal labels (2 bytes).
        em.emit_instruction(LirInst::Ld8 {
            dst: Reg8::B,
            src: Op8::Imm(4),
        })
        .unwrap();
        // Hardware BCD / inline asm block with `__aun_asm_*` label.
        em.emit_item(LirItem::Region(LirRegion::AsmBegin)).unwrap();
        em.emit_item(LirItem::Label("__aun_asm_demo_0_L3".into()))
            .unwrap();
        em.emit_instruction(LirInst::Inc8(Op8::Reg(Reg8::A)))
            .unwrap();
        em.emit_item(LirItem::Region(LirRegion::AsmEnd)).unwrap();
        // Strided LDI loop with `__aun_sldi_*` label.
        em.emit_item(LirItem::Region(LirRegion::AsmBegin)).unwrap();
        em.emit_item(LirItem::Label("__aun_sldi_155_5".into()))
            .unwrap();
        em.emit_instruction(LirInst::Ldi).unwrap();
        em.emit_instruction(LirInst::Dec8(Op8::Reg(Reg8::A)))
            .unwrap();
        em.emit_instruction(LirInst::Jr {
            cond: Some(Cond::NZ),
            target: "__aun_sldi_155_5".into(),
        })
        .unwrap();
        em.emit_item(LirItem::Region(LirRegion::AsmEnd)).unwrap();
        // Trailing inner loop after both synthetic labels (must be included & loop-weighted!).
        em.emit_item(LirItem::Label("demo_bb12".into())).unwrap();
        em.emit_instruction(LirInst::Push(Reg16::IX)).unwrap();
        em.emit_instruction(LirInst::Pop(Reg16::IX)).unwrap();
        em.emit_instruction(LirInst::Djnz("demo_bb12".into()))
            .unwrap();
        em.emit_instruction(LirInst::Call {
            cond: None,
            target: "callee_stub".into(),
        })
        .unwrap();
        em.emit_instruction(LirInst::Ret(None)).unwrap();
        // Trailing appended callee stub — must be dropped!
        em.emit_item(LirItem::Label("callee_stub".into())).unwrap();
        em.emit_instruction(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: SymExpr::Addr(0x1234),
        })
        .unwrap();
        em.emit_instruction(LirInst::Ret(None)).unwrap();

        let callee_labels: HashSet<String> = ["callee_stub".to_string()].into_iter().collect();
        let items = extract_and_superopt_fn_items("demo", &callee_labels, em, false);
        let cost = measure_lir_cost(&items, 0);

        // Must NOT contain trailing callee stub (`ld hl, 0x1234` = 3B + `ret` = 1B).
        assert!(
            !items
                .iter()
                .any(|it| matches!(it, LirItem::Label(l) if l == "callee_stub")),
            "callee stub must be excluded"
        );
        // Verify `peephole::is_intra_fn_label` also classifies every synthetic prefix as intra-fn.
        for lbl in [
            "__aun_asm_demo_0_L3",
            "__aun_sldi_155_5",
            "__aun_ldi_run_155_7",
            "__aun_ldi8_155_9",
            "__scan_cold_save_demo_1",
            "__scan_reenter_demo_1",
        ] {
            assert!(
                crate::peephole::is_intra_fn_label(lbl, Some("demo")),
                "{lbl} must be recognized as an intra-function label"
            );
        }
        assert!(!crate::peephole::is_intra_fn_label(
            "callee_stub",
            Some("demo")
        ));

        // Full body of `demo`:
        // ld b,4 (2) + inc a (1) + ldi (2) + dec a (1) + jr nz (2)
        // + push ix (2) + pop ix (2) + djnz (2) + call (3) + ret (1) = 18 bytes.
        assert_eq!(
            cost.bytes, 18,
            "cost truncated at __aun_asm_ / __aun_sldi_ label: {items:?}"
        );
        // Both loops (`__aun_sldi_155_5` and `demo_bb12`) must receive 10x natural-loop weight:
        // `push ix` (15T) + `pop ix` (14T) + `djnz` (13T) = 42T * 10 = 420T alone!
        assert!(
            cost.weighted_tstates >= 600,
            "inner loops after synthetic labels lost loop weighting: ts={}",
            cost.weighted_tstates
        );
    }

    #[test]
    fn issue1014_compare_fn_measures_full_bcd_function_past_aun_asm_label() {
        let src = r#"
static mut SCORE: bcd<6> = bcd(0);
static mut HIGH: bcd<6> = bcd(100);
static mut OUT: [u8; 8] = [0u8; 8];

#[inline(never)]
fn helper(v: u8) -> u8 {
    v ^ 0x5Au8
}

#[inline(never)]
#[allow_regs(BC', DE', HL')]
pub fn hud_step(x: u8) -> u8 {
    // Emits hardware BCD comparison (`__aun_asm_hud_step_0_L*` internal labels) early in fn.
    let beat: bool = SCORE >= HIGH;
    let mut acc: u8 = if beat { x +% 1u8 } else { x };
    // Substantial loop AFTER the BCD comparison that must be included in probe cost.
    for i in 0u8..8u8 {
        let v: u8 = helper(acc +% i);
        OUT[i] = v;
        acc = acc +% v;
    }
    acc
}

pub fn main() -> u8 {
    hud_step(7u8)
}
"#;
        let mut prog = aun_front::compile_str(0, src).expect("front compile");
        prog.opt_goal = OptGoal::Size;
        let opts = CompileOptions::release();
        let analysis = ProgramAnalysis::analyze_with_options(&prog, &opts);
        let fi = prog
            .functions
            .iter()
            .position(|f| f.name == "hud_step")
            .expect("hud_step");
        let features = crate::features::Z80FeatureSet::resolve(&prog, &opts).unwrap();
        let cfg = crate::vmir::regalloc::RegAllocConfig::from_features_for_fn(
            features,
            &prog.functions[fi],
            false,
            false,
            false,
        );
        let call_clobbers: Vec<RegMask> = analysis
            .fn_clobbers
            .iter()
            .map(|&m| m.union(RegMask::A).union(RegMask::HL))
            .collect();
        let compiled = crate::vmir::isel::compile_mir_fn_via_vmir(
            &prog,
            &prog.functions[fi],
            &analysis.fns[fi],
            &analysis.fns,
            &call_clobbers,
            &cfg,
            false,
            false,
        )
        .expect("vmir ok")
        .expect("vmir compiled")
        .0;
        let probe = VmirCostProbe::new(&prog, &analysis, &opts);
        let (legacy_cost, vmir_cost) = probe
            .compare_fn(&prog, &analysis, &opts, fi, &compiled)
            .expect("probe compared");
        // Before #1014 fix, VMIR broke at `__aun_asm_hud_step_0_*` with ~10-20B and no loop weight.
        assert!(
            legacy_cost.bytes >= 40 && vmir_cost.bytes >= 40,
            "full function after BCD __aun_asm_ label must be measured: legacy={legacy_cost:?} vmir={vmir_cost:?}"
        );
        assert!(
            vmir_cost.weighted_tstates >= 400,
            "post-BCD loop must contribute weighted T-states: legacy={legacy_cost:?} vmir={vmir_cost:?}"
        );
    }

    #[test]
    fn issue1016_partition_bottom_up_waves_handles_dags_and_cycles() {
        // 0 is leaf, 1 and 2 call 0 (parallel wave), 3 calls 1 & 2, 4 <-> 5 cycle calling 0.
        let callees = vec![
            vec![],     // 0
            vec![0],    // 1
            vec![0],    // 2
            vec![1, 2], // 3
            vec![0, 5], // 4
            vec![4],    // 5
        ];
        let waves = partition_bottom_up_waves(&callees);
        assert_eq!(waves, vec![vec![0], vec![1, 2], vec![4], vec![5], vec![3]]);
    }

    #[test]
    fn issue1016_parallel_wave_probing_matches_single_threaded_output() {
        let src = r#"
static mut A: [u8; 16] = [0u8; 16];
static mut B: [u8; 16] = [0u8; 16];
static mut C: [u8; 16] = [0u8; 16];
static mut D: [u8; 16] = [0u8; 16];

#[inline(never)]
fn leaf_mix(k: u8) -> u8 {
    let mut acc: u8 = 0u8;
    for i in 0u8..16u8 {
        acc = acc +% ((A[i] ^ B[i]) +% (C[i] ^ D[i]) +% k);
    }
    acc
}

#[inline(never)]
fn leaf_xor(k: u8) -> u8 {
    let mut acc: u8 = 0u8;
    for i in 0u8..16u8 {
        let v: u8 = (A[i] +% C[i]) ^ (B[i] +% D[i]);
        A[i] = v ^ k;
        acc = acc +% v;
    }
    acc
}

pub fn main() -> u8 {
    leaf_mix(3u8) +% leaf_xor(5u8)
}
"#;
        let prog = aun_front::compile_str(0, src).expect("front compile #1016");
        let opts = CompileOptions::release();
        struct ResetJobs;
        impl Drop for ResetJobs {
            fn drop(&mut self) {
                aun_ir::parallel::set_jobs(0);
            }
        }
        let _guard = ResetJobs;
        aun_ir::parallel::set_jobs(1);
        let out_j1 = crate::compile_z80_with_options(&prog, &[], opts.clone()).expect("jobs=1");
        aun_ir::parallel::set_jobs(4);
        let out_j4 = crate::compile_z80_with_options(&prog, &[], opts.clone()).expect("jobs=4");
        assert_eq!(
            out_j1.resident_bin, out_j4.resident_bin,
            "wave-parallel VMIR probing must be bit-for-bit deterministic across --jobs 1 and 4"
        );
    }
}
