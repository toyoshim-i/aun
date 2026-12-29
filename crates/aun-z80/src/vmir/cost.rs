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
use crate::lir::{LirEmission, LirInst, LirItem, LirLine, relax_jp_to_jr};
use crate::overlay::{OverlayOwner, OverlayPlan};
use crate::regalloc::RegMask;
use crate::uchiguri::{FnRamFrame, RamLayout};
use crate::vmir::isel::VmirCompiledFn;
use aun_ir::{IrProgram, OptGoal, SlotId};
use std::collections::{HashMap, HashSet};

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

/// Reusable lightweight layout + resident overlay plan for single-function cost probing.
pub(crate) struct VmirCostProbe {
    layout: RamLayout,
    plan: OverlayPlan,
    helpers: ProbeHelperConfig,
    remat_info: RematProgramInfo,
    frame_idx_by_fn_id: HashMap<u32, usize>,
    probe_fn_base: u16,
    callee_dummy_base: u16,
    /// Lazily cached single-function LIR bodies of direct callees so Stage-2 inter-procedural
    /// peepholes (`compute_module_callee_summaries`) see exact callee clobber sets (e.g. `HL`-clean
    /// leaf helpers) during single-function Legacy vs VMIR probing.
    callee_lir_cache: HashMap<u32, Vec<LirLine>>,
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
        let mut frame_idx_by_fn_id = HashMap::with_capacity(program.functions.len());
        for f in &program.functions {
            let mut foff = 0u16;
            for local in &f.locals {
                let sz = program.type_size(&local.ty).max(1);
                let rel = foff.min(0x01F0);
                slot_addrs.insert((f.id, local.id), callee_dummy_base.saturating_add(rel));
                foff = foff.saturating_add(sz).min(0x01F0);
            }
            let idx = fn_frames.len();
            frame_idx_by_fn_id.insert(f.id, idx);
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
            global_addrs,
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

        Self {
            layout,
            plan,
            helpers,
            remat_info,
            frame_idx_by_fn_id,
            probe_fn_base,
            callee_dummy_base,
            callee_lir_cache: HashMap::new(),
        }
    }

    /// Collects and caches LIR bodies of direct internal callees of `func` so inter-procedural
    /// Stage-2 peepholes see exact callee register preservation during cost probing.
    fn collect_callee_stubs(
        &mut self,
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        opts: &CompileOptions,
        func: &aun_ir::IrFunction,
    ) -> (Vec<LirLine>, HashSet<String>) {
        let mut callee_ids: Vec<u32> = Vec::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let aun_ir::IrInst::Call { func: cid, .. } = inst
                    && *cid != func.id
                    && !callee_ids.contains(cid)
                {
                    callee_ids.push(*cid);
                }
            }
        }
        let mut stubs = Vec::new();
        let mut callee_entry_labels = HashSet::new();
        for cid in callee_ids {
            if let Some(cf) = program.functions.get(cid as usize) {
                let csym = z80_sym(&cf.name);
                callee_entry_labels.insert(format!("{csym}__ix"));
                callee_entry_labels.insert(csym);
                if let Some(exp) = &cf.export_name {
                    callee_entry_labels.insert(exp.clone());
                }
            }
            if !self.callee_lir_cache.contains_key(&cid) {
                let Some(cf) = program.functions.get(cid as usize) else {
                    continue;
                };
                if cf.is_test || cf.blocks.is_empty() {
                    continue;
                }
                let lines = if let Some(compiled) = analysis.vmir_fns.get(&cid) {
                    let mut em = LirEmission::new();
                    let emit_ctx = crate::vmir::lower::VmirEmitCtx {
                        overlay: None,
                        isr_frame: None,
                        shared_muls: Some(&self.helpers.shared_muls),
                    };
                    if crate::vmir::lower::emit_vmir_compiled_fn_with_ctx(
                        program,
                        compiled,
                        &self.layout,
                        &emit_ctx,
                        &mut em,
                    )
                    .is_ok()
                    {
                        em.into_lines()
                    } else {
                        Vec::new()
                    }
                } else {
                    let cfa = &analysis.fns[cid as usize];
                    let (val_offs, _scratch_sz, _, outer_rel) =
                        crate::uchiguri::color_fn_scratch(program, cf, cfa, &analysis.fn_clobbers);
                    let sbase = self.callee_dummy_base.saturating_add(0x0200);
                    self.layout.fn_scratch_bases.insert(cid, sbase);
                    self.layout.fn_val_offsets.insert(cid, val_offs);
                    if let Some(rel) = outer_rel {
                        self.layout
                            .fn_outer_ix_spill_addrs
                            .insert(cid, sbase.saturating_add(rel));
                    }
                    crate::codegen::emit_legacy_fn_for_probe(
                        program,
                        analysis,
                        &self.layout,
                        &self.plan,
                        opts,
                        &self.helpers,
                        cf,
                    )
                    .map(|em| {
                        em.into_lines()
                            .into_iter()
                            .filter(|l| {
                                !matches!(&l.item, LirItem::Equ(name, _) if name == "__aun_ram")
                            })
                            .collect()
                    })
                    .unwrap_or_default()
                };
                self.callee_lir_cache.insert(cid, lines);
            }
            if let Some(lines) = self.callee_lir_cache.get(&cid) {
                if let Some(LirItem::Label(first_lbl)) = lines
                    .iter()
                    .map(|l| &l.item)
                    .find(|it| matches!(it, LirItem::Label(_)))
                {
                    callee_entry_labels.insert(first_lbl.clone());
                }
                stubs.extend(lines.iter().cloned());
            }
        }
        (stubs, callee_entry_labels)
    }

    /// Compares exact post-peephole LIR costs of Legacy vs VMIR for function `fi`, returning
    /// `Some((legacy_cost, vmir_cost))` when both lower cleanly.
    pub(crate) fn compare_fn(
        &mut self,
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        opts: &CompileOptions,
        fi: usize,
        compiled: &VmirCompiledFn,
    ) -> Option<(FnLirCost, FnLirCost)> {
        let func = &program.functions[fi];
        let fa = &analysis.fns[fi];
        let sym = z80_sym(&func.name);
        let size_mode =
            program.fn_opt_goal(func.id) == OptGoal::Size && func.cycle_budget.is_none();

        // 1. Populate exact single-function Legacy locals + scratch layout for `fi` inside the
        //    dedicated `[probe_fn_base .. callee_dummy_base)` region (guaranteed `>= ram_base`
        //    and disjoint from all callee dummy param slots).
        let (rel_offs, loc_sz) = crate::uchiguri::color_fn_locals(program, func, fa);
        let (val_offs, scratch_sz, ded_bytes, outer_ix_spill_rel) =
            crate::uchiguri::color_fn_scratch(program, func, fa, &analysis.fn_clobbers);
        let fn_base = self.probe_fn_base;
        let saved_slots: Vec<(SlotId, u16)> = func
            .locals
            .iter()
            .filter_map(|l| {
                self.layout
                    .slot_addrs
                    .get(&(func.id, l.id))
                    .map(|&a| (l.id, a))
            })
            .collect();
        for (slot_idx, &rel_opt) in rel_offs.iter().enumerate() {
            if let Some(rel) = rel_opt {
                self.layout
                    .slot_addrs
                    .insert((func.id, slot_idx as SlotId), fn_base.saturating_add(rel));
            } else {
                self.layout
                    .slot_addrs
                    .remove(&(func.id, slot_idx as SlotId));
            }
        }
        let scratch_base = fn_base.saturating_add(loc_sz);
        debug_assert!(
            fn_base >= self.layout.ram_base && scratch_base >= self.layout.ram_base,
            "VmirCostProbe frame must stay >= ram_base for __aun_ram peepholes"
        );
        self.layout.fn_scratch_bases.insert(func.id, scratch_base);
        self.layout.fn_val_offsets.insert(func.id, val_offs);
        if let Some(rel) = outer_ix_spill_rel {
            self.layout
                .fn_outer_ix_spill_addrs
                .insert(func.id, scratch_base.saturating_add(rel));
        } else {
            self.layout.fn_outer_ix_spill_addrs.remove(&func.id);
        }
        let sb_lo = scratch_base.saturating_add(ded_bytes);
        let sb_hi = scratch_base.saturating_add(scratch_sz);
        let mut legacy_sb: HashMap<String, (u16, u16)> = HashMap::new();
        if sb_hi > sb_lo {
            self.layout
                .fn_sb_scratch_ranges
                .insert(func.id, (sb_lo, sb_hi));
            legacy_sb.insert(sym.clone(), (sb_lo, sb_hi));
        } else {
            self.layout.fn_sb_scratch_ranges.remove(&func.id);
        }
        let frame_idx = *self.frame_idx_by_fn_id.get(&func.id)?;
        let saved_frame = self.layout.fn_frames[frame_idx].clone();
        self.layout.fn_frames[frame_idx].locals_base = fn_base;
        self.layout.fn_frames[frame_idx].locals_size = loc_sz;
        self.layout.fn_frames[frame_idx].scratch_base = scratch_base;
        self.layout.fn_frames[frame_idx].scratch_size = scratch_sz;
        self.layout.ram_end = self
            .layout
            .ram_end
            .max(scratch_base.saturating_add(scratch_sz).saturating_add(16));

        // 2. Emit & peephole-optimize Legacy LIR (including direct callee stubs, remat_info,
        //    shared size helpers, and superopt so Legacy matches the real release pipeline).
        let (callee_stubs, callee_entry_labels) =
            self.collect_callee_stubs(program, analysis, opts, func);
        let legacy_res = (|| -> Option<(FnLirCost, FnLirCost)> {
            let legacy_raw = crate::codegen::emit_legacy_fn_for_probe(
                program,
                analysis,
                &self.layout,
                &self.plan,
                opts,
                &self.helpers,
                func,
            )
            .ok()?;
            let mut legacy_lines = legacy_raw.into_lines();
            legacy_lines.extend(callee_stubs.iter().cloned());
            let legacy_raw = LirEmission::from_lines(legacy_lines);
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
                        && let Some(&addr) = self.layout.slot_addrs.get(&(func.id, local.id))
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
                    && let Some(&addr) = self.layout.slot_addrs.get(&(func.id, local.id))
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
            legacy_priv.insert(sym.clone(), legacy_priv_vec);
            let mut legacy_no_bc = HashSet::new();
            if !analysis.fn_clobbers[fi].contains(RegMask::BC) {
                legacy_no_bc.insert(sym.clone());
            }
            let legacy_opt = crate::peephole::optimize_lir_full_with_goal(
                legacy_raw,
                &legacy_priv,
                &legacy_sb,
                &legacy_no_bc,
                Some(&self.remat_info),
                size_mode,
            );
            let mut legacy_items =
                extract_and_superopt_fn_items(&sym, &callee_entry_labels, legacy_opt, opts.release);
            relax_jp_to_jr(&mut legacy_items);
            let legacy_cost = measure_lir_cost(&legacy_items, loc_sz.saturating_add(scratch_sz));

            // 3. Emit & peephole-optimize VMIR LIR.
            let vmir_cost = self.emit_and_measure_vmir(
                program,
                analysis,
                opts,
                fi,
                func,
                frame_idx,
                &sym,
                size_mode,
                compiled,
                callee_stubs,
                &callee_entry_labels,
            )?;

            Some((legacy_cost, vmir_cost))
        })();

        // Restore `fi`'s slots/frame back into the disjoint `callee_dummy_base` region so
        // probing callers later never collides with `fi`'s parameter addresses.
        for local in &func.locals {
            self.layout.slot_addrs.remove(&(func.id, local.id));
        }
        for local in &func.locals {
            self.layout.slot_addrs.remove(&(func.id, local.id));
        }
        for (sid, addr) in saved_slots {
            self.layout.slot_addrs.insert((func.id, sid), addr);
        }
        self.layout.fn_frames[frame_idx] = saved_frame;
        legacy_res
    }

    /// Measures exact post-peephole LIR cost for an alternate VMIR candidate (such as the
    /// main-bank-only fallback when a shadow-bank candidate is rejected) without re-probing Legacy.
    pub(crate) fn measure_vmir_only(
        &mut self,
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        opts: &CompileOptions,
        fi: usize,
        compiled: &VmirCompiledFn,
    ) -> Option<FnLirCost> {
        let func = &program.functions[fi];
        let sym = z80_sym(&func.name);
        let size_mode =
            program.fn_opt_goal(func.id) == OptGoal::Size && func.cycle_budget.is_none();
        let frame_idx = *self.frame_idx_by_fn_id.get(&func.id)?;
        let saved_frame = self.layout.fn_frames[frame_idx].clone();
        let saved_slots: Vec<(SlotId, u16)> = func
            .locals
            .iter()
            .filter_map(|l| {
                self.layout
                    .slot_addrs
                    .get(&(func.id, l.id))
                    .map(|&a| (l.id, a))
            })
            .collect();
        let (callee_stubs, callee_entry_labels) =
            self.collect_callee_stubs(program, analysis, opts, func);
        let res = self.emit_and_measure_vmir(
            program,
            analysis,
            opts,
            fi,
            func,
            frame_idx,
            &sym,
            size_mode,
            compiled,
            callee_stubs,
            &callee_entry_labels,
        );
        for local in &func.locals {
            self.layout.slot_addrs.remove(&(func.id, local.id));
        }
        for (sid, addr) in saved_slots {
            self.layout.slot_addrs.insert((func.id, sid), addr);
        }
        self.layout.fn_frames[frame_idx] = saved_frame;
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_and_measure_vmir(
        &mut self,
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        opts: &CompileOptions,
        fn_idx: usize,
        func: &aun_ir::IrFunction,
        frame_idx: usize,
        sym: &str,
        size_mode: bool,
        compiled: &VmirCompiledFn,
        callee_stubs: Vec<crate::lir::LirLine>,
        callee_entry_labels: &HashSet<String>,
    ) -> Option<FnLirCost> {
        let fn_base = self.probe_fn_base;
        self.layout.fn_frames[frame_idx].locals_base = fn_base;
        self.layout.fn_frames[frame_idx].locals_size = compiled.frame_bytes;
        self.layout.fn_frames[frame_idx].scratch_base =
            fn_base.saturating_add(compiled.frame_bytes);
        self.layout.fn_frames[frame_idx].scratch_size = 0;
        self.layout.ram_end = self.layout.ram_end.max(
            fn_base
                .saturating_add(compiled.frame_bytes)
                .saturating_add(16),
        );
        // Align `layout.slot_addrs` for local frame slots with VMIR's packed frame offsets so
        // `emit_vmir_compiled_fn_with_ctx` and `vmir_priv_vec` agree on every local address.
        for local in &func.locals {
            self.layout.slot_addrs.remove(&(func.id, local.id));
        }
        for slot in &compiled.vmir.frame_slots {
            if let crate::vmir::FrameSlotKind::Local(lid) = slot.kind
                && let Some(&rel_off) = compiled.slot_offsets.get(&slot.id)
            {
                self.layout
                    .slot_addrs
                    .insert((func.id, lid), fn_base.saturating_add(rel_off));
            }
        }
        let isr_frame = if func.interrupt_source.is_some() {
            let features = crate::features::Z80FeatureSet::resolve(program, opts).ok()?;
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
                    features.any_fn_allows_shadow(program),
                )
                .ok()?,
            )
        } else {
            None
        };
        let mut vmir_raw = LirEmission::new();
        vmir_raw
            .emit_item(LirItem::Equ("__aun_ram".to_string(), self.layout.ram_base))
            .ok()?;
        let emit_ctx = crate::vmir::lower::VmirEmitCtx {
            overlay: None,
            isr_frame,
            shared_muls: Some(&self.helpers.shared_muls),
        };
        crate::vmir::lower::emit_vmir_compiled_fn_with_ctx(
            program,
            compiled,
            &self.layout,
            &emit_ctx,
            &mut vmir_raw,
        )
        .ok()?;
        let mut vmir_lines = vmir_raw.into_lines();
        vmir_lines.extend(callee_stubs);
        let vmir_raw = LirEmission::from_lines(vmir_lines);
        let mut vmir_priv_vec: Vec<(u16, u16)> = Vec::new();
        for slot in &compiled.vmir.frame_slots {
            if !slot.addr_taken
                && slot.size > 0
                && let Some(&rel_off) = compiled.slot_offsets.get(&slot.id)
            {
                let addr = fn_base.saturating_add(rel_off);
                vmir_priv_vec.push((addr, addr.saturating_add(slot.size)));
            }
        }
        let mut vmir_priv = HashMap::new();
        vmir_priv.insert(sym.to_string(), vmir_priv_vec);
        let mut vmir_no_bc = HashSet::new();
        if !compiled.clobber_mask.contains(RegMask::BC) {
            vmir_no_bc.insert(sym.to_string());
        }
        let empty_sb = HashMap::new();
        let vmir_opt = crate::peephole::optimize_lir_full_with_goal(
            vmir_raw,
            &vmir_priv,
            &empty_sb,
            &vmir_no_bc,
            Some(&self.remat_info),
            size_mode,
        );
        let mut vmir_items =
            extract_and_superopt_fn_items(sym, callee_entry_labels, vmir_opt, opts.release);
        relax_jp_to_jr(&mut vmir_items);
        Some(measure_lir_cost(&vmir_items, compiled.frame_bytes))
    }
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
        crate::superopt::optimize_lir(&mut items, &mut annots);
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
        for (&gid, &addr) in &probe.layout.global_addrs {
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
        let mut probe = VmirCostProbe::new(&prog, &analysis, &opts);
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
}
