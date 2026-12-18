//! Per-blob Z80 overlay compilation and HSM depth-wave partitioning.
//!
//! Sibling states at the same HSM ancestor depth never share ancestor/descendant
//! symbol or address-span dependencies, so they can be compiled, peephole-optimized,
//! outlined, and assembled in parallel across worker threads while preserving
//! bit-for-bit deterministic output in canonical blob index order.

use std::collections::{BTreeSet, HashMap, HashSet};

fn collect_runtime_helpers(syms: &HashMap<String, u16>) -> BTreeSet<String> {
    syms.keys()
        .filter(|k| k.starts_with("__aun_"))
        .cloned()
        .collect()
}

fn synth_extra_flags(
    available_runtime_helpers: &BTreeSet<String>,
    owned_smc_states: &[u8],
    reuse_dispatch: bool,
    size_mode: bool,
) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    h ^= u64::from(reuse_dispatch) | (u64::from(size_mode) << 1);
    h = h.wrapping_mul(0x100000001b3);
    for &st in owned_smc_states {
        h ^= u64::from(st);
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= 0xfe;
    h = h.wrapping_mul(0x100000001b3);
    for name in available_runtime_helpers {
        for &b in name.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

use aun_ir::blob_synth::{BlobContentKey, BlobSynthCache, partition_hsm_depth_waves};
use aun_ir::{IrFunction, IrProgram};

use crate::{
    CompileOptions, ExternalAsm, analysis, asm, codegen, jumptable, lir, outliner, overlay,
    peephole, superopt, uchiguri,
};

/// Address-independent synthesized LIR for a single overlay blob, cached across
/// size probes (`probe_blob`) and final emission (`overlay_blob`).
pub(crate) struct SynthesizedOverlayBlob {
    pub items: Vec<lir::LirItem>,
    pub external_text: String,
    pub blob_local_defs: HashSet<String>,
}

/// Read-only compilation environment shared across parallel overlay blob workers.
pub(crate) struct OverlayCompileEnv<'a> {
    pub program: &'a IrProgram,
    pub analysis: &'a analysis::ProgramAnalysis,
    pub layout: &'a uchiguri::RamLayout,
    pub opts: &'a CompileOptions,
    pub fn_private_ranges: &'a HashMap<String, Vec<(u16, u16)>>,
    pub fn_sb_ranges: &'a HashMap<String, (u16, u16)>,
    pub no_bc_fns: &'a HashSet<String>,
    pub forbidden_calls: &'a HashSet<String>,
    pub external_asms: &'a [ExternalAsm],
    pub implicit_global_externs: &'a HashSet<String>,
    pub remat_info: &'a analysis::RematProgramInfo,
    pub synth_cache: &'a BlobSynthCache<SynthesizedOverlayBlob>,
}

/// Output of compiling and assembling a single overlay blob.
pub(crate) struct CompiledOverlayBlob {
    pub input: asm::AssemblyInput,
    pub asm_listing: String,
    pub assembled: asm::AsmOutput,
}

pub(crate) fn overlay_protected_smc_syms(
    program: &IrProgram,
    machine_id: u32,
    state_id: u8,
    stream: &lir::LirEmission,
) -> HashSet<String> {
    let mut protected = HashSet::new();
    let Some(mdef) = program.machines.get(machine_id as usize) else {
        return protected;
    };
    if !mdef.smc {
        return protected;
    }
    let tbl_lbl = format!("{}_smc_tbl_s{}", mdef.name, state_id);
    let blob_owns_table = stream
        .lines()
        .iter()
        .any(|l| matches!(&l.item, lir::LirItem::Label(lbl) if lbl == &tbl_lbl));
    if !blob_owns_table || state_id == mdef.initial_state {
        if let Some(st) = mdef.states.get(state_id as usize) {
            for &fid in st.methods.values().chain(st.on_exit.iter()) {
                if let Some(f) = program.functions.get(fid as usize) {
                    protected.insert(analysis::z80_sym(&f.name));
                }
            }
        }
        for ((mid, _), st_map) in &program.naked_state_methods {
            if *mid == mdef.id
                && let Some(&eid) = st_map.get(&state_id)
                && let Some(ef) = program.externs.get(eid as usize)
            {
                protected.insert(analysis::z80_sym(&ef.name));
            }
        }
    }
    protected
}

/// Pre-synthesizes a set of overlay blobs in parallel into `env.synth_cache` (Stage 1 only,
/// address-independent), so subsequent `probe_blob` and final `overlay_blob` passes hit the
/// cache and only run lightweight Stage 2 assembly.
pub(crate) fn prewarm_overlay_blobs(
    env: &OverlayCompileEnv<'_>,
    plan: &overlay::OverlayPlan,
    blob_indices: &[usize],
    res_syms: &HashMap<String, u16>,
    effective_fn_alias: &(dyn Fn(&IrFunction) -> Option<String> + Sync),
) -> Result<(), String> {
    if blob_indices.len() <= 1 {
        return Ok(());
    }
    let _t = aun_ir::timings::phase_detail("z80::prewarm_blobs", || {
        format!("{} blobs", blob_indices.len())
    });
    let available_runtime_helpers = collect_runtime_helpers(res_syms);
    let reuse_dispatch = res_syms.contains_key("__aun_jtbl_dispatch");
    let size_mode = env.program.opt_goal == aun_ir::OptGoal::Size;
    let results: Vec<Result<(), String>> =
        aun_ir::parallel::par_map_indexed(blob_indices, |_, &bi| {
            let blob = &plan.blobs[bi];
            let is_primary_blob = plan.is_primary_blob(blob.blob_id as usize);
            let owned_smc_states = codegen::owned_smc_table_states(env.program, plan, blob);
            let extra_flags = synth_extra_flags(
                &available_runtime_helpers,
                &owned_smc_states,
                reuse_dispatch,
                size_mode,
            );
            let key = BlobContentKey::from_spec(blob, is_primary_blob, extra_flags);
            env.synth_cache.get_or_synthesize(key, |_| {
                synthesize_overlay_blob_stage1(
                    env,
                    plan,
                    blob,
                    is_primary_blob,
                    &available_runtime_helpers,
                    &owned_smc_states,
                    reuse_dispatch,
                    size_mode,
                    effective_fn_alias,
                )
            })?;
            Ok(())
        });
    for res in results {
        res?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn synthesize_overlay_blob_stage1(
    env: &OverlayCompileEnv<'_>,
    plan: &overlay::OverlayPlan,
    blob: &overlay::LoadOpSpec,
    is_primary_blob: bool,
    available_runtime_helpers: &BTreeSet<String>,
    owned_smc_states: &[u8],
    reuse_dispatch: bool,
    size_mode: bool,
    effective_fn_alias: &(dyn Fn(&IrFunction) -> Option<String> + Sync),
) -> Result<SynthesizedOverlayBlob, String> {
    let raw_ovl = codegen::emit_overlay_blob_body_z80_lir(
        env.program,
        env.analysis,
        env.layout,
        env.opts.clone(),
        plan,
        blob,
        available_runtime_helpers,
    )?;
    let ovl_opt_asm = peephole::optimize_lir_full_with_goal(
        raw_ovl,
        env.fn_private_ranges,
        env.fn_sb_ranges,
        env.no_bc_fns,
        Some(env.remat_info),
        size_mode,
    );
    let ovl_protected =
        overlay_protected_smc_syms(env.program, blob.machine_id, blob.state_id, &ovl_opt_asm);
    let ovl_opt_asm =
        peephole::collapse_smc_forwarding_stubs(ovl_opt_asm, env.program, &ovl_protected);
    let ovl_opt_asm =
        peephole::fold_identical_isr_clones(ovl_opt_asm, env.program, env.layout, &ovl_protected);
    let (mut ovl_lir_items, mut ovl_lir_annots) = superopt::emission_parts(ovl_opt_asm);
    let jtbl_prefix = format!("__aun_jt_ovl{}_", blob.blob_id);
    jumptable::compress_jump_tables_with_annots(
        env.program,
        &mut ovl_lir_items,
        &jtbl_prefix,
        reuse_dispatch,
        Some(&mut ovl_lir_annots),
    );
    let out_prefix = format!("__aun_out_ovl{}_", blob.blob_id);
    outliner::outline_lir_for_program(
        env.program,
        &mut ovl_lir_items,
        env.forbidden_calls,
        &out_prefix,
        Some(&mut ovl_lir_annots),
    );
    superopt::optimize_lir(&mut ovl_lir_items, &mut ovl_lir_annots);
    lir::relax_jp_to_jr(&mut ovl_lir_items);

    let mut ovl_fn_aliases: HashMap<String, String> = HashMap::new();
    for &fid in &blob.fn_ids {
        let f = &env.program.functions[fid];
        if !f.is_test
            && !f.blocks.is_empty()
            && let Some(alias) = effective_fn_alias(f)
        {
            ovl_fn_aliases.insert(analysis::z80_sym(&f.name), alias);
        }
    }
    let items = if ovl_fn_aliases.is_empty() {
        ovl_lir_items
    } else {
        let mut out = Vec::with_capacity(ovl_lir_items.len() + ovl_fn_aliases.len());
        for item in ovl_lir_items {
            if let lir::LirItem::Label(ref lbl) = item
                && let Some(alias) = ovl_fn_aliases.get(lbl)
            {
                out.push(lir::LirItem::Label(alias.clone()));
            }
            out.push(item);
        }
        out
    };

    let mut blob_local_defs: HashSet<String> = HashSet::new();
    for &fid in &blob.fn_ids {
        blob_local_defs.insert(analysis::z80_sym(&env.program.functions[fid].name));
    }
    if is_primary_blob {
        for (&eid, body) in &env.program.naked_bodies {
            let ef = &env.program.externs[eid as usize];
            if ef.owner_state == Some((blob.machine_id, blob.state_id)) {
                let sym = body
                    .export_name
                    .clone()
                    .unwrap_or_else(|| analysis::z80_sym(&ef.name));
                blob_local_defs.insert(sym);
            }
        }
    }
    for &gid in &blob.rom_global_ids {
        blob_local_defs.insert(env.program.globals[gid].name.clone());
    }
    if let Some(mdef) = env.program.machines.get(blob.machine_id as usize) {
        for &to_state in owned_smc_states {
            blob_local_defs.insert(format!("{}_smc_tbl_s{}", mdef.name, to_state));
        }
    }

    let mut external_text = String::new();
    codegen::append_overlay_naked_asms(&mut external_text, env.program, plan, blob);
    codegen::append_overlay_external_asms(&mut external_text, blob, env.external_asms);

    Ok(SynthesizedOverlayBlob {
        items,
        external_text,
        blob_local_defs,
    })
}

/// Compiles, optimizes, outlines, and assembles a single overlay blob at `origin`.
///
/// Address-independent LIR synthesis (codegen -> peephole -> jumptable -> outliner ->
/// superopt -> JP->JR relaxation) is cached in `env.synth_cache` keyed by [`BlobContentKey`]
/// so unchanged blobs probed during multi-space spill refinement are never re-peepholed
/// during final emission.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_overlay_blob(
    env: &OverlayCompileEnv<'_>,
    plan: &overlay::OverlayPlan,
    blob: &overlay::LoadOpSpec,
    origin: u16,
    visible_syms: &HashMap<String, u16>,
    effective_fn_alias: &(dyn Fn(&IrFunction) -> Option<String> + Sync),
    timing_phase: &'static str,
    build_listing: bool,
) -> Result<CompiledOverlayBlob, String> {
    let _t_ovl = aun_ir::timings::phase_detail(timing_phase, || {
        format!("blob#{} {}", blob.blob_id, blob.space_name)
    });
    let is_primary_blob = plan.is_primary_blob(blob.blob_id as usize);
    let available_runtime_helpers = collect_runtime_helpers(visible_syms);
    let owned_smc_states = codegen::owned_smc_table_states(env.program, plan, blob);
    let reuse_dispatch = visible_syms.contains_key("__aun_jtbl_dispatch");
    let size_mode = env.program.opt_goal == aun_ir::OptGoal::Size;
    let extra_flags = synth_extra_flags(
        &available_runtime_helpers,
        &owned_smc_states,
        reuse_dispatch,
        size_mode,
    );
    let key = BlobContentKey::from_spec(blob, is_primary_blob, extra_flags);

    let synth = env.synth_cache.get_or_synthesize(key, |_| {
        synthesize_overlay_blob_stage1(
            env,
            plan,
            blob,
            is_primary_blob,
            &available_runtime_helpers,
            &owned_smc_states,
            reuse_dispatch,
            size_mode,
            effective_fn_alias,
        )
    })?;

    // Stage 2: Lightweight address-dependent header + assembly at `origin`.
    let global_names: HashSet<&str> = env
        .layout
        .global_entries
        .iter()
        .map(|g| g.name.as_str())
        .collect();
    let mut sorted_syms: Vec<(&String, &u16)> = visible_syms
        .iter()
        .filter(|(k, _)| {
            k.as_str() != "__aun_ram"
                && !global_names.contains(k.as_str())
                && !synth.lir.blob_local_defs.contains(k.as_str())
        })
        .collect();
    sorted_syms.sort_by_key(|(k, _)| k.as_str());

    let mut header_items: Vec<lir::LirItem> = Vec::with_capacity(2 + sorted_syms.len());
    header_items.push(lir::LirItem::Comment(format!(
        "; Overlay blob #{} ({}) in space `{}` linked at 0x{:04X}",
        blob.blob_id, blob.state_name, blob.space_name, origin
    )));
    header_items.push(lir::LirItem::Org(origin));
    for (name, &addr) in sorted_syms {
        header_items.push(lir::LirItem::Equ(name.clone(), addr));
    }

    let mut ovl_input = asm::AssemblyInput::new();
    ovl_input.push_items(&header_items);
    ovl_input.push_items(&synth.lir.items);
    ovl_input.push_external_text(&synth.lir.external_text);
    let asm_listing = if build_listing {
        ovl_input.listing().to_string()
    } else {
        String::new()
    };
    let assembled = asm::assemble_input(&ovl_input, origin, 0xC000, env.implicit_global_externs)?;

    Ok(CompiledOverlayBlob {
        input: ovl_input,
        asm_listing,
        assembled,
    })
}

/// Partitions `0..plan.blobs.len()` into HSM ancestor-depth waves via the shared
/// `aun_ir::blob_synth::partition_hsm_depth_waves` scheduler.
pub(crate) fn partition_overlay_waves(
    program: &IrProgram,
    plan: &overlay::OverlayPlan,
) -> Vec<Vec<Vec<usize>>> {
    partition_hsm_depth_waves(program, plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CompileOptions, compile_z80_with_options};

    #[test]
    fn parallel_overlay_waves_match_single_threaded_output() {
        let src = r#"
target TestZ80 : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xDE00..0xDFFF;
    on_swap(ops: &const [LoadOp]) => noop_swap(ops);
}

fn noop_swap(_ops: &const [LoadOp]) {}

machine Game {
    #[swap_boundary]
    state Title { cursor: u8 };

    #[swap_boundary]
    state Play {
        score: u16,

        #[swap_boundary]
        state Stage1 { hp: u8 };

        #[swap_boundary]
        state Stage2 { wave: u8 };

        #[swap_boundary]
        state Stage3 { bonus: u8 };

        initial Stage1;
    }

    #[swap_boundary]
    state GameOver { code: u8 };

    transitions {
        Title -> Play;
        Play::Stage1 -> Play::Stage2;
        Play::Stage2 -> Play::Stage3;
        Play -> GameOver;
        GameOver -> Title;
    }

    on Title {
        fn tick(&mut self, x: u8) -> u8 {
            let v: u8 = self.cursor +% x +% 1u8;
            goto Play { score: v as u16, hp: 1u8 };
            v
        }
    }

    on Play {
        fn add_score(&mut self, pts: u16) {
            self.score = self.score +% pts;
        }
    }

    on Play::Stage1 {
        fn tick(&mut self, x: u8) -> u8 {
            let mut acc: u8 = x +% self.hp;
            let mut i: u8 = 0u8;
            while i < 4u8 {
                acc = acc +% i +% 3u8;
                i = i +% 1u8;
            }
            self.add_score(acc as u16);
            goto Play::Stage2 { wave: acc };
            acc
        }
    }

    on Play::Stage2 {
        fn tick(&mut self, x: u8) -> u8 {
            let mut acc: u8 = x ^ self.wave;
            let mut i: u8 = 0u8;
            while i < 4u8 {
                acc = acc ^ (i +% 7u8);
                i = i +% 1u8;
            }
            self.add_score(acc as u16);
            goto Play::Stage3 { bonus: acc };
            acc
        }
    }

    on Play::Stage3 {
        fn tick(&mut self, x: u8) -> u8 {
            let v: u8 = (x +% self.bonus +% 11u8) ^ 0x5Au8;
            self.add_score(v as u16);
            goto GameOver { code: v };
            v
        }
    }

    on GameOver {
        fn tick(&mut self, x: u8) -> u8 {
            let v: u8 = (self.code ^ x) ^ 0xFFu8;
            goto Title { cursor: v };
            v
        }
    }
}

pub fn main() -> u8 {
    let mut g: Game = Game::new();
    let a: u8 = g.tick(1u8);
    let b: u8 = g.tick(a);
    let c: u8 = g.tick(b);
    let d: u8 = g.tick(c);
    g.tick(d)
}
"#;
        let program = aun_front::compile_str(0, src).expect("front compile should succeed");
        let plan =
            overlay::partition_program(&program, &[]).expect("overlay partition should succeed");
        let waves = partition_overlay_waves(&program, &plan);
        assert!(
            waves.len() >= 2,
            "expected at least 2 HSM depth waves, got {:?}",
            waves
        );
        assert!(
            waves.iter().any(|w| w.len() >= 3),
            "expected sibling states grouped into the same wave, got {:?}",
            waves
        );

        let opts = CompileOptions::release();
        aun_ir::parallel::set_jobs(1);
        let out_1 = compile_z80_with_options(&program, &[], opts.clone())
            .expect("single-threaded overlay compile should succeed");
        aun_ir::parallel::set_jobs(4);
        let out_4 = compile_z80_with_options(&program, &[], opts)
            .expect("4-thread overlay compile should succeed");
        aun_ir::parallel::set_jobs(0);

        assert_eq!(out_1.resident_bin, out_4.resident_bin);
        assert_eq!(out_1.asm_listing, out_4.asm_listing);
        assert_eq!(out_1.overlays.len(), out_4.overlays.len());
        assert!(out_1.overlays.len() >= 5);
        for (o1, o4) in out_1.overlays.iter().zip(out_4.overlays.iter()) {
            assert_eq!(o1.state_name, o4.state_name);
            assert_eq!(o1.origin, o4.origin);
            assert_eq!(o1.bin, o4.bin);
            assert_eq!(o1.asm_listing, o4.asm_listing);
            assert_eq!(o1.symbols, o4.symbols);
        }
    }

    #[test]
    fn issue731_multi_space_pruned_state_emits_smc_table_in_primary_blob() {
        // Reproduce #731: a `#[dispatch(patchable)]` machine has a multi-space overlay
        // slot (`spaces: [MainRam, HighRam]`) so spill probing initially creates two blobs
        // for each state (with the secondary blob owning `Game_smc_tbl_sN`), then prunes
        // the empty secondary blob when the state fits in MainRam. The final primary blob
        // must NOT reuse the cached table-less probe blob and must emit `Game_smc_tbl_sN`.
        let src = r#"
target pc88sr : z80 {
    space MainRam     @ 0x0100..0x7FFF;
    space HighMainRam @ 0x8000..0xBFFF;
    stack MainStack   @ 0xDE00..0xDFFF;
    on_swap(ops: &const [LoadOp]) => my_swap(ops);
}

static mut LAST_OPS: u8 = 0u8;

fn my_swap(ops: &const [LoadOp]) {
    LAST_OPS = ops.len() as u8;
}

#[dispatch(patchable)]
machine Game {
    #[swap_boundary(MainRam, HighMainRam)]
    state StateA { a: u8 };
    #[swap_boundary(MainRam, HighMainRam)]
    state StateB { b: u8 };

    transitions {
        StateA -> StateB;
        StateB -> StateA;
    }

    on StateA {
        fn step(&mut self, x: u8) -> u8 {
            let v: u8 = x +% self.a;
            goto StateB { b: v };
            v
        }
        fn render(&mut self, x: u8) -> u8 {
            x ^ self.a
        }
        fn aux(&mut self, x: u8) -> u8 {
            x +% 3u8
        }
    }
    on StateB {
        fn step(&mut self, x: u8) -> u8 {
            let v: u8 = x +% self.b;
            goto StateA { a: v };
            v
        }
        fn render(&mut self, x: u8) -> u8 {
            x ^ self.b
        }
        fn aux(&mut self, x: u8) -> u8 {
            x +% 5u8
        }
    }
}

pub fn main() -> u8 {
    let mut g: Game = Game::new();
    let v1: u8 = g.step(1u8) +% g.render(2u8) +% g.aux(3u8);
    let v2: u8 = g.step(v1) +% g.render(v1) +% g.aux(v1);
    g.step(v2)
}
"#;
        let program = aun_front::compile_str(0, src).expect("front compile should succeed");
        let mut opts = CompileOptions::release();
        opts.code_origin = 0x0100;
        opts.ram_base = 0xC000;
        let out = compile_z80_with_options(&program, &[], opts).expect(
            "issue #731: pruned multi-space state must emit its SMC table and link cleanly",
        );
        assert!(
            out.overlays
                .iter()
                .any(|o| o.symbols.keys().any(|k| k.starts_with("Game_smc_tbl_s"))),
            "expected at least one overlay blob to define a Game_smc_tbl_s* table"
        );
    }
}
