//! Per-blob Z80 overlay compilation and HSM depth-wave partitioning.
//!
//! Sibling states at the same HSM ancestor depth never share ancestor/descendant
//! symbol or address-span dependencies, so they can be compiled, peephole-optimized,
//! outlined, and assembled in parallel across worker threads while preserving
//! bit-for-bit deterministic output in canonical blob index order.

use std::collections::{BTreeMap, HashMap, HashSet};

use aun_ir::{IrFunction, IrProgram};

use crate::{
    CompileOptions, ExternalAsm, analysis, asm, codegen, jumptable, lir, outliner, overlay,
    peephole, superopt, uchiguri,
};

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

/// Compiles, optimizes, outlines, and assembles a single overlay blob at `origin`.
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
    let raw_ovl = codegen::emit_overlay_blob_z80_lir(
        env.program,
        env.analysis,
        env.layout,
        env.opts.clone(),
        plan,
        blob,
        origin,
        visible_syms,
    )?;
    let ovl_opt_asm = peephole::optimize_lir_full_with_goal(
        raw_ovl,
        env.fn_private_ranges,
        env.fn_sb_ranges,
        env.no_bc_fns,
        Some(env.remat_info),
        env.program.opt_goal == aun_ir::OptGoal::Size,
    );
    let ovl_protected =
        overlay_protected_smc_syms(env.program, blob.machine_id, blob.state_id, &ovl_opt_asm);
    let ovl_opt_asm =
        peephole::collapse_smc_forwarding_stubs(ovl_opt_asm, env.program, &ovl_protected);
    let ovl_opt_asm =
        peephole::fold_identical_isr_clones(ovl_opt_asm, env.program, env.layout, &ovl_protected);
    let (mut ovl_lir_items, mut ovl_lir_annots) = superopt::emission_parts(ovl_opt_asm);
    let jtbl_prefix = format!("__aun_jt_ovl{}_", blob.blob_id);
    let reuse_dispatch = visible_syms.contains_key("__aun_jtbl_dispatch");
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
    let ovl_aliased_items = if ovl_fn_aliases.is_empty() {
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

    let mut ovl_input = asm::AssemblyInput::new();
    ovl_input.push_items(&ovl_aliased_items);
    let mut external_text = String::new();
    codegen::append_overlay_naked_asms(&mut external_text, env.program, plan, blob);
    codegen::append_overlay_external_asms(&mut external_text, blob, env.external_asms);
    ovl_input.push_external_text(&external_text);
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

/// Partitions `0..plan.blobs.len()` into HSM ancestor-depth waves.
///
/// Each wave contains groups of blob indices keyed by `(machine_id, state_id)` in
/// canonical order. Distinct groups within a wave belong to different states at the
/// same HSM depth, so they have no ancestor/descendant dependencies and can compile
/// in parallel; segments within a single multi-space state group run sequentially in
/// ascending `bi` order so sibling segments observe earlier segment symbols.
pub(crate) fn partition_overlay_waves(
    program: &IrProgram,
    plan: &overlay::OverlayPlan,
) -> Vec<Vec<Vec<usize>>> {
    type StateGroup = ((u32, u8), Vec<usize>);
    let mut by_depth: BTreeMap<usize, Vec<StateGroup>> = BTreeMap::new();
    for (bi, blob) in plan.blobs.iter().enumerate() {
        let depth = program.machines[blob.machine_id as usize]
            .ancestors(blob.state_id)
            .len();
        let state_key = (blob.machine_id, blob.state_id);
        let groups = by_depth.entry(depth).or_default();
        if let Some((_, indices)) = groups.iter_mut().find(|(k, _)| *k == state_key) {
            indices.push(bi);
        } else {
            groups.push((state_key, vec![bi]));
        }
    }
    by_depth
        .into_values()
        .map(|groups| groups.into_iter().map(|(_, indices)| indices).collect())
        .collect()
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
}
