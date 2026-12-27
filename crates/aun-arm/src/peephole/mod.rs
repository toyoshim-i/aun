//! Typed LIR ARM32 Thumb-2 peephole optimizer (#267, #275, #281).
//!
//! **IR-First Policy (see `AGENTS.md`)**: Keep backend peepholes strictly local to Thumb-2
//! encoding cleanups and DSP fusions. Put target-independent CFG/loop/range/algebraic
//! optimizations in `aun-ir`, not here.

pub(crate) mod cfg_blocks;
pub(crate) mod cfg_cleanup;
pub(crate) mod cfg_liveness;
pub(crate) mod const_cse;
pub(crate) mod dsp;
pub(crate) mod dual_mul;
pub(crate) mod frame_opt;
pub(crate) mod local;
pub(crate) mod loop_frame;
pub(crate) mod loop_hoist;
pub(crate) mod loop_opt;
pub(crate) mod narrow;
pub(crate) mod post;
pub(crate) mod sat_it;
pub(crate) mod tbb;

#[cfg(test)]
mod cfg_cleanup_tests;
#[cfg(test)]
mod cfg_tests;
#[cfg(test)]
mod dsp_tests;
#[cfg(test)]
mod loop_opt_tests;
#[cfg(test)]
mod mod_tests;
#[cfg(test)]
mod post_tests;

/// Per-function ARM Thumb-2 peephole pipeline (parallelized across `// fn ` chunks,
/// parsed once into typed [`crate::lir::ArmInst`] and rendered once at the end).
pub(crate) fn peephole_arm(asm: &str) -> String {
    post::run_peephole_arm_parallel(asm, peephole_arm_chunk)
}

fn peephole_arm_chunk(asm: &str) -> String {
    let (tagged, inline_asm_blocks) = crate::codegen::inline_asm::snapshot_inline_asm_blocks(asm);
    let mut insts = crate::lir::parse_stream(&tagged);

    // 1. Local & saturating/IT clamp passes
    local::pass1_local_store_reload_and_mov_lir(&mut insts);
    local::pass2_const_cse_ext_and_shift_fusion_lir(&mut insts);
    sat_it::collapse_sat_clamps_lir(&mut insts);
    cfg_blocks::merge_single_pred_blocks_lir(&mut insts);
    sat_it::if_convert_clamps_and_sat_lir(&mut insts);

    // 2. Frame-load CSE, CFG dead-store elimination, loop rotation, and post-inc folding
    frame_opt::cse_frame_loads_lir(&mut insts);
    frame_opt::eliminate_dead_frame_stores_cfg_lir(&mut insts);
    local::fold_in_place_phi_add_sub_lir(&mut insts);
    local::rotate_countdown_loops_arm_lir(&mut insts);
    cfg_blocks::rotate_countup_loops_arm_lir(&mut insts);
    local::fold_post_inc_and_subs_bne_lir(&mut insts);

    // 3. Cortex-M33 DSP fusions & branch trampoline threading
    dsp::fuse_cortex_m33_dsp_lir(&mut insts);
    cfg_blocks::thread_trampolines_and_invert_fallthrough_lir(&mut insts);
    let before_sat3 = insts.clone();
    sat_it::if_convert_clamps_and_sat_lir(&mut insts);
    if insts != before_sat3 {
        dsp::fuse_cortex_m33_dsp_lir(&mut insts);
    }

    // 4. Post-DSP cleanups, CFG liveness, loop hoisting, constant CSE, and TBB lowering
    post::post_dsp_cleanups_lir(&mut insts);

    // 5. Cortex-M33 latency scheduler, dual-mul fusion, post-schedule cleanups & narrowing
    post::schedule_and_post_cleanup_lir(&mut insts);

    // 6. Post-schedule loop & constant bias optimizations
    loop_opt::optimize_arm_loops_lir(&mut insts);

    let rendered = crate::lir::render_stream(&insts, tagged.ends_with('\n'));
    crate::codegen::inline_asm::strip_and_verify_inline_asm_blocks(&rendered, &inline_asm_blocks)
}
