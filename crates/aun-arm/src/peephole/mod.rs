//! Typed LIR ARM32 Thumb-2 peephole optimizer (#267, #275, #281).
//!
//! **IR-First Policy (see `AGENTS.md`)**: Keep backend peepholes strictly local to Thumb-2
//! encoding cleanups and DSP fusions. Put target-independent CFG/loop/range/algebraic
//! optimizations in `aun-ir`, not here.

pub(crate) mod cfg_blocks;
pub(crate) mod cfg_cleanup;
pub(crate) mod const_cse;
pub(crate) mod dsp;
pub(crate) mod dual_mul;
pub(crate) mod frame_opt;
pub(crate) mod local;
pub(crate) mod loop_frame;
pub(crate) mod loop_opt;
pub(crate) mod narrow;
pub(crate) mod post;
pub(crate) mod sat_it;
pub(crate) mod tbb;

#[cfg(test)]
mod cfg_cleanup_tests;
#[cfg(test)]
mod dsp_tests;
#[cfg(test)]
mod loop_opt_tests;
#[cfg(test)]
mod mod_tests;
#[cfg(test)]
mod post_tests;

/// Per-function ARM Thumb-2 peephole pipeline (parallelized across `// fn ` chunks).
pub(crate) fn peephole_arm(asm: &str) -> String {
    post::run_peephole_arm_parallel(asm, peephole_arm_chunk)
}

fn peephole_arm_chunk(asm: &str) -> String {
    let (tagged, inline_asm_blocks) = crate::codegen::inline_asm::snapshot_inline_asm_blocks(asm);
    let pass2 = local::run_pass1_and_pass2(&tagged);
    let sat_ooo = sat_it::collapse_sat_clamps_stage(&pass2);
    let merged = cfg_blocks::merge_single_pred_blocks(&sat_ooo);
    let sat2 = sat_it::if_convert_clamps_and_sat(&merged);
    let cse = frame_opt::cse_frame_loads(&sat2);
    let dead_cleaned = frame_opt::eliminate_dead_frame_stores_cfg(&cse);
    let phi_folded = local::fold_in_place_phi_add_sub(&dead_cleaned);
    let rot = local::rotate_countdown_loops_arm(&phi_folded);
    let rot2 = cfg_blocks::rotate_countup_loops_arm(&rot);
    let post_inc = local::fold_post_inc_and_subs_bne(&rot2);
    let dsp_out = dsp::fuse_cortex_m33_dsp(&post_inc);
    let threaded = cfg_blocks::thread_trampolines_and_invert_fallthrough(&dsp_out);
    let sat3 = sat_it::if_convert_clamps_and_sat(&threaded);
    let final_dsp = if sat3 != threaded {
        dsp::fuse_cortex_m33_dsp(&sat3)
    } else {
        sat3
    };
    let post_out = post::post_dsp_cleanups(&final_dsp);
    let scheduled = post::schedule_and_post_cleanup(&post_out);
    let looped = loop_opt::optimize_arm_loops(&scheduled);
    crate::codegen::inline_asm::strip_and_verify_inline_asm_blocks(&looped, &inline_asm_blocks)
}
