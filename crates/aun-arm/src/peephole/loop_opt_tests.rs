//! Unit tests for typed LIR ARM loop & frame register-pressure passes (#755, #769, #781, #940).

use crate::lir::{parse_stream, render_stream};
use crate::peephole::loop_frame::fold_in_place_sat_temp_lir;
use crate::peephole::loop_opt::optimize_arm_loops;

#[test]
fn issue755_folds_mov_before_adc_across_smlawb() {
    let asm = "\
// fn foo [ret: r0]
foo:
    adds r6, r6, r8
    lsl r3, r3, #1
    smlawb r3, r3, r12, r1
    mov r1, r0
    smlawb r10, r3, r12, r11
    adc r5, r5, r1
    ssat r3, #16, r10
    bx lr
";
    let out = optimize_arm_loops(asm);
    assert!(
        out.contains("    smlawb r10, r3, r12, r11\n    adc r5, r5, r0\n")
            && !out.contains("mov r1, r0"),
        "expected mov r1, r0 folded into adc r5, r5, r0:\n{out}"
    );
}

#[test]
fn issue755_hoists_const_index_bias_into_preheader() {
    let asm = "\
render:
    push {r4, r5, r6, r7, lr}
    movw r4, #:lower16:PCM
    movt r4, #:upper16:PCM
    .balign 4
render__bb2:
    subs r2, r5, #1
    add r2, r4, r2, lsl #1
    ldrsh r12, [r2, #0]
    ldrsh r3, [r2, #4]
    add r5, r5, #1
    cmp r5, r7
    blo render__bb2
    pop {r4, r5, r6, r7, pc}
";
    let out = optimize_arm_loops(asm);
    assert!(
        out.contains(
            "    sub r4, r4, #2\n    .balign 4\nrender__bb2:\n    add r2, r4, r5, lsl #1\n"
        ) && !out.contains("subs r2, r5, #1"),
        "expected hoisted sub r4, r4, #2 and simplified add:\n{out}"
    );
}

#[test]
fn issue769_folds_rsb_ssat_in_place_and_frees_r2_for_svf_k_hoist() {
    let asm = "\
__svf_hpf:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
__svf_hpf__bb0:
    cmp r7, r1
    bhs __svf_hpf__bb4
__svf_hpf__bb39:
    ldrsh r3, [r7, #0]
    smull r12, r0, r11, r4
    lsl r8, r3, #8
    sub r10, r8, r5
    smlal r12, r0, r6, r10
    lsr r12, r12, #28
    orr r3, r12, r0, lsl #4
    smull r12, r0, r6, r4
    rsb r2, r4, r3, lsl #1
    smlal r12, r0, r14, r10
    ssat r4, #31, r2
    lsr r12, r12, #28
    orr r10, r12, r0, lsl #4
    ldr r0, [r9, #356]
    add r10, r5, r10
    smull r12, r0, r0, r3
    lsr r12, r12, #28
    orr r0, r12, r0, lsl #4
    sub r8, r8, r0
    sub r8, r8, r10
    ssat r8, #16, r8, asr #8
    strh r8, [r7], #2
    rsb r5, r5, r10, lsl #1
    ssat r5, #31, r5
    cmp r7, r1
    blo __svf_hpf__bb39
__svf_hpf__bb4:
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
    let mut insts = parse_stream(asm);
    fold_in_place_sat_temp_lir(&mut insts);
    let folded = render_stream(&insts, true);
    assert!(
        folded.contains("rsb r4, r4, r3, lsl #1")
            && folded.contains("ssat r4, #31, r4")
            && !folded.contains("r2"),
        "issue #769: expected rsb/ssat folded in place into r4 freeing r2:\n{folded}"
    );

    let full = crate::peephole_cfg::run_cfg_post_opts(asm);
    let loop_body = full
        .split("__svf_hpf__bb39:")
        .nth(1)
        .expect("bb39")
        .split("__svf_hpf__bb4:")
        .next()
        .unwrap();
    assert!(
        !loop_body.contains("[r9, #356]"),
        "issue #769: svf_k ([r9, #356]) must be hoisted out of bb39 into r2:\n{full}"
    );
}

#[test]
fn issue781_hoists_two_of_three_deltas_into_r12_and_r1() {
    let asm = "\
// fn render_voice_mix_ramp [ret: none] [r9_vals: 600..624]
__core__render_voice_mix_ramp_87:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
__core__render_voice_mix_ramp_87__bb14:
    cmp r5, r0
    bhs __core__render_voice_mix_ramp_87__bb17
    ldr r14, [r9, #604]
__core__render_voice_mix_ramp_87__bb15:
__core__render_voice_mix_ramp_87__bb16:
    ldr r1, [r9, #608]
    ldrsh r3, [r5, #0]
    ldr r2, [r4, #0]
    adds r6, r6, r1
    asr r11, r6, #5
    smlawb r2, r11, r3, r2
    add r8, r8, r14
    str r2, [r4, #0]
    ldr r1, [r9, #612]
    ldr r2, [r4, #128]
    adds r7, r7, r1
    asr r11, r7, #5
    smlawb r2, r11, r3, r2
    asr r11, r8, #5
    str r2, [r4, #128]
    ldr r2, [r4, #256]
    adds r5, r5, #2
    smlawb r2, r11, r3, r2
    str r2, [r4, #256]
    ldr r1, [r9, #616]
    ldr r2, [r4, #384]
    add r10, r10, r1
    asr r11, r10, #5
    smlawb r3, r11, r3, r2
    str r3, [r4, #384]
    adds r4, r4, #4
    cmp r5, r0
    blo __core__render_voice_mix_ramp_87__bb15
__core__render_voice_mix_ramp_87__bb17:
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
    let full = crate::peephole_cfg::run_cfg_post_opts(asm);
    let loop_body = full
        .split("__core__render_voice_mix_ramp_87__bb16:")
        .nth(1)
        .expect("bb16")
        .split("__core__render_voice_mix_ramp_87__bb17:")
        .next()
        .unwrap();
    let r9_reloads = loop_body.matches("[r9, #").count();
    assert_eq!(
        r9_reloads, 1,
        "issue #781: expected 3 [r9] reloads reduced to 1 using r12 and r1:\n{full}"
    );
    crate::asm::assemble_arm(&full, 0x1000_0000, 0x2008_1000, None, None)
        .expect("issue #781 rewritten loop must assemble cleanly");
}

#[test]
fn issue940_invariant_ptr_param_avoids_frame_spill_and_reload() {
    let asm = "\
// fn fds_loop [ret: none] [r9_vals: 1280..1360]
__fds_loop_0:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
    mov r4, r0
    add r0, r4, #16
    str r0, [r9, #1308]
    str r4, [r9, #1320]
    movs r11, #0
__fds_loop_0__bb1:
    ldr r1, [r9, #1320]
    ldr r3, [r1, r11, lsl #2]
    ldr r2, [r9, #1308]
    ldr r5, [r2, #4]
    adds r3, r3, r5
    str r3, [r4, #0]
    adds r11, r11, #1
    cmp r11, #4
    blo __fds_loop_0__bb1
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
    let opt = crate::peephole_cfg::run_cfg_post_opts(asm);
    let cleaned = crate::peephole_dsp::eliminate_dead_frame_stores_cfg(&opt);
    assert!(
        cleaned.contains("ldr r3, [r4, r11, lsl #2]"),
        "#940: expected direct [r4, r11, lsl #2] load:\n{cleaned}"
    );
    assert!(
        cleaned.contains(", [r4, #20]"),
        "#940: expected direct [r4, #20] load (16 + 4):\n{cleaned}"
    );
    assert!(
        !cleaned.contains("[r9, #1320]") && !cleaned.contains("[r9, #1308]"),
        "#940: dead entry spills [r9, #1320] and [r9, #1308] should be eliminated:\n{cleaned}"
    );
}
