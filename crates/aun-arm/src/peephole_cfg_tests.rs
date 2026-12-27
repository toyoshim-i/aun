use super::*;

#[test]
fn issue502_remats_spill_interleaved_with_another_spill_pair() {
    let asm = "\
// fn osc_fast [ret: none] [r9_vals: 344..408]
osc_fast:
    mov r6, r2
osc_fast__bb1:
    lsr r3, r6, #17
    sub r12, r11, r8
    str r12, [r9, #392]
    lsl r12, r8, #1
    str r3, [r9, #348]
    add r3, r10, r10, lsl #2
    sub r3, r12, r3
    ldr r12, [r9, #348]
    smlawb r3, r2, r12, r3
    ldr r1, [r9, #392]
    smlawb r0, r3, r12, r1
    strh r0, [r5, #0]
    add r5, r5, #2
    cmp r5, r4
    blo osc_fast__bb1
    bx lr
";
    let out = run_cfg_post_opts(asm);
    assert!(
        !out.contains("#348"),
        "issue #502: expected [r9, #348] spill removed:\n{out}"
    );
    assert!(
        !out.contains("#392"),
        "issue #502: expected [r9, #392] spill removed:\n{out}"
    );
    assert!(out.contains("    lsr r12, r6, #17\n"), "{out}");
}

#[test]
fn issue502_collapses_it_block_add_with_carry_to_adds_adc() {
    let asm = "\
// fn osc_fast [ret: none] [r9_vals: 344..408]
osc_fast:
    mov r6, r2
osc_fast__bb1:
    lsr r3, r6, #17
    smlawb r0, r3, r12, r10
    ssat r0, #16, r0
    strh r0, [r5, #0]
    ldr r1, [r9, #360]
    add r8, r6, r1
    cmp r8, r6
    ite lo
    movlo r3, #1
    movhs r3, #0
    ldr r1, [r9, #356]
    add r2, r7, r1
    add r7, r2, r3
    mov r6, r8
    add r5, r5, #2
    ldr r1, [r9, #368]
    cmp r5, r1
    blo osc_fast__bb1
    bx lr
";
    let out = run_cfg_post_opts(asm);
    assert!(
        out.contains("    ldr r1, [r9, #360]\n    adds r6, r6, r1\n    ldr r1, [r9, #356]\n    adc r7, r7, r1\n    add r5, r5, #2\n"),
        "issue #502: expected adds + ldr + adc:\n{out}"
    );
    assert!(!out.contains("ite lo"), "{out}");
}

#[test]
fn issue386_folds_adds_mov_post_inc_strh_and_shifted_add() {
    let asm = "\
// fn osc_fast [r9_vals: 0..0]
osc_fast:
    sub r2, r7, #1
    lsl r8, r2, #1
    add r2, r4, r8
    ldrsh r3, [r2, #0]
    strh r3, [r5, #0]
    adds r8, r6, r10
    adc r7, r7, r11
    mov r6, r8
    add r5, r5, #2
    bx lr
";
    let out = run_cfg_post_opts(asm);
    assert!(
        out.contains("    add r2, r4, r2, lsl #1\n") && !out.contains("lsl r8, r2, #1"),
        "issue #386 item 3: expected shifted add:\n{out}"
    );
    assert!(
        out.contains("    strh r3, [r5], #2\n") && !out.contains("add r5, r5, #2"),
        "issue #386 item 2: expected post-inc strh:\n{out}"
    );
    assert!(
        out.contains("    adds r6, r6, r10\n    adc r7, r7, r11\n") && !out.contains("mov r6, r8"),
        "issue #386 item 1: expected adds r6 + adc without mov r6, r8:\n{out}"
    );
}

#[test]
fn issue387_hoists_svf_a1_to_r10_and_forwards_mov_into_smull() {
    let asm = "\
// fn render_voice_svf [r9_vals: 300..380]
render_voice_svf:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
    movs r7, #0
__bb4:
    ldr r1, [r9, #336]
    cmp r7, r1
    bhs __bb3
__bb5:
    ldrsh r3, [r7, #0]
    rsb r11, r5, r3, lsl #8
    ldr r0, [r9, #348]
    smull r12, r0, r0, r4
    smlal r12, r0, r6, r11
    lsr r12, r12, #28
    orr r8, r12, r0, lsl #4
    mov r0, r6
    ldr r2, [r9, #356]
    smull r12, r0, r0, r4
    add r7, r7, #2
    b __bb4
__bb3:
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
    let out = run_cfg_post_opts(asm);
    assert!(
        out.contains("    ldr r10, [r9, #336]\n") || out.contains("    ldr r10, [r9, #348]\n"),
        "issue #387: expected loop-invariant [r9] hoisted into unused r10:\n{out}"
    );
    assert!(
        out.contains("    smull r12, r0, r6, r4\n") && !out.contains("mov r0, r6"),
        "issue #387: expected mov r0, r6 forwarded into smull:\n{out}"
    );
}

#[test]
fn issue388_dce_dead_add_r8_when_r8_used_earlier_and_promotes_filt_to_r1() {
    let asm = "\
// fn render_voice_mix [r9_vals: 300..360]
render_voice_mix:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
__bb15:
    ldrsh r3, [r6, r5, lsl #1]
    smulwb r2, r7, r3
    str r3, [r9, #328]
    ssat r3, #16, r2
    ldr r8, [r4, #0]
    ldr r0, [r9, #340]
    ldr r2, [r9, #328]
    add r3, r3, r8
    add r3, r3, r2
    add r8, r4, #256
    ldr r11, [r4, #256]
    add r3, r11, r3
    str r3, [r4, #256]
    b __bb15
";
    let out = run_cfg_post_opts(asm);
    assert!(
        !out.contains("add r8, r4, #256"),
        "issue #388: dead add r8 should be DCE'd via CFG liveness:\n{out}"
    );
    assert!(
        !out.contains("[r9, #328]"),
        "issue #388: filt [r9, #328] should promote into free scratch r1:\n{out}"
    );
}

#[test]
fn issue389_caches_repeated_r9_loads_in_bb() {
    let asm = "\
// fn reverb_bb11 [r9_vals: 240..340]
reverb_bb11:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
    ldr r3, [r9, #256]
    ldr r4, [r3, #0]
    ldr r12, [r9, #256]
    ldr r5, [r12, #4]
    ldr r1, [r9, #256]
    ldr r6, [r1, #8]
    add r0, r4, r5
    add r0, r0, r6
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
    let out = run_cfg_post_opts(asm);
    assert_eq!(
        out.matches("[r9, #256]").count(),
        1,
        "issue #389: triple [r9, #256] reload should cache to 1 load:\n{out}"
    );
}

#[test]
fn issue391_and_392_demotes_short_r10_hoists_svf_a1_and_rotates_r9_bound_loop() {
    let asm = "\
// fn render_voice_svf [r9_vals: 300..380]
render_voice_svf:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
    movs r7, #0
__bb4:
    ldr r1, [r9, #340]
    cmp r7, r1
    bhs __bb3
__bb5:
    ldrsh r3, [r7, #0]
    rsb r11, r5, r3, lsl #8
    ldr r0, [r9, #352]
    smull r12, r0, r0, r4
    smlal r12, r0, r6, r11
    lsr r12, r12, #28
    orr r8, r12, r0, lsl #4
__bb12:
    add r10, r5, r11
    rsb r8, r5, r10, lsl #1
    ssat r5, #31, r8
__bb17:
    ssat r3, #16, r10, asr #8
    strh r3, [r7], #2
    b __bb4
__bb3:
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
    let out = run_cfg_post_opts(asm);
    assert!(
        out.contains("    ldr r10, [r9, #352]\n") && out.contains("    smull r12, r0, r10, r4\n"),
        "issue #391: expected v2 demoted and svf_a1 hoisted into freed r10:\n{out}"
    );
    assert!(
        out.contains("    blo __bb4\n") && !out.contains("    b __bb4\n"),
        "issue #392: expected bottom-tested loop rotation (cmp + blo __bb4):\n{out}"
    );
}

#[test]
fn issue398_render_voice_mix_mov_forwarding_and_copy_chain() {
    let asm = "\
// fn render_voice_mix [ret: none] [r9_vals: 300..360]
render_voice_mix:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
__bb15:
    ldr r1, [r9, #352]
    ldrsh r3, [r1, r5, lsl #1]
    mov r0, r11
    smulwb r2, r0, r3
    mov r1, r3
    ssat r3, #16, r2
    ldr r6, [r4, #0]
    mov r0, r8
    mov r2, r1
    smlawb r12, r0, r2, r6
    str r12, [r4, #0]
    ldr r1, [r4, #128]
    mov r0, r10
    smlawb r2, r0, r2, r1
    str r2, [r4, #128]
    ldr r1, [r4, #256]
    add r3, r1, r3
    str r3, [r4, #256]
    add r5, r5, #1
    add r4, r4, #4
    mov r1, r7
    cmp r5, r1
    blo __bb15
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
    let out = run_cfg_post_opts(asm);
    assert!(
        out.contains("    smulwb r2, r11, r3\n")
            && out.contains("    smlawb r12, r8, r0, r12\n")
            && out.contains("    smlawb r2, r10, r0, r1\n")
            && out.contains("    cmp r5, r7\n")
            && !out.contains("mov r0, r11")
            && !out.contains("mov r0, r8")
            && !out.contains("mov r0, r10")
            && !out.contains("mov r1, r7")
            && !out.contains("mov r2, r1"),
        "issue #398: expected mov forwarding into smulwb/smlawb/cmp and copy-chain elimination:\n{out}"
    );
}

#[test]
fn issue399_rematerialize_lsr_across_r9_spill_and_adds_ldr_adc() {
    let asm = "\
// fn render_osc_16bit_fast [ret: none] [r9_vals: 340..368]
render_osc_16bit_fast:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
__bb2:
    lsr r3, r6, #17
    sub r2, r7, #1
    add r2, r4, r2, lsl #1
    ldrsh r12, [r2, #0]
    ldrsh r10, [r2, #2]
    ldrsh r11, [r2, #4]
    ldrsh r8, [r2, #6]
    sub r1, r11, r12
    lsl r2, r12, #1
    str r3, [r9, #344]
    add r3, r10, r10, lsl #2
    sub r3, r2, r3
    add r3, r3, r11, lsl #2
    sub r3, r3, r8
    sub r8, r8, r12
    sub r11, r10, r11
    add r2, r11, r11, lsl #1
    add r8, r8, r2
    lsl r2, r8, #1
    ldr r12, [r9, #344]
    smlawb r3, r2, r12, r3
    lsl r3, r3, #1
    smlawb r3, r3, r12, r1
    smlawb r0, r3, r12, r10
    ssat r3, #16, r0
    strh r3, [r5, #0]
    ldr r1, [r9, #356]
    adds r8, r6, r1
    ldr r1, [r9, #352]
    adc r7, r7, r1
    mov r6, r8
    add r5, r5, #2
    ldr r1, [r9, #364]
    cmp r5, r1
    blo __bb2
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
    let out = run_cfg_post_opts(asm);
    assert!(
        out.contains("    lsr r12, r6, #17\n")
            && !out.contains("str r3, [r9, #344]")
            && !out.contains("ldr r12, [r9, #344]")
            && !out.contains("lsr r3, r6, #17"),
        "issue #399: expected lsr r3, r6, #17 rematerialized as lsr r12, r6, #17 without [r9, #344] spill:\n{out}"
    );
    assert!(
        (out.contains("    adds r6, r6, r1\n") || out.contains("    adds r6, r6, r0\n"))
            && !out.contains("mov r6, r8"),
        "issue #399 bonus: expected adds+ldr+adc+mov folded to adds r6, r6, r0/r1:\n{out}"
    );
}

#[test]
fn issue503_rotates_register_bound_loop_and_forwards_address_movs() {
    let asm = "\
// fn mix [r9_vals: 300..380]
mix:
    push {r4, r5, r6, r7, lr}
    movs r5, #0
    ldr r6, [r9, #340]
    ldr r7, [r9, #344]
__bb14:
    cmp r5, r7
    bhs __bb3
__bb15:
    mov r1, r6
    ldrsh r3, [r1, r5, lsl #1]
    mov r2, r4
    str r3, [r2, #0]
    add r5, r5, #1
    b __bb14
__bb3:
    movs r1, #0
    movs r2, #0
    pop {r4, r5, r6, r7, pc}
";
    let out = run_cfg_post_opts(asm);
    assert!(
        out.contains("    ldrsh r3, [r6, r5, lsl #1]\n")
            && out.contains("    str r3, [r4, #0]\n")
            && !out.contains("mov r1, r6")
            && !out.contains("mov r2, r4"),
        "#503: expected address movs forwarded into ldrsh/str:\n{out}"
    );
    assert!(
        out.contains("    blo __bb14\n") && !out.contains("    b __bb14\n"),
        "#503: expected the cmp/bhs-headed loop to be bottom-tested:\n{out}"
    );
}

#[test]
fn issue503_forwards_mov_into_register_alu_operands() {
    let asm = "\
// fn mix [r9_vals: 300..380]
mix:
    push {r4, r5, lr}
__bb2:
    ldr r12, [r4, #256]
    mov r3, r2
    add r3, r12, r3
    str r3, [r4, #256]
    mov r1, r5
    sub r0, r12, r1, lsl #2
    str r0, [r4, #0]
    movs r1, #0
    movs r2, #0
    movs r3, #0
    pop {r4, r5, pc}
";
    let out = run_cfg_post_opts(asm);
    assert!(
        out.contains("    add r3, r12, r2\n") && !out.contains("mov r3, r2"),
        "#503: expected `mov r3, r2` forwarded into the add:\n{out}"
    );
    assert!(
        out.contains("    sub r0, r12, r5, lsl #2\n") && !out.contains("mov r1, r5"),
        "#503: expected `mov r1, r5` forwarded into the shifted operand:\n{out}"
    );
}
#[test]
fn issue519_hoist_wet_mix_after_rotation() {
    let asm = "// fn mix [r9_vals: 400..440]
mix:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
    cmp r6, r10
    bhs done
loop19:
    ldr r1, [r9, #416]
    ldrsh r3, [r1, r6, lsl #1]
    smulwb r0, r5, r3
    ssat r2, #16, r0
    ldr r7, [r4, #0]
    smlawb r12, r11, r3, r7
    str r12, [r4, #0]
    ldr r8, [r4, #128]
    ldr r0, [r9, #420]
    smlawb r12, r0, r3, r8
    str r12, [r4, #128]
    ldr r8, [r4, #256]
    add r2, r8, r2
    str r2, [r4, #256]
    ldr r8, [r4, #384]
    ldr r0, [r9, #428]
    smlawb r3, r0, r3, r8
    str r3, [r4, #384]
    add r6, r6, #1
    add r4, r4, #4
    cmp r6, r10
    blo loop19
done:
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
    let out = run_cfg_post_opts(asm);
    let (pre, body) = out.split_once("loop19:").unwrap();
    assert_eq!(pre.matches("[r9,").count(), 3, "{out}");
    assert!(!body.contains("[r9,"), "{out}");
    let leaf = asm.replace(", lr}", "}").replace(", pc}", "}\n    bx lr");
    assert!(!run_cfg_post_opts(&leaf).contains("r14"));
    let call = asm.replace("loop19:\n", "loop19:\n    bl callback\n");
    assert!(!run_cfg_post_opts(&call).contains("r14"));
}

#[test]
fn issue612_folds_fm_phase_carry_across_str_mov_into_adds_adc_shifted() {
    let asm = "// fn osc_fm_r16 [ret: none] [r9_vals: 500..540]
osc_fm_r16:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
osc_fm_r16__bb59:
    mov r8, r4
    str r8, [r9, #520]
    mov r10, r5
    str r10, [r9, #524]
    ldr r1, [r9, #500]
    ldrsh r3, [r1, r7, lsl #1]
    lsl r11, r3, #29
    add r2, r10, r11
    str r2, [r9, #528]
    mov r12, r8
    cmp r2, r11
    ite lo
    movlo r11, #1
    movhs r11, #0
    sub r12, r12, r6
    asr r3, r3, #3
    add r3, r12, r3
    add r5, r3, r11
    cmp r5, #0
    bge osc_fm_r16__bb68
osc_fm_r16__bb68:
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
    let out = run_cfg_post_opts(asm);
    assert!(
        out.contains("    adds r2, r10, r11\n")
            && out.contains("    adc r5, r12, r3, asr #3\n")
            && !out.contains("ite lo"),
        "issue #612: expected adds + adc shifted without ite lo:\n{out}"
    );
    // Soundness 1: intervening flag-clobbering instruction (`movs`) must block folding.
    let clobber = asm.replace("    mov r12, r8\n", "    movs r0, #0\n    mov r12, r8\n");
    let out_clob = run_cfg_post_opts(&clobber);
    assert!(
        out_clob.contains("ite lo") && !out_clob.contains("adds r2, r10, r11"),
        "issue #612 soundness: intervening movs must block adds/adc fold:\n{out_clob}"
    );
    // Soundness 2: live-out carry temp `r11` must block folding.
    let live_rc = asm.replace("    cmp r5, #0\n", "    add r4, r5, r11\n    cmp r5, #0\n");
    let out_live = run_cfg_post_opts(&live_rc);
    assert!(
        out_live.contains("ite lo") && !out_live.contains("adds r2, r10, r11"),
        "issue #612 soundness: live carry temp r11 must block adds/adc fold:\n{out_live}"
    );
}

#[test]
fn issue613_retains_svf_operands_across_adjacent_smull_smlal_pairs() {
    let asm = "// fn render_voice_svf [ret: none] [r9_vals: 200..292]
render_voice_svf:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
render_voice_svf__bb39:
    mov r3, r4
    str r3, [r9, #240]
    mov r11, r5
    ldrsh r2, [r10, #0]
    lsl r2, r2, #8
    str r2, [r9, #272]
    sub r12, r2, r11
    str r12, [r9, #216]
    mov r1, r3
    mov r3, r12
    smull r12, r0, r7, r1
    smlal r12, r0, r6, r3
    lsr r12, r12, #28
    orr r3, r12, r0, lsl #4
    str r3, [r9, #276]
    ldr r1, [r9, #240]
    ldr r3, [r9, #216]
    smull r12, r0, r6, r1
    smlal r12, r0, r8, r3
    lsr r12, r12, #28
    orr r5, r12, r0, lsl #4
    ldr r0, [r9, #276]
    ldr r1, [r9, #240]
    rsb r4, r1, r0, lsl #1
    ssat r4, #31, r4
render_voice_svf__bb46:
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
    let out = crate::peephole::post::post_dsp_cleanups(asm);
    assert!(
        !out.contains("[r9, #240]") && !out.contains("[r9, #216]"),
        "issue #613: expected [r9, #240] and [r9, #216] spills/reloads eliminated:\n{out}"
    );
    assert_eq!(out.matches("smull ").count(), 2, "{out}");
    assert_eq!(out.matches("smlal ").count(), 2, "{out}");

    // Soundness: if `r9` address escapes dynamically (e.g. `add r2, r9, r10`), non-r9 stores must
    // invalidate cached [r9, #off] entries rather than forwarding stale values.
    let escaped = asm.replace(
        "    mov r3, r12\n",
        "    add r2, r9, r10\n    str r7, [r2, #0]\n    mov r3, r12\n",
    );
    let out_esc = crate::peephole::post::post_dsp_cleanups(&escaped);
    assert!(
        out_esc.contains("ldr r3, [r9, #216]"),
        "issue #613 soundness: escaped r9 must preserve reload of [r9, #216]:\n{out_esc}"
    );
}

#[test]
fn issue615_promotes_cubic_interp_addend_to_free_r0_and_forwards_smlawb() {
    let asm = "// fn osc_run16 [ret: none] [r9_vals: 440..500]
osc_run16:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
osc_run16__bb2:
    sub r2, r6, #1
    add r2, r5, r2, lsl #1
    ldrsh r11, [r2, #0]
    ldrsh r12, [r2, #2]
    ldrsh r3, [r2, #4]
    ldrsh r10, [r2, #6]
    sub r2, r3, r11
    str r2, [r9, #472]
    lsl r2, r11, #1
    str r11, [r9, #456]
    add r11, r12, r12, lsl #2
    sub r11, r2, r11
    add r2, r11, r3, lsl #2
    sub r11, r2, r10
    ldr r1, [r9, #456]
    sub r10, r10, r1
    sub r3, r12, r3
    add r3, r3, r3, lsl #1
    add r10, r10, r3
    lsl r3, r10, #1
    lsr r2, r7, #17
    smlawb r3, r3, r2, r11
    lsl r3, r3, #1
    ldr r1, [r9, #472]
    smlawb r3, r3, r2, r1
    smlawb r0, r3, r2, r12
    ssat r3, #16, r0
    strh r3, [r4], #2
    adds r7, r7, r8
    adc r6, r6, r5
    cmp r4, r7
    blo osc_run16__bb2
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
    let out = crate::peephole::post::post_dsp_cleanups(asm);
    assert!(
        out.contains("    sub r0, r3, r11\n")
            && out.contains("    smlawb r3, r3, r2, r0\n")
            && !out.contains("[r9,"),
        "issue #615: expected sub r0, r3, r11 + smlawb r3, r3, r2, r0 with zero [r9,] spills:\n{out}"
    );

    // Soundness 1: if `r0` is live across the interval and returned (`[ret: r0]`),
    // it must NOT be clobbered by promoting `[r9, #472]` into `r0`.
    let live_r0 = asm.replace("[ret: none]", "[ret: r0]").replace(
        "    smlawb r0, r3, r2, r12\n    ssat r3, #16, r0\n",
        "    smlawb r1, r3, r2, r12\n    ssat r3, #16, r1\n",
    );
    let out_live = crate::peephole::post::post_dsp_cleanups(&live_r0);
    assert!(
        out_live.contains("[r9, #472]") && !out_live.contains("sub r0, r3, r11"),
        "issue #615 soundness: live-out r0 must not be clobbered:\n{out_live}"
    );
}

#[test]
fn issue635_remat_extends_src_liveness_blocking_scratch_promotion_clobber() {
    // Exact back-edge pattern from `render_voice_mix` (#635):
    // Pair 1 (`[r9, #220]`): `add r3, r12, #1` rematerialized at `ldr r0, [r9, #220]`,
    // extending `r12` (loop counter `n`) live across Pair 2 (`[r9, #216]`).
    // Pass 2 must recompute liveness after remat so Pair 2 cannot pick `r12` and clobber `n`.
    let asm = "// fn render_voice_mix [ret: none] [r9_vals: 149..246]
__mix:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
__mix__bb40:
    movs r12, #0
    ldr r1, [r9, #176]
    cmp r12, r1
    bhs __mix__bb3
__mix__bb34:
    ldr r1, [r9, #212]
    ldrsh r3, [r1, r12, lsl #1]
    str r3, [r4, #0]
    add r3, r12, #1
    ldr r1, [r9, #204]
    add r2, r11, r1
    ldr r1, [r9, #196]
    str r3, [r9, #220]
    add r3, r5, r1
    ldr r1, [r9, #200]
    str r2, [r9, #216]
    add r2, r8, r1
    add r0, r10, r7
    str r0, [r9, #168]
    mov r5, r3
    mov r8, r2
    ldr r0, [r9, #168]
    mov r10, r0
    ldr r0, [r9, #216]
    mov r11, r0
    ldr r0, [r9, #220]
    mov r12, r0
    add r4, r4, #4
    ldr r1, [r9, #176]
    cmp r12, r1
    blo __mix__bb34
__mix__bb3:
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
    let out = run_cfg_post_opts(asm);
    assert!(
        !out.contains("mov r12, r2")
            && !out.contains("add r12, r11, r1")
            && !out.contains("mov r0, r12"),
        "issue #635: r12 (loop counter n) must NOT be clobbered before `add r0, r12, #1`:\n{out}"
    );
    // And verify r12 is still incremented cleanly from its original value.
    assert!(
        out.contains("add r0, r12, #1")
            || out.contains("add r3, r12, #1")
            || out.contains("add r12, r12, #1"),
        "issue #635: expected loop counter r12 increment preserved:\n{out}"
    );
}

#[test]
fn issue716_hoist_loop_r9_loads_widens_leaf_push_pop_to_use_r11() {
    let asm = "\
render_voice_svf:
    push {r4, r5, r6, r7, r8, r10, lr}
    mov r7, r0
render_voice_svf__hp:
    ldrsh r8, [r7, #0]
    add r12, r8, r4
    ldr r2, [r9, #184]
    smlawb r10, r2, r12, r5
    add r2, r10, r6
    ldr r0, [r9, #188]
    smlawb r3, r0, r4, r6
    add r0, r3, r2
    strh r0, [r7, #0]
    add r7, r7, #2
    ldr r1, [r9, #196]
    cmp r7, r1
    add r1, r1, #1
    blo render_voice_svf__hp
    add r0, r4, r5
    add r0, r0, r6
    add r0, r0, r8
    add r0, r0, r10
    pop {r4, r5, r6, r7, r8, r10, pc}
";
    let out = run_cfg_post_opts(asm);
    assert!(
        out.contains("push {r4, r5, r6, r7, r8, r10, r11, lr}")
            && out.contains("pop {r4, r5, r6, r7, r8, r10, r11, pc}"),
        "issue #716: unused callee-saved r11 should be added to leaf push/pop:\n{out}"
    );
    assert!(
        out.contains("ldr r11, [r9, #"),
        "issue #716: a loop-invariant [r9] load should be hoisted into r11:\n{out}"
    );
    let lp_start = out.find("render_voice_svf__hp:").unwrap();
    let lp_body = &out[lp_start..];
    let reloads_in_loop = lp_body.matches("[r9, #").count();
    assert!(
        reloads_in_loop <= 1,
        "issue #716: expected at least 2 of 3 [r9] reloads hoisted (r11 + r14), got {reloads_in_loop}:\n{out}"
    );
}

#[test]
fn issue715_cse_frame_loads_across_it_cond_branch_and_distinct_r9_stores() {
    let asm = "\
osc_fm_w:
    push {r4, r5, r11, lr}
    add r5, r9, #16
    ldr r3, [r9, #400]
    add r11, r4, r3
    sub r2, r4, r3
    cmp r4, r3
    it lt
    movlt r2, r4
    cmp r4, #0
    it ge
    movge r11, r2
    cmp r11, #0
    blt osc_fm_w__out
    ldr r1, [r9, #400]
    cmp r11, r1
    bge osc_fm_w__out
    ldrsh r3, [r2, #0]
    str r3, [r9, #384]
    ldrsh r3, [r2, #2]
    ldr r0, [r9, #384]
    str r3, [r9, #440]
    ldrsh r3, [r2, #4]
    ldrsh r2, [r2, #6]
    ldr r1, [r9, #440]
    ldr r4, [r9, #384]
    sub r1, r0, r1
    sub r2, r2, r0
    sub r4, r3, r4
osc_fm_w__out:
    pop {r4, r5, r11, pc}
";
    let out = crate::peephole::frame_opt::cse_frame_loads(asm);
    assert_eq!(
        out.matches("[r9, #400]").count(),
        1,
        "issue #715: second ldr r1, [r9, #400] after IT/blt should reuse r3:\n{out}"
    );
    assert_eq!(
        out.matches("ldr r4, [r9, #384]").count(),
        0,
        "issue #715: duplicate ldr r4, [r9, #384] after str [r9, #440] should reuse r0:\n{out}"
    );
}

#[test]
fn issue723_cse_frame_loads_across_fallthrough_only_bb_label_and_post_schedule() {
    let asm = "\
// fn osc_fm_w [r9_vals: 0..480]
osc_fm_w:
    push {r4, lr}
    ldr r3, [r9, #400]
    cmp r0, #0
    blt osc_fm_w__bb20
osc_fm_w__bb17:
    ldr r1, [r9, #400]
    add r0, r1, r3
    b osc_fm_w__bb21
osc_fm_w__bb20:
    mov r3, #0
osc_fm_w__bb21:
    ldr r2, [r9, #400]
    add r0, r0, r2
    pop {r4, pc}
";
    let out = crate::peephole::frame_opt::cse_frame_loads(asm);
    assert!(
        out.contains("mov r1, r3"),
        "issue #723: fallthrough-only __bb17 must preserve [r9, #400] cache in r3:\n{out}"
    );
    assert!(
        out.contains("ldr r2, [r9, #400]"),
        "issue #723: branch-referenced merge __bb21 must still reload [r9, #400]:\n{out}"
    );

    // Post-schedule cleanup: a hoisted reload of [r9, #384] while r0 still holds it becomes mov.
    let sched_asm = "\
// fn osc_fm_w_sched [r9_vals: 0..480]
osc_fm_w_sched:
    ldrsh r3, [r2, #0]
    str r3, [r9, #384]
    ldrsh r3, [r2, #2]
    ldr r0, [r9, #384]
    str r3, [r9, #440]
    ldrsh r3, [r2, #4]
    ldrsh r2, [r2, #6]
    ldr r1, [r9, #440]
    ldr r4, [r9, #384]
    sub r1, r0, r1
    sub r2, r2, r0
    ldr r0, [r9, #440]
    sub r4, r3, r4
    bx lr
";
    let post = crate::peephole::post::schedule_and_post_cleanup(sched_asm);
    assert!(
        !post.contains("ldr r4, [r9, #384]"),
        "issue #723: post-schedule CSE must turn duplicate ldr r4, [r9, #384] into mov r4, r0:\n{post}"
    );
    assert!(
        post.contains("mov r4, r0"),
        "issue #723: expected mov r4, r0 after post-schedule CSE:\n{post}"
    );
}

#[test]
fn issue727_fuses_interleaved_smulwb_add_into_smlawb_and_guards_soundness() {
    let asm = "\
// fn render_voice_mix_ramp [r9_vals: 0..64]
render_voice_mix_ramp:
    ldr r2, [r4, #128]
    add r6, r6, r1
    asr r10, r6, #5
    smulwb r12, r10, r3
    asr r10, r7, #5
    add r2, r2, r12
    str r2, [r4, #128]
    bx lr
";
    let out = crate::peephole::post::fuse_interleaved_smul_add(asm);
    assert!(
        out.contains("smlawb r2, r10, r3, r2\n    asr r10, r7, #5\n"),
        "issue #727: expected smlawb placed at smulwb site before asr r10, r7, #5:\n{out}"
    );
    assert!(
        !out.contains("smulwb"),
        "issue #727: smulwb should be eliminated:\n{out}"
    );

    // Soundness: if intervening instruction both clobbers rn (r10) AND reads rd (r2), MUST NOT fuse!
    let unsafe_asm = "\
// fn unsafe_interleave [r9_vals: 0..0]
unsafe_interleave:
    smulwb r12, r10, r3
    add r10, r2, #1
    add r2, r2, r12
    bx lr
";
    let out_unsafe = crate::peephole::post::fuse_interleaved_smul_add(unsafe_asm);
    assert!(
        out_unsafe.contains("smulwb r12, r10, r3"),
        "issue #727 soundness: must NOT fuse when intervening insn reads rd and writes rn:\n{out_unsafe}"
    );
}

#[test]
fn issue725_narrows_dead_flag_low_reg_ops_and_assembles_16bit_thumb() {
    let asm = "\
// fn hot_loop [r9_vals: 0..0]
hot_loop:
    lsl r3, r5, #1
    add r7, r0, r3
    cmp r6, #25
    bcs hot_loop__end
    add r5, r5, #5
    ldr r2, [r4, #0]
    strh r2, [r7, #0]
    add r4, r4, #4
    cmp r6, #25
    bcc hot_loop
hot_loop__end:
    bx lr
";
    let narrowed = crate::peephole::narrow::narrow_dead_flag_thumb_ops(asm);
    assert!(
        narrowed.contains("lsls r3, r5, #1")
            && narrowed.contains("adds r7, r0, r3")
            && narrowed.contains("adds r5, r5, #5")
            && narrowed.contains("adds r4, r4, #4"),
        "issue #725: expected dead-flag low-reg ALU/shift ops narrowed:\n{narrowed}"
    );

    // Every single one of those 11 instructions should assemble to 16-bit Thumb (22 bytes total)!
    let assembled = crate::asm::assemble_arm(&narrowed, 0x1000_0000, 0x1000_FFFF, None, None)
        .expect("assemble narrowed Thumb-16");
    assert_eq!(
        assembled.bin.len(),
        22,
        "issue #725: all 11 instructions should encode as 16-bit Thumb (22 B), got {} B",
        assembled.bin.len()
    );

    // Soundness: MUST NOT narrow `add` between `cmp` and `bcs`, or inside an `it` block!
    let live_flags = "\
// fn live_flags [r9_vals: 0..0]
live_flags:
    cmp r0, r1
    add r2, r3, #1
    bcs live_flags__done
    cmp r0, #0
    it ge
    addge r2, r2, #1
live_flags__done:
    bx lr
";
    let out_live = crate::peephole::narrow::narrow_dead_flag_thumb_ops(live_flags);
    assert!(
        out_live.contains("add r2, r3, #1") && !out_live.contains("adds r2, r3, #1"),
        "issue #725 soundness: must NOT narrow add while flags are live:\n{out_live}"
    );
    assert!(
        out_live.contains("addge r2, r2, #1"),
        "issue #725 soundness: must NOT narrow inside IT block:\n{out_live}"
    );
}

#[test]
fn parallel_peephole_arm_matches_single_threaded_output() {
    let asm = "\
// fn f1 [r9_vals: 0..64]
f1:
    push {r4, lr}
    ldr r0, [r9, #0]
    add r1, r0, #4
    lsl r2, r1, #1
    str r2, [r9, #4]
    pop {r4, pc}
// fn f2 [r9_vals: 0..64]
f2:
    push {r4, lr}
    ldr r3, [r9, #8]
    smulwb r12, r3, r1
    add r0, r0, r12
    str r0, [r9, #12]
    pop {r4, pc}
// fn f3 [r9_vals: 0..64]
f3:
    push {r4, lr}
    ldr r1, [r9, #16]
    ldrsh r3, [r1, r2, lsl #1]
    add r4, r4, lr
    add r0, r3, r4
    pop {r4, pc}
";
    aun_ir::parallel::set_jobs(1);
    let out_1 = crate::peephole::peephole_arm(asm);
    aun_ir::parallel::set_jobs(4);
    let out_4 = crate::peephole::peephole_arm(asm);
    aun_ir::parallel::set_jobs(0);
    assert_eq!(out_1, out_4);
}

#[test]
fn issue735_fuses_smulwb_and_2op_add_across_loop_backedge_for_r12() {
    let asm = "\
render_voice_mix_ramp:
    push {r4, r5, r6, r7, lr}
__bb11:
    asr r10, r6, #5
    smulwb r12, r10, r3
    asr r10, r7, #5
    add r2, r12
    smulwb r10, r10, r3
    str r2, [r4, #128]
    subs r5, r5, #1
    bne __bb11
    pop {r4, r5, r6, r7, pc}
";
    let out = crate::peephole::post::fuse_interleaved_smul_add(asm);
    assert!(
        out.contains("smlawb r2, r10, r3, r2") && !out.contains("smulwb r12"),
        "issue #735: expected smulwb r12 + 2-op add r2, r12 to fuse into smlawb across loop backedge:\n{out}"
    );
}

#[test]
fn liveness_tracks_all_four_predicated_slots_in_itttt_block() {
    // Inside `itttt eq`, the 4th predicated instruction `moveq r4, #1` does NOT unconditionally
    // kill `r4`: the prior `mov r4, #7` must stay live across the IT block and must NOT be DCE'd.
    let asm = "\
// fn itttt_live [ret: r0] [r9_vals: 0..0]
itttt_live:
    mov r4, #7
    cmp r0, #0
    itttt eq
    addeq r1, r1, #1
    addeq r2, r2, #1
    addeq r3, r3, #1
    moveq r4, #1
    mov r0, r4
    bx lr
";
    let lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let (_live_in, live_out) = crate::peephole_cfg::compute_fn_liveness(&lines, 0, lines.len());
    // Line 2 (`mov r4, #7`) defines r4; line 8 (`moveq r4, #1`, 4th IT slot) must NOT kill r4,
    // so r4 must still be live right after line 2.
    assert_ne!(
        live_out[2] & crate::peephole_cfg::reg_mask("r4"),
        0,
        "4th slot of `itttt eq` is predicated and must keep r4 live across the IT block"
    );
    let out = crate::peephole_cfg::run_cfg_post_opts(asm);
    assert!(
        out.contains("mov r4, #7"),
        "4th slot of `itttt eq` is predicated and must not cause DCE of `mov r4, #7`:\n{out}"
    );
}
