//! Core ARM32 Thumb-2 peephole unit tests (#281–#345).

use super::peephole_arm;

#[test]
fn issue281_cse_movw_movt_and_strip_redundant_uxtb_uxth_and_fuse_lsl_orr() {
    let asm = "\
    movw r1, #0xFFFE\n\
    movt r1, #0x0003\n\
    and r10, r10, r1\n\
    add r11, r10, #2\n\
    movw r1, #0xFFFE\n\
    movt r1, #0x0003\n\
    and r11, r11, r1\n\
    ldrb r0, [r5, r2]\n\
    uxtb r0, r0\n\
    uxth r0, r0\n\
    ldrb r1, [r5, r3]\n\
    lsl r1, r1, #8\n\
    orr r1, r0, r1\n\
    uxth r1, r1\n";
    let opt = peephole_arm(asm);
    assert_eq!(opt.matches("movw r1, #0xFFFE").count(), 1, "opt:\n{opt}");
    assert!(!opt.contains("uxtb"), "opt:\n{opt}");
    assert!(!opt.contains("uxth"), "opt:\n{opt}");
    assert!(opt.contains("orr r1, r0, r1, lsl #8"), "opt:\n{opt}");
}

#[test]
fn issue282_if_converts_range_clamp_to_branchless_it() {
    let asm = "\
    cmp r4, #1\n\
    bge __bb10\n\
__bb9:\n\
    movs r0, #1\n\
    mov r4, r0\n\
    b __bb13\n\
__bb10:\n\
    cmp r4, #123\n\
    ble __bb12\n\
__bb11:\n\
    movs r0, #123\n\
    mov r4, r0\n\
    b __bb13\n\
__bb12:\n\
__bb13:\n";
    let opt = peephole_arm(asm);
    assert!(opt.contains("it lt\n    movlt r4, #1"), "opt:\n{opt}");
    assert!(opt.contains("it gt\n    movgt r4, #123"), "opt:\n{opt}");
    assert!(!opt.contains("bge "), "opt:\n{opt}");
    assert!(!opt.contains("ble "), "opt:\n{opt}");
    assert!(!opt.contains("b __bb13"), "opt:\n{opt}");
}

#[test]
fn issue292_strips_redundant_sxt_after_ldrsh_ldrsb_and_collapses_ssat_usat() {
    let asm = "\
    ldrsh r0, [r5, r2, lsl #1]\n\
    sxth r0, r0\n\
    ldrsb r1, [r5, r3]\n\
    sxtb r1, r1\n\
    movw r1, #0x8000\n\
    movt r1, #0xFFFF\n\
    cmp r4, r1\n\
    bge __bb2\n\
__bb1:\n\
    movw r0, #0x8000\n\
    movt r0, #0xFFFF\n\
    mov r4, r0\n\
    b __bb5\n\
__bb2:\n\
    movw r1, #0x7FFF\n\
    cmp r4, r1\n\
    ble __bb4\n\
__bb3:\n\
    movw r0, #0x7FFF\n\
    mov r4, r0\n\
    b __bb5\n\
__bb4:\n\
__bb5:\n\
    cmp r6, #0\n\
    bge __bb7\n\
__bb6:\n\
    movs r0, #0\n\
    mov r6, r0\n\
    b __bb10\n\
__bb7:\n\
    cmp r6, #255\n\
    ble __bb9\n\
__bb8:\n\
    movs r0, #255\n\
    mov r6, r0\n\
    b __bb10\n\
__bb9:\n\
__bb10:\n";
    let opt = peephole_arm(asm);
    assert!(!opt.contains("sxth"), "opt:\n{opt}");
    assert!(!opt.contains("sxtb"), "opt:\n{opt}");
    assert!(opt.contains("ssat r4, #16, r4"), "opt:\n{opt}");
    assert!(opt.contains("usat r6, #8, r6"), "opt:\n{opt}");
}

#[test]
fn issue291_folds_post_increment_and_subs_bne() {
    let asm = "\
__lp:\n\
    ldr r0, [r4, #0]\n\
    add r4, r4, #4\n\
    str r0, [r5, #0]\n\
    add r5, r5, #4\n\
    sub r3, r6, #1\n\
    mov r6, r3\n\
    cmp r6, #0\n\
    bne __lp\n";
    let opt = peephole_arm(asm);
    assert!(opt.contains("ldr r0, [r4], #4"), "opt:\n{opt}");
    assert!(opt.contains("str r0, [r5], #4"), "opt:\n{opt}");
    assert!(opt.contains("subs r6, r6, #1\n    bne __lp"), "opt:\n{opt}");
    assert!(!opt.contains("cmp r6, #0"), "opt:\n{opt}");
}

#[test]
fn issue296_out_of_order_ssat31_and_store_to_reload_across_movs() {
    let asm = "\
    cmp r5, #3221225472\n\
    bge __bb6\n\
    b __bb5\n\
__bb6:\n\
    movw r1, #0xFFFF\n\
    movt r1, #0x3FFF\n\
    cmp r5, r1\n\
    ble __bb9\n\
    b __bb7\n\
__bb5:\n\
    movw r0, #0x0000\n\
    movt r0, #0xC000\n\
    mov r5, r0\n\
    b __bb9\n\
__bb7:\n\
    movw r0, #0xFFFF\n\
    movt r0, #0x3FFF\n\
    mov r5, r0\n\
    b __bb9\n\
__bb9:\n\
    strb r0, [r9, #210]\n\
    mov r5, r8\n\
    mov r4, r3\n\
    mov r7, r2\n\
    ldrb r0, [r9, #210]\n\
    mov r6, r0\n";
    let opt = peephole_arm(asm);
    assert!(opt.contains("ssat r5, #31, r5"), "opt:\n{opt}");
    assert!(!opt.contains("bge __bb6"), "opt:\n{opt}");
    assert!(!opt.contains("ldrb r0, [r9, #210]"), "opt:\n{opt}");
}

#[test]
fn issue297_eliminates_dead_r9_store_folds_in_place_phi_add_and_inlined_ssat16() {
    let asm = "\
// fn sdm_loop\n\
__bb13:\n\
    add r2, r7, #1\n\
    add r0, r6, #1\n\
    str r0, [r9, #228]\n\
    mov r5, r8\n\
    mov r4, r3\n\
    mov r7, r2\n\
    mov r6, r0\n\
    b __bb5\n\
__clamp:\n\
    movw r1, #0x8000\n\
    movt r1, #0xFFFF\n\
    cmp r4, r1\n\
    bge __c2\n\
__c1:\n\
    movw r3, #0x8000\n\
    mov r5, r3\n\
    b __c5\n\
__c2:\n\
    movw r1, #0x7FFF\n\
    cmp r4, r1\n\
    ble __c4\n\
__c3:\n\
    movw r3, #0x7FFF\n\
    mov r5, r3\n\
    b __c5\n\
__c4:\n\
    uxth r5, r4\n\
__c5:\n";
    let opt = peephole_arm(asm);
    assert!(!opt.contains("str r0, [r9, #228]"), "opt:\n{opt}");
    assert!(opt.contains("add r7, r7, #1"), "opt:\n{opt}");
    assert!(opt.contains("add r6, r6, #1"), "opt:\n{opt}");
    assert!(!opt.contains("mov r7, r2"), "opt:\n{opt}");
    assert!(!opt.contains("mov r6, r0"), "opt:\n{opt}");
    assert!(opt.contains("ssat r5, #16, r4"), "opt:\n{opt}");
}

#[test]
fn issue302_ssat31_across_spill_reload_and_core1_bb9_mov_ping_pong() {
    let asm = "\
__f__bb5:\n\
    ldr r0, [r9, #340]\n\
    rsb r3, r4, r0, lsl #1\n\
    str r3, [r9, #340]\n\
    cmp r3, #3221225472\n\
    bge __f__bb9\n\
__f__bb8:\n\
    movw r0, #0x0000\n\
    movt r0, #0xC000\n\
    mov r4, r0\n\
    b __f__bb12\n\
__f__bb9:\n\
    ldr r3, [r9, #340]\n\
    movw r1, #0xFFFF\n\
    movt r1, #0x3FFF\n\
    cmp r3, r1\n\
    ble __f__bb11\n\
__f__bb10:\n\
    movw r0, #0xFFFF\n\
    movt r0, #0x3FFF\n\
    mov r4, r0\n\
    b __f__bb12\n\
__f__bb11:\n\
    ldr r3, [r9, #340]\n\
    mov r4, r3\n\
__f__bb12:\n\
    uxth r0, r4\n\
    lsr r3, r0, #13\n\
    uxth r0, r3\n\
    mov r3, r0\n\
    uxtb r0, r3\n\
    add r3, r0, #1\n\
    ldr r1, [r9, #484]\n\
    uxtb r0, r3\n\
    ldrb r3, [r1, r0]\n\
    uxth r0, r4\n\
    pop {r4, pc}\n";
    let opt = peephole_arm(asm);
    assert!(
        opt.contains("ssat r4, #31, r3") || opt.contains("ssat r4, #31, r4"),
        "issue #302: expected ssat #31 collapse across str/ldr reload:\n{opt}"
    );
    assert!(
        !opt.contains("mov r0, r3\n    mov r3, r0"),
        "issue #302: expected zero mov ping-pong:\n{opt}"
    );
    assert!(
        (opt.contains("add r3, r3, #1")
            || opt.contains("lsr r0, r0, #13")
            || opt.contains("lsrs r0, r0, #13"))
            && opt.contains("ldrb r3, [r1, r3]")
            && !opt.contains("mov r0, r3")
            && !opt.contains("mov r3, r0"),
        "issue #302: expected dead mov forwarding in bb9:\n{opt}"
    );
}

#[test]
fn issue305_cse_same_bb_frame_loads_and_drop_dead_store() {
    let asm = "\
// fn render_voice_mix
__mix__bb12:\n\
    ldr r1, [r9, #376]\n\
    ldr r2, [r1, r4, lsl #2]\n\
    smlawb r3, r12, r5, r2\n\
    ldr r1, [r9, #376]\n\
    str r3, [r1, r4, lsl #2]\n\
    ldr r1, [r9, #380]\n\
    ldr r3, [r1, r4, lsl #2]\n\
    ldr r0, [r9, #356]\n\
    smlawb r3, r0, r5, r3\n\
    ldr r1, [r9, #380]\n\
    str r3, [r1, r4, lsl #2]\n\
    pop {r4, r5, pc}\n";
    let opt = peephole_arm(asm);
    assert_eq!(
        opt.matches("ldr r1, [r9, #376]").count(),
        1,
        "issue #305: redundant ldr r1, [r9, #376] should be elided:\n{opt}"
    );
    assert_eq!(
        opt.matches("ldr r1, [r9, #380]").count(),
        1,
        "issue #305: redundant ldr r1, [r9, #380] should be elided:\n{opt}"
    );
}

#[test]
fn issues328_330_331_dead_priv_ssa_store_and_dsp_fusions() {
    let asm = "\
// fn reverb_step [r9_vals: 180..400]
__reverb_step_0__bb0:\n\
    str r1, [r9, #12]\n\
    bl __helper_1\n\
    lsl r3, r0, #1\n\
    sub r10, r3, r4\n\
    asr r3, r10, #8\n\
    str r3, [r9, #360]\n\
    mov r0, r3\n\
    ssat r0, #16, r0\n\
    smulwb r1, r12, r5\n\
    add r3, r4, r1\n\
__reverb_step_0__bb1:\n\
    mov r0, r3\n\
    pop {r4, r5, pc}\n";
    let opt = peephole_arm(asm);
    assert!(
        opt.contains("str r1, [r9, #12]"),
        "callee overflow arg store outside [r9_vals] must be preserved:\n{opt}"
    );
    assert!(
        !opt.contains("str r3, [r9, #360]"),
        "issues #330/#331: dead private SSA store inside [r9_vals] should be dropped:\n{opt}"
    );
    assert!(
        opt.contains("rsb r10, r4, r0, lsl #1"),
        "issue #330: expected lsl+sub -> rsb fusion:\n{opt}"
    );
    assert!(
        opt.contains("ssat r0, #16, r10, asr #8"),
        "issues #330/#331: expected asr+mov+ssat -> ssat ..., asr #8 fusion:\n{opt}"
    );
    assert!(
        opt.contains("smlawb r3, r12, r5, r4"),
        "issue #328: expected smulwb+add -> smlawb fusion before internal __bb label:\n{opt}"
    );
}

#[test]
fn issues335_to_339_cfg_dse_coalesce_retarget_and_spin_loop() {
    let asm = "\
// fn svf_and_mix [r9_vals: 180..400]
__svf_and_mix_0__bb5:\n\
    ldr r3, [r9, #360]\n\
    smulwb r0, r12, r5\n\
    mov r1, r0\n\
    add r3, r3, r1\n\
    str r3, [r2, #0]\n\
    ldr r0, [r9, #356]\n\
    uxth r3, r6\n\
    mov r6, r3\n\
    ubfx r3, r4, #0, #15\n\
    mov r7, r3\n\
    b __svf_and_mix_0__bb17\n\
__svf_and_mix_0__bb17:\n\
    asr r3, r10, #8\n\
    str r3, [r9, #360]\n\
    mov r0, r3\n\
    ssat r0, #16, r0\n\
    mov r3, r0\n\
    strh r3, [r8, #0]\n\
    pop {r4, r5, r6, r7, pc}\n\
// fn catmull_bb45 [r9_vals: 180..320]
__catmull_bb45_1__bb45:\n\
    ldrsh r0, [r12, #2]\n\
    str r0, [r9, #192]\n\
    str r3, [r9, #184]\n\
    ldrsh r3, [r12, #6]\n\
    ldr r0, [r9, #192]\n\
    str r0, [r9, #184]\n\
    str r3, [r9, #192]\n\
__catmull_bb45_1__bb43:\n\
    ldr r3, [r9, #184]\n\
    ldr r12, [r9, #192]\n\
    add r0, r3, r12\n\
    pop {pc}\n\
// fn spin_poll [r9_vals: 0..0]
__spin_poll_2__bb5:\n\
    ldr r3, [r4, #0]\n\
    tst r3, #256\n\
    beq __spin_poll_2__bb4\n\
    b __spin_poll_2__bb5\n\
__spin_poll_2__bb6:\n\
    movs r0, #1\n\
    pop {pc}\n\
__spin_poll_2__bb4:\n\
    movs r0, #0\n\
    pop {pc}\n";
    let opt = peephole_arm(asm);
    assert!(
        opt.contains("smlawb r3, r12, r5, r3"),
        "issue #335: expected smulwb+mov+add -> smlawb:\n{opt}"
    );
    assert!(
        !opt.contains("str r3, [r9, #360]")
            && (opt.contains("ssat r0, #16, r10, asr #8")
                || opt.contains("ssat r3, #16, r10, asr #8")),
        "issue #336: expected CFG DSE of reused [r9, #360] + ssat ..., asr #8:\n{opt}"
    );
    assert!(
        !opt.contains("[r9, #184]") && !opt.contains("[r9, #192]"),
        "issue #337/#723: expected all #184/#192 frame spills & reloads eliminated:\n{opt}"
    );
    assert!(
        opt.contains("uxth r6, r6") && opt.contains("ubfx r7, r4, #0, #15"),
        "issue #338: expected direct destination retargeting for uxth/ubfx:\n{opt}"
    );
    assert!(
        opt.contains("bne __spin_poll_2__bb5"),
        "issue #339: expected inverted self-loop bne __spin_poll_2__bb5:\n{opt}"
    );
}

#[test]
fn issues344_345_it_clamp_after_cfg_dse_and_smull_smlal_mov_forwarding() {
    let asm = "\
// fn sdm_and_svf [r9_vals: 180..240]
__sdm_and_svf_0__bb14:\n\
    cmp r6, #1\n\
    bge __sdm_and_svf_0__bb16\n\
__sdm_and_svf_0__bb15:\n\
    movs r0, #1\n\
    str r0, [r9, #200]\n\
    mov r6, r0\n\
__sdm_and_svf_0__bb16:\n\
    cmp r6, #124\n\
    ble __sdm_and_svf_0__bb19\n\
__sdm_and_svf_0__bb17:\n\
    movs r0, #124\n\
    str r0, [r9, #204]\n\
    mov r6, r0\n\
__sdm_and_svf_0__bb19:\n\
    ldr r0, [r9, #364]\n\
    mov r1, r4\n\
    mov r2, r7\n\
    smull r12, r0, r0, r1\n\
    smlal r12, r0, r2, r3\n\
    pop {r4, r6, r7, pc}\n";
    let opt = peephole_arm(asm);
    assert!(
        opt.contains("it lt\n    movlt r6, #1") && opt.contains("it gt\n    movgt r6, #124"),
        "issue #344: expected IT if-conversion of clamp arms after CFG DSE:\n{opt}"
    );
    assert!(
        opt.contains("smull r12, r0, r0, r4")
            && opt.contains("smlal r12, r0, r7, r3")
            && !opt.contains("mov r1, r4")
            && !opt.contains("mov r2, r7"),
        "issue #345: expected mov forwarding directly into smull/smlal:\n{opt}"
    );
}

#[test]
fn issue1039_predicated_write_ends_constant_tracking() {
    let asm = "\
// fn f [ret: none]
f:
    movw r0, #0x8001
    movt r0, #0xFFFF
    cmp r7, r0
    ite lt
    movlt r0, r2
    movge r0, r7
    str r0, [r5, #0]
    movw r1, #0x8001
    movt r1, #0xFFFF
    str r1, [r5, #4]
    bx lr
";
    let mut insts = crate::lir::parse_stream(asm);
    super::const_cse::cse_movw_movt_after_cfg(&mut insts);
    let out = crate::lir::render_stream(&insts, true);
    assert_eq!(out.matches("movt r1, #0xFFFF").count(), 1, "{out}");
}
