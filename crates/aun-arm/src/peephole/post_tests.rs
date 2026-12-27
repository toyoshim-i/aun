use super::post::*;

#[test]
fn issue502_reg_dead_after_looks_through_ite() {
    use crate::lir::{ArmReg, parse_stream};
    let asm = "\
    smulwb r2, r2, r12
    add r3, r2, r3
    cmp r8, r6
    ite lo
    movlo r3, #1
    movhs r3, #0
    add r2, r7, r1
";
    let l = parse_stream(asm);
    assert!(super::dsp::is_reg_dead_after_lir(
        &l,
        1,
        ArmReg(2),
        Some(ArmReg(3))
    ));
    assert!(super::dsp::is_reg_dead_after_lir(
        &l,
        2,
        ArmReg(3),
        Some(ArmReg(9))
    )); // both ite arms write r3
    let asm2 = "\
    add r3, r2, r3
    ite lo
    movlo r3, r2
    movhs r3, #0
    add r2, r7, r1
";
    let l2 = parse_stream(asm2);
    assert!(!super::dsp::is_reg_dead_after_lir(
        &l2,
        0,
        ArmReg(2),
        Some(ArmReg(3))
    )); // predicated read
}

#[test]
fn issue370_folds_mov_before_strh_and_issue371_folds_orr_to_mov() {
    let asm = "\
sdm_tick:
    usat r6, #7, r3, asr #16
    mov r3, r6
    strh r3, [r4, #4]
    ldrsh r3, [r6, #0]
    orr r3, r12, r0, lsl #4
    mov r7, r3
    ldr r3, [r9, #8]
    rsb r7, r4, r7, lsl #1
    bx lr
";
    let out = fold_mov_before_store_and_alu(asm);
    assert!(
        out.contains("    usat r6, #7, r3, asr #16\n    strh r6, [r4, #4]\n"),
        "issue #370: expected mov r3, r6 folded into strh r6, [r4, #4]:\n{out}"
    );
    assert!(
        out.contains("    orr r7, r12, r0, lsl #4\n    ldr r3, [r9, #8]\n"),
        "issue #371: expected orr r3 + mov r7, r3 folded into orr r7:\n{out}"
    );
}

#[test]
fn fold_mov_before_store_and_alu_protects_all_four_it_block_slots() {
    let asm = "\
it_guard:
    cmp r0, #0
    itttt eq
    addeq r5, r5, #1
    moveq r3, r6
    strheq r3, [r4, #4]
    addeq r1, r1, #1
    mov r0, r5
    bx lr
";
    let out = fold_mov_before_store_and_alu(asm);
    assert!(
        out.contains("    moveq r3, r6\n    strheq r3, [r4, #4]\n"),
        "2nd and 3rd instructions inside an `itttt` block must never be folded or deleted:\n{out}"
    );
}

#[test]
fn issue370_folds_interleaved_phi_add_and_mov_before_branch() {
    let asm = "\
// fn sdm_loop [r9_vals: 0..0]
sdm_loop:
__bb37:
    add r3, r8, #10
    add r2, r10, #5
    mov r6, r7
    mov r7, r12
    mov r8, r3
    add r4, r4, #20
    mov r10, r2
    b __bb12
";
    let out = crate::peephole::peephole_arm(asm);
    assert!(
        out.contains("    add r8, r8, #10\n") && out.contains("    add r10, r10, #5\n"),
        "issue #370: expected interleaved phi add+mov folded in place:\n{out}"
    );
    assert!(
        !out.contains("mov r8, r3") && !out.contains("mov r10, r2"),
        "issue #370: redundant phi movs should be eliminated:\n{out}"
    );
}

#[test]
fn issue373_collapses_fallthrough_out_of_line_31bit_ssat_clamp() {
    let asm = "\
// fn svf_clamp [r9_vals: 0..0]
svf_clamp:
__bb5:
    cmp r7, #3221225472
    bge __bb9
__bb8:
    mov r0, #3221225472
    mov r4, r0
    b __bb12
__bb12:
    add r4, r4, #1
    bx lr
__bb9:
    movw r1, #0xFFFF
    movt r1, #0x3FFF
    cmp r7, r1
    ble __bb11
__bb10:
    movw r0, #0xFFFF
    movt r0, #0x3FFF
    mov r4, r0
    b __bb12
__bb11:
    mov r4, r7
    b __bb12
";
    let out = crate::peephole::peephole_arm(asm);
    assert!(
        out.contains("    ssat r4, #31, r7\n"),
        "issue #373: expected single-cycle ssat r4, #31, r7:\n{out}"
    );
    assert!(
        !out.contains("__bb9:") && !out.contains("__bb10:") && !out.contains("__bb11:"),
        "issue #373: out-of-line clamp blocks should be removed:\n{out}"
    );
}

#[test]
fn issue374_and_376_post_dsp_cleanups() {
    let asm = "\
// fn mix_and_reverb [r9_vals: 0..0]
mix_and_reverb:
    mov r0, r2
    ssat r3, #16, r0
    add r8, r4, #256
    ldr r11, [r8, #0]
    sxth r3, r3
    add r3, r11, r3
    str r3, [r8, #0]
    ldrsh r3, [r6, #0]
    lsl r5, r3, #3
    asr r5, r5, #7
    lsl r1, r4, #1
    add r3, r10, r1
    lsl r1, r4, #1
    add r2, r11, r1
    movs r0, #0
    bx lr
";
    let out = post_dsp_cleanups(asm);
    assert!(
        out.contains("    ssat r3, #16, r2\n"),
        "issue #374: expected mov+ssat folded:\n{out}"
    );
    assert!(
        !out.contains("sxth r3, r3"),
        "issue #374: expected redundant sxth after ssat #16 elided:\n{out}"
    );
    assert!(
        out.contains("    ldr r11, [r4, #256]\n")
            && out.contains("    str r3, [r4, #256]\n")
            && !out.contains("add r8, r4, #256"),
        "issue #374: expected add r8, r4, #256 folded into [r4, #256]:\n{out}"
    );
    assert!(
        out.contains("    asr r5, r3, #4\n") && !out.contains("lsl r5, r3, #3"),
        "issue #376: expected (ldrsh<<3)>>7 folded to asr #4:\n{out}"
    );
    assert_eq!(
        out.matches("lsl r1, r4, #1").count(),
        1,
        "issue #376: expected duplicate lsl r1, r4, #1 CSE'd:\n{out}"
    );
}

#[test]
fn issue378_and_379_dce_multi_bb_add_r8_and_promote_filt_spill_to_r8() {
    let asm = "\
// fn render_voice_mix [r9_vals: 300..360]
render_voice_mix:
    push {r4, r7, r8, r11, lr}
__bb15:
    str r3, [r9, #324]
    smulwb r2, r7, r3
    ssat r3, #16, r2
    ldr r2, [r9, #324]
    add r8, r4, #256
    ldr r11, [r8, #0]
    add r3, r11, r3
    str r3, [r8, #0]
    b __bb20
__bb19:
    str r3, [r9, #324]
    smulwb r2, r7, r3
    ssat r3, #16, r2
    ldr r2, [r9, #324]
    add r8, r4, #384
    ldr r11, [r8, #0]
    add r3, r11, r3
    str r3, [r8, #0]
__bb20:
    pop {r4, r7, r8, r11, pc}
";
    let out = post_dsp_cleanups(asm);
    assert!(
        !out.contains("add r8, r4, #256") && !out.contains("add r8, r4, #384"),
        "issue #378: both dead add r8 instructions should be DCE'd:\n{out}"
    );
    assert!(
        !out.contains("[r9, #324]"),
        "issue #379: filt [r9, #324] spill+reload in bb15 & bb19 should promote to freed r8:\n{out}"
    );
    assert!(
        out.contains("    mov r8, r3\n") && out.contains("    mov r2, r8\n"),
        "issue #379: expected mov r8, r3 / mov r2, r8:\n{out}"
    );
}

#[test]
fn issue380_collapses_u32_add_with_carry_diamond_to_adds_adc_and_assembles() {
    let asm = "\
// fn render_osc_16bit_fast [r9_vals: 0..0]
render_osc_16bit_fast:
    add r8, r6, r10
    cmp r8, r6
    bhs __bb6
__bb5:
    movs r0, #1
    mov r6, r0
__bb7:
    add r3, r7, r11
    add r7, r3, r6
    mov r6, r8
    bx lr
__bb6:
    movs r0, #0
    mov r6, r0
    b __bb7
";
    let out = post_dsp_cleanups(asm);
    assert!(
        out.contains("    adds r6, r6, r10\n    adc r7, r7, r11\n"),
        "issue #380: expected 2-insn adds + adc:\n{out}"
    );
    assert!(
        !out.contains("__bb5:") && !out.contains("__bb6:") && !out.contains("bhs __bb6"),
        "issue #380: diamond blocks should be eliminated:\n{out}"
    );
    // Verify our Thumb-2 assembler encodes `adds` and `adc` cleanly.
    crate::asm::assemble_arm(&out, 0x1000_0000, 0x2008_1000, None, None)
        .expect("adds/adc should assemble cleanly");
}

#[test]
fn issue390_collapses_add_with_carry_when_inc_lo_and_inc_hi_loaded_from_r9() {
    let asm = "\
// fn render_osc_16bit_fast [r9_vals: 300..380]
render_osc_16bit_fast:
    ldr r1, [r9, #356]
    add r8, r6, r1
    cmp r8, r6
    bhs __bb6
__bb5:
    movs r0, #1
    mov r6, r0
__bb7:
    ldr r1, [r9, #360]
    add r3, r7, r1
    add r7, r3, r6
    mov r6, r8
    bx lr
__bb6:
    movs r0, #0
    mov r6, r0
    b __bb7
";
    let out = post_dsp_cleanups(asm);
    assert!(
        out.contains("    ldr r1, [r9, #356]\n    adds r6, r6, r1\n    ldr r1, [r9, #360]\n    adc r7, r7, r1\n"),
        "issue #390: expected adds + ldr [r9, #360] + adc:\n{out}"
    );
    assert!(
        !out.contains("__bb5:") && !out.contains("__bb6:"),
        "issue #390: diamond blocks should be removed:\n{out}"
    );
}
