//! Unit tests for typed LIR CFG-cleanup, `movw`/`movt` CSE/hoist, TBB lowering, and `ArmFnCfg`.

use crate::lir::{ArmReg, parse_stream, render_stream};
use crate::lir_cfg::ArmFnCfg;
use crate::peephole::cfg_cleanup::run_cfg_cleanup_lir;

fn run_ext(asm: &str) -> String {
    let mut insts = parse_stream(asm);
    run_cfg_cleanup_lir(&mut insts);
    render_stream(&insts, false)
}

#[test]
fn arm_fn_cfg_tracks_tbb_jump_table_successors_and_liveness() {
    let asm = "\
// fn dispatch [ret: r0] [r9_vals: 0..0]
dispatch:
    tbb [pc, r0]
dispatch__tbb_0:
    .byte (arm0 - dispatch__tbb_0) / 2
    .byte (arm1 - dispatch__tbb_0) / 2
    .align 2
arm0:
    mov r0, #1
    bx lr
arm1:
    mov r0, r4
    bx lr
";
    let insts = parse_stream(asm);
    let cfg = ArmFnCfg::build(&insts);
    let tbb_idx = insts
        .iter()
        .position(|i| matches!(i, crate::lir::ArmInst::Tbb { .. }))
        .expect("expected first-class Tbb instruction");
    assert_ne!(
        cfg.live_after[tbb_idx] & ArmReg(4).mask(),
        0,
        "ArmFnCfg must propagate r4 liveness from Tbb target arm1"
    );
    assert_ne!(
        cfg.live_before[tbb_idx] & ArmReg::R0.mask(),
        0,
        "ArmFnCfg must mark Tbb index reg r0 live before Tbb"
    );
}

#[test]
fn issue628_folds_asr_into_ssat_with_cfg_liveness_and_respects_live_successor() {
    // Exact SVF loop tail from #628: `r8` is dead at both loop header (`__bb4`) and exit (`__bb3`).
    let svf = "\
// fn svf [r9_vals: 0..0] [ret_live: 0x0]
__bb4:
    ldrsh r3, [r7, #0]
    rsb r8, r5, r3, lsl #8
    add r8, r5, r8
    asr r8, r8, #8
    ssat r3, #16, r8
    strh r3, [r7], #2
    cmp r7, r11
    blo __bb4
    b __bb3
__bb3:
    bx lr
";
    let got = run_ext(svf);
    assert!(
        got.contains("    ssat r3, #16, r8, asr #8") && !got.contains("asr r8, r8, #8"),
        "issue #628: expected asr folded into ssat when r8 dead on both outgoing edges:\n{got}"
    );
    crate::asm::assemble_arm(&got, 0x1000_0000, 0x2008_1000, None, None)
        .expect("folded ssat asr #8 must assemble cleanly");

    // Soundness: if exit block `__bb3` reads `r8`, MUST keep separate `asr r8, r8, #8`!
    let live_exit = svf.replace("__bb3:\n    bx lr", "__bb3:\n    mov r0, r8\n    bx lr");
    let got_live = run_ext(&live_exit);
    assert!(
        got_live.contains("    asr r8, r8, #8\n    ssat r3, #16, r8"),
        "issue #628 soundness: live r8 in exit successor must keep separate asr:\n{got_live}"
    );

    // Distinct shift source (`asr r8, r2, #8; ssat r3, #16, r8`) with `r2` live at exit.
    let distinct_src = "\
// fn distinct [r9_vals: 0..0] [ret_live: 0x1]
distinct:
    asr r8, r2, #8
    ssat r3, #16, r8
    strh r3, [r7], #2
    mov r0, r2
    bx lr
";
    let got_distinct = run_ext(distinct_src);
    assert!(
        got_distinct.contains("    ssat r3, #16, r2, asr #8")
            && !got_distinct.contains("asr r8, r2, #8"),
        "issue #628: distinct source r2 must fold into ssat while preserving r2:\n{got_distinct}"
    );

    // Aliasing (`rD == rT == rN`): `asr r8, r8, #8; ssat r8, #16, r8` -> `ssat r8, #16, r8, asr #8`.
    let alias = "\
// fn alias [r9_vals: 0..0] [ret_live: 0x0]
alias:
    asr r8, r8, #8
    ssat r8, #16, r8
    strh r8, [r7, #0]
    bx lr
";
    let got_alias = run_ext(alias);
    assert!(
        got_alias.contains("    ssat r8, #16, r8, asr #8") && !got_alias.contains("asr r8, r8, #8"),
        "issue #628: in-place aliasing ssat must fold:\n{got_alias}"
    );
}

#[test]
fn issue629_forwards_usat_mov_into_strh_and_guards_writeback_and_address_regs() {
    let sdm = "\
// fn sdm [r9_vals: 0..0] [ret_live: 0x0]
__bb6:
    add r12, r2, #32768
    usat r12, #7, r12, asr #16
    mov r11, r12
    strh r11, [r4, #4]
    sub r11, r2, r12, lsl #16
    add r2, r5, r11, lsl #1
    bx lr
";
    let got = run_ext(sdm);
    assert!(
        got.contains(
            "    usat r12, #7, r12, asr #16\n    strh r12, [r4, #4]\n    sub r11, r2, r12, lsl #16"
        ) && !got.contains("mov r11, r12"),
        "issue #629: expected mov r11, r12 forwarded into strh r12, [r4, #4]:\n{got}"
    );
    crate::asm::assemble_arm(&got, 0x1000_0000, 0x2008_1000, None, None)
        .expect("strh r12, [r4, #4] must assemble cleanly");

    // Soundness: writeback aliasing (`mov r11, r4; strh r11, [r4], #2`) MUST NOT fold.
    let wb_alias = "\
// fn wb [r9_vals: 0..0] [ret_live: 0x0]
wb:
    mov r11, r4
    strh r11, [r4], #2
    mov r11, #0
    bx lr
";
    let got_wb = run_ext(wb_alias);
    assert!(
        got_wb.contains("    mov r11, r4\n    strh r11, [r4], #2"),
        "issue #629 soundness: writeback Rt == Rn must not be produced:\n{got_wb}"
    );

    // Soundness: addressing operand using `r11` MUST NOT drop `mov r11, r12`.
    let addr_use = "\
// fn addr [r9_vals: 0..0] [ret_live: 0x0]
addr:
    mov r11, r12
    strh r11, [r4, r11]
    mov r11, #0
    bx lr
";
    let got_addr = run_ext(addr_use);
    assert!(
        got_addr.contains("    mov r11, r12\n    strh r11, [r4, r11]"),
        "issue #629 soundness: store address mentioning r11 must keep mov:\n{got_addr}"
    );

    // Soundness: if `r11` is live after store, MUST NOT drop `mov r11, r12`.
    let live_rt = "\
// fn live [r9_vals: 0..0] [ret_live: 0x1]
live:
    mov r11, r12
    strh r11, [r4, #4]
    mov r0, r11
    bx lr
";
    let got_live = run_ext(live_rt);
    assert!(
        got_live.contains("    mov r11, r12\n    strh r11, [r4, #4]"),
        "issue #629 soundness: live r11 must keep mov:\n{got_live}"
    );
}

#[test]
fn issue630_coalesces_loop_counter_add_and_mov_across_independent_insns() {
    let sdm = "\
// fn sdm_loop [r9_vals: 0..0] [ret_live: 0x0]
__bb5:
    add r12, r2, #32768
    usat r12, #7, r12, asr #16
    strh r12, [r4, #16]
    add r6, r6, #10
    add r12, r7, #5
    mov r8, r3
    mov r10, r11
    add r4, r4, #20
    mov r7, r12
    cmp r7, #25
    blo __bb5
__bb7:
    bx lr
";
    let got = run_ext(sdm);
    assert!(
        got.contains("    add r7, r7, #5\n")
            && !got.contains("add r12, r7, #5")
            && !got.contains("mov r7, r12"),
        "issue #630: expected add r12, r7, #5 + mov r7, r12 coalesced to add r7, r7, #5:\n{got}"
    );
    crate::asm::assemble_arm(&got, 0x1000_0000, 0x2008_1000, None, None)
        .expect("coalesced add r7, r7, #5 must assemble cleanly");

    let live_exit = sdm.replace("__bb7:\n    bx lr", "__bb7:\n    mov r0, r12\n    bx lr");
    let got_live = run_ext(&live_exit);
    assert!(
        got_live.contains("    add r12, r7, #5\n") && got_live.contains("    mov r7, r12\n"),
        "issue #630 soundness: live r12 at loop exit must preserve add r12 + mov r7, r12:\n{got_live}"
    );

    let reads_old_r7 = sdm.replace("    mov r8, r3\n", "    mov r8, r7\n");
    let got_r7 = run_ext(&reads_old_r7);
    assert!(
        got_r7.contains("    add r12, r7, #5\n") && got_r7.contains("    mov r7, r12\n"),
        "issue #630 soundness: intervening read of old r7 must block retarget:\n{got_r7}"
    );
}

#[test]
fn issue652_folds_add_imm_into_zero_offset_mem_and_coalesces_ldr_mov() {
    let asm = "\
// fn mix [ret: none] [r9_vals: 0..0]
mix:
    ldr r0, [r4, #128]
    str r2, [r4, #0]
    mov r1, r0
    add r0, r4, #128
    str r3, [r0, #0]
    add r2, r1, r3
    str r2, [r4, #4]
    bx lr";
    let out = run_ext(asm);
    assert!(
        out.contains("    ldr r1, [r4, #128]\n") && !out.contains("mov r1, r0"),
        "expected ldr+str+mov coalescing:\n{out}"
    );
    assert!(
        out.contains("    str r3, [r4, #128]\n") && !out.contains("add r0, r4, #128"),
        "expected add+str [r0, #0] folding:\n{out}"
    );
}

#[test]
fn issue653_lowers_bounded_match_to_tbb_dedup_arms_and_guards_soundness() {
    let asm = "\
// fn update_voice_mirror [ret: none] [r9_vals: 0..0]
__uvm:
    push {r4, r5, r6, lr}
__uvm__bb0:
    cmp r4, #12
    bls __uvm__bb3
__uvm__bb1:
    pop {r4, r5, r6, pc}
__uvm__bb3:
    cmp r4, #1
    bne __uvm__bb6
__uvm__bb5:
    usat r6, #6, r6
__uvm__bb4:
    add r3, r4, r5, lsl #4
    strb r6, [r2, r3]
    pop {r4, r5, r6, pc}
__uvm__bb6:
    cmp r4, #4
    bne __uvm__bb11
__uvm__bb10:
    usat r6, #7, r6
    b __uvm__bb4
__uvm__bb11:
    cmp r4, #7
    bne __uvm__bb16
__uvm__bb15:
    usat r6, #7, r6
    b __uvm__bb4
__uvm__bb16:
    cmp r4, #5
    bne __uvm__bb21
__uvm__bb20:
    sxtb r0, r6
    ssat r6, #7, r0
    b __uvm__bb4
__uvm__bb21:
    cmp r4, #6
    bne __uvm__bb28
__uvm__bb27:
    sxtb r0, r6
    ssat r6, #7, r0
    b __uvm__bb4
__uvm__bb28:
    and r3, r6, #1
    cmp r5, #0
    it eq
    moveq r3, #0
    cmp r4, #12
    it ne
    movne r3, r6
    mov r6, r3
    b __uvm__bb4";
    let out = run_ext(asm);
    assert!(
        out.contains("    tbb [pc, r4]\n"),
        "expected tbb [pc, r4]:\n{out}"
    );
    assert!(
        !out.contains("__uvm__bb15:") && !out.contains("__uvm__bb27:"),
        "duplicate arms bb15 (7==4) and bb27 (6==5) must be deduplicated:\n{out}"
    );
    assert!(
        !out.contains("cmp r4, #12\n    it ne"),
        "trailing field==12 select must be split into table:\n{out}"
    );
    crate::asm::assemble_arm(&out, 0x1000_0000, 0x1000_FFFF, None, None)
        .expect("tbb lowered function must assemble cleanly");

    let live_r3 = asm.replace(
        "    add r3, r4, r5, lsl #4\n",
        "    add r3, r3, r5, lsl #4\n",
    );
    let out_live = run_ext(&live_r3);
    assert!(
        out_live.contains("    tbb [pc, r4]\n")
            && out_live.contains("    cmp r4, #12\n    it ne\n"),
        "soundness: live r3 at join must preserve bb28 select:\n{out_live}"
    );
}

#[test]
fn issue667_forwards_mov_into_indexed_strb_across_unrelated_insns() {
    let asm = "\
// fn mmc1_w [ret: none] [r9_vals: 0..0]
mmc1_w:
    mov r2, r3
    ldr r1, [r9, #716]
    and r5, r0, r4, lsr #13
    strb r2, [r1, r5]
    and r2, r3, #16
    str r2, [r1, #0]
    bx lr";
    let out = run_ext(asm);
    assert!(
        out.contains("    strb r3, [r1, r5]\n") && !out.contains("mov r2, r3"),
        "expected mov r2, r3 forwarded into indexed strb:\n{out}"
    );

    let clob = asm.replace("    ldr r1, [r9, #716]\n", "    mov r3, #0\n");
    let out_clob = run_ext(&clob);
    assert!(
        out_clob.contains("    mov r2, r3\n") && out_clob.contains("    strb r2, [r1, r5]\n"),
        "soundness: clobbered source r3 must block forwarding:\n{out_clob}"
    );
}

#[test]
fn issue717_nearby_movw_movt_uses_add_sub_across_it_and_cond_branch() {
    let asm = "\
// fn update_voice_control [ret: none] [r9_vals: 0..0]
update_voice_control:
    movw r1, #0x0040
    movt r1, #0x2001
    ldr r2, [r1, r0, lsl #2]
    cmp r2, #0
    it lt
    movlt r2, #0
    beq done
    movw r3, #0x0080
    movt r3, #0x2001
    str r2, [r3, r0, lsl #2]
    movw r2, #0x0020
    movt r2, #0x2001
    ldr r2, [r2, r0, lsl #2]
done:
    bx lr";
    let out = run_ext(asm);
    assert!(
        out.contains("    add r3, r1, #64\n"),
        "expected nearby 0x20010080 to derive via add from r1 (0x20010040):\n{out}"
    );
    assert!(
        out.contains("    sub r2, r1, #32\n"),
        "expected nearby 0x20010020 to derive via sub from r1 (0x20010040):\n{out}"
    );
    assert_eq!(
        out.matches("movw ").count(),
        1,
        "expected only 1 movw pair for 3 nearby .sram_data addresses:\n{out}"
    );
}

#[test]
fn issue717_hoists_repeated_smmla_const_in_loop_with_it_and_leaf_push_widen() {
    let asm = "\
// fn rv_mix [ret: none] [r9_vals: 0..0]
rv_mix:
    push {r4, r5, r6, r7, r8, r10}
    mov r4, #16
loop_hdr:
    movw r1, #0x0000
    movt r1, #0x5A82
    smmla r5, r6, r1, r7
    ldr r1, [r9, #256]
    cmp r1, #0
    it lt
    movlt r1, #0
    movw r1, #0x0000
    movt r1, #0x5A82
    smmla r8, r10, r1, r12
    subs r4, r4, #1
    bne loop_hdr
    pop {r4, r5, r6, r7, r8, r10}
    bx lr";
    let out = run_ext(asm);
    assert!(
        out.contains("push {r4, r5, r6, r7, r8, r10, r11}")
            && out.contains("pop {r4, r5, r6, r7, r8, r10, r11}"),
        "expected leaf push/pop widened with r11:\n{out}"
    );
    assert!(
        out.contains("    movw r11, #0x0000\n    movt r11, #0x5A82\nloop_hdr:"),
        "expected 0x5A820000 hoisted before loop_hdr into r11:\n{out}"
    );
    assert!(
        out.contains("    smmla r5, r6, r11, r7\n")
            && out.contains("    smmla r8, r10, r11, r12\n"),
        "expected smmla consumers to use hoisted r11 directly:\n{out}"
    );
    assert_eq!(
        out.matches("movw ").count(),
        1,
        "expected zero movw inside loop:\n{out}"
    );
}

#[test]
fn issue719_eliminates_ping_pong_and_hoists_phi_join_mov_across_cold_branch() {
    let asm = "\
// fn output_mix_block [ret: none] [r9_vals: 0..0]
output_mix_block:
    add r3, r4, #24576
    cmp r3, #49152
    bhi cold_even
    mov r3, r4
join_even:
    mov r12, r3
    ldr r3, [r9, #208]
    strh r12, [r3, r6, lsl #1]
    orr r3, r0, r1, lsl #16
    mov r0, r3
    mov r3, r0
    mov r12, r3
    strh r12, [r1, r4, lsl #1]
    bx lr
cold_even:
    movw r3, #0x7FFF
    b join_even";
    let out = run_ext(asm);
    assert!(
        out.contains(
            "    bhi cold_even\n    mov r12, r4\njoin_even:\n    ldr r3, [r9, #208]\n    strh r12, [r3, r6, lsl #1]\n"
        ),
        "expected even-sample phi-join mov hoisted to mov r12, r4:\n{out}"
    );
    assert!(
        out.contains("    mov r12, r3\n    b join_even"),
        "expected cold branch to deliver value in r12:\n{out}"
    );
    assert!(
        !out.contains("mov r0, r3") && !out.contains("mov r3, r0"),
        "expected ping-pong mov r0, r3; mov r3, r0 eliminated:\n{out}"
    );
    assert!(
        out.contains("    strh r3, [r1, r4, lsl #1]\n"),
        "expected odd-sample store to use r3 directly:\n{out}"
    );
}
