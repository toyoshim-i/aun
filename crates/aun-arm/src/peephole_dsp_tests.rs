use super::*;

#[test]
fn issue348_out_of_line_two_step_sdm_clamp_if_converts_to_straight_line_it() {
    let asm = "\
__bb6:
    cmp r4, #1
    bge __bb10
__bb9:
    movs r0, #1
    mov r4, r0
__bb13:
    add r5, r5, r4
    bx lr
__bb10:
    cmp r4, #123
    ble __bb13
__bb11:
    movs r0, #123
    mov r4, r0
    b __bb13
";
    let out = if_convert_out_of_line_clamps(asm);
    assert!(
        out.contains("    cmp r4, #1\n    it lt\n    movlt r4, #1\n    cmp r4, #123\n    it gt\n    movgt r4, #123\n__bb13:"),
        "issue #348: expected straight-line 6-insn IT clamp:\n{out}"
    );
    assert!(
        !out.contains("__bb10:") && !out.contains("__bb11:") && !out.contains("bge __bb10"),
        "issue #348: expected out-of-line clamp blocks removed:\n{out}"
    );
}

#[test]
fn issue366_out_of_line_0_127_clamp_collapses_to_shifted_usat() {
    let asm = "\
// fn sdm_tick [r9_vals: 0..0]
sdm_tick:
    asr r6, r3, #16
    cmp r6, #0
    bge __bb10
__bb9:
    movs r0, #0
    mov r6, r0
__bb13:
    add r5, r5, r6
    bx lr
__bb10:
    cmp r6, #127
    ble __bb13
__bb11:
    movs r0, #127
    mov r6, r0
    b __bb13
";
    let out = crate::peephole::peephole_arm(asm);
    assert!(
        out.contains("    usat r6, #7, r3, asr #16"),
        "issue #366: expected shifted usat fusion after #348 IT clamp:\n{out}"
    );
}
