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
    let out = crate::peephole::sat_it::if_convert_out_of_line_clamps(asm);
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

#[test]
fn arm_per_function_disk_cache_reuses_unchanged_fns_and_matches_uncached() {
    let make_asm = |c_imm: u32| {
        format!(
            "// fn fn_a\n\
fn_a:\n\
    movw r0, #100\n\
    adds r0, r0, #1\n\
    adds r0, r0, #2\n\
    adds r0, r0, #3\n\
    bx lr\n\
// fn fn_b\n\
fn_b:\n\
    movw r0, #200\n\
    adds r0, r0, #4\n\
    adds r0, r0, #5\n\
    adds r0, r0, #6\n\
    bx lr\n\
// fn fn_c\n\
fn_c:\n\
    movw r0, #{c_imm}\n\
    adds r0, r0, #7\n\
    adds r0, r0, #8\n\
    adds r0, r0, #9\n\
    bx lr\n"
        )
    };
    let cache_dir =
        std::env::temp_dir().join(format!("aun-arm-fn-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);

    let asm1 = make_asm(300);
    let _out1 = aun_ir::disk_cache::with_active_cache_dir(Some(cache_dir.clone()), || {
        crate::peephole::peephole_arm(&asm1)
    });
    let stats1 = aun_ir::disk_cache::cache_stats(&cache_dir);
    assert_eq!(stats1.fn_entries, 3);

    // Edit ONLY fn_c -> fn_a and fn_b hit the disk cache; only 1 new fn entry is written.
    let asm2 = make_asm(400);
    let out2_cached = aun_ir::disk_cache::with_active_cache_dir(Some(cache_dir.clone()), || {
        crate::peephole::peephole_arm(&asm2)
    });
    let stats2 = aun_ir::disk_cache::cache_stats(&cache_dir);
    assert_eq!(stats2.fn_entries, 4);

    let out2_uncached =
        aun_ir::disk_cache::with_active_cache_dir(None, || crate::peephole::peephole_arm(&asm2));
    assert_eq!(out2_cached, out2_uncached);

    let _ = std::fs::remove_dir_all(&cache_dir);
}
