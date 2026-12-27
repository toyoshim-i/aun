use super::*;

#[test]
fn ac79_mul64_waits_for_product_before_halfword_load() {
    let asm = "\
\tr0 = h[r5+r2<<1] (s)
\tr1_r0 = r0 * r1 (s)
\tr2 = h[r5+r3<<1] (s)
\tr1_r0 >>>= 15
";
    let out = peephole_pi32v2(asm, &HashMap::new());
    assert_eq!(
        out,
        "\
\tr0 = h[r5+r2<<1] (s)
\tnop
\tnop
\tr1_r0 = r0 * r1 (s)
\tr0 = r0
\tr2 = h[r5+r3<<1] (s)
\tr1_r0 >>>= 15
"
    );
}

#[test]
fn folds_3insn_step_countdown_and_redundant_ext() {
    let asm = "\
.L_f0_bb1:
\tr0 = h[r5+r2<<1] (s)
\tr0 = r0.l (s)
\tr3 = r4
\tr3 += -1
\tr4 = r3
\tr3 = 0
\tr6 += -1
\tif (r6 != 0) goto .L_f0_bb1
";
    let out = peephole_pi32v2(asm, &HashMap::new());
    assert!(
        !out.contains("r0 = r0.l (s)"),
        "expected redundant .l (s) dropped:\n{out}"
    );
    assert!(
        out.contains("r4 += -1"),
        "expected 3-insn step folded:\n{out}"
    );
    assert!(
        out.contains("if (--r6 != 0) goto .L_f0_bb1"),
        "expected countdown loop folded:\n{out}"
    );
}

#[test]
fn issue445_dead_ssa_store_dce_survives_context_r15_addr_arith() {
    let asm = "\
__aun_fn_0_hot:
\tr1 = 64
\tr0 = r15 + r1
\t[r15+200] = r2
\tr0 = [r0+0]
\trts
";
    let mut fn_ssa_offs: HashMap<String, HashSet<u32>> = HashMap::new();
    fn_ssa_offs
        .entry("__aun_fn_0_hot".to_string())
        .or_default()
        .insert(200);
    let out = peephole_pi32v2(asm, &fn_ssa_offs);
    assert!(
        !out.contains("[r15+200] = r2"),
        "issue #445: expected unread SSA store [r15+200] eliminated despite `r0 = r15 + r1`:\n{out}"
    );
}

#[test]
fn issue451_intra_bb_backward_dead_store_eliminates_overwritten_ssa_slot() {
    let asm = "\
__aun_fn_0_osc:
.L_f0_bb1:
\tr0 = r13
\tr0 += 2
\t[r15+336] = r0
\tr1 = r0
\tr0 = h[r4+r1] (s)
\t[r15+336] = r0
\tgoto .L_f0_bb2
.L_f0_bb2:
\tr0 = [r15+336]
\trts
";
    let mut fn_ssa_offs: HashMap<String, HashSet<u32>> = HashMap::new();
    fn_ssa_offs
        .entry("__aun_fn_0_osc".to_string())
        .or_default()
        .insert(336);
    let out = peephole_pi32v2(asm, &fn_ssa_offs);
    let store_count = out.matches("[r15+336] = r0").count();
    assert_eq!(
        store_count, 1,
        "issue #451: expected first overwritten [r15+336] store eliminated, leaving only 1:\n{out}"
    );
}

#[test]
fn issues479_to_481_narrow_step_ext_store_dup_ext_post_inc_and_loop_rotate() {
    let asm = "\
__aun_fn_0_loop:
.L_f0_bb1:
\tif (r7 >= r10) goto .L_f0_bb3
.L_f0_bb2:
\tr0 = r3.l (u)
\th[r2+r4<<1] = r0
\tr1 = r9.l (u)
\tr0 = r12 - r1
\tr1 = r9.l (u)
\tr0 = r0 - r1
\th[r7+0] = r0
\tr3 = r7
\tr3 += 2
\tr4 = r11
\tr7 = r3
\tr3 = r4
\tr3 += 1
\tr0 = r3.b0 (u)
\tr4 = r0
\tgoto .L_f0_bb1
.L_f0_bb3:
\trts
";
    let out = peephole_pi32v2(asm, &HashMap::new());
    assert!(
        out.contains("h[r2+r4<<1] = r3"),
        "#479: expected redundant r0 = r3.l (u) before h[...] store dropped:\n{out}"
    );
    assert_eq!(
        out.matches("r1 = r9.l (u)").count(),
        1,
        "#480: expected duplicate r1 = r9.l (u) dropped:\n{out}"
    );
    assert!(
        out.contains("h[r7++=2] = r0"),
        "#481: expected post-increment h[r7++=2] = r0:\n{out}"
    );
    assert!(
        out.contains("r4 += 1") && out.contains("r4 = r4.b0 (u)"),
        "#479: expected 4-insn u8 step folded to 2 insns:\n{out}"
    );
    assert!(
        out.contains("if (r7 < r10) goto .L_f0_bb2"),
        "#481: expected bottom-tested loop rotation:\n{out}"
    );
}

#[test]
fn issue501_rotates_loop_with_header_reload_and_keeps_shift_across_rmw() {
    let asm = "\
__aun_fn_0_loop:
.L_f0_bb1:
\tr1 = [r15+56]
\tif (r4 >= r1) goto .L_f0_bb3
.L_f0_bb2:
\tr1 = r4 << 2
\tr11 = r8 + r1
\t[r11+0] += r9
\tr1 = r4 << 2
\tr9 = r7 + r1
\tr1 = r9 << 2
\t[r6+0] += r1
\th[r9++=2] = r0
\tr1 = r9 << 2
\tr0 = r1
\tr4 += 2
\tgoto .L_f0_bb1
.L_f0_bb3:
\trts
";
    let out = peephole_pi32v2(asm, &HashMap::new());
    assert_eq!(
        out.matches("r1 = r4 << 2").count(),
        1,
        "#501: expected the shift kept across `[r11+0] += r9`:\n{out}"
    );
    assert_eq!(
        out.matches("r9 << 2").count(),
        2,
        "#501: `h[r9++=2]` changes r9, so the shift is not reusable:\n{out}"
    );
    assert!(
        out.contains("if (r4 < r1) goto .L_f0_bb2") && !out.contains("goto .L_f0_bb1\n"),
        "#501: expected rotation with the header reload duplicated:\n{out}"
    );
    assert_eq!(out.matches("r1 = [r15+56]").count(), 2, "{out}");
}

#[test]
fn issue501_does_not_duplicate_header_prefix_for_multiple_latches() {
    let asm = "\
__aun_fn_0_loop:
.L_f0_bb1:
\tr1 = [r15+56]
\tif (r4 >= r1) goto .L_f0_bb4
.L_f0_bb2:
\tif (r4 == r5) goto .L_f0_bb3
\tr4 += 1
\tgoto .L_f0_bb1
.L_f0_bb3:
\tr4 += 2
\tgoto .L_f0_bb1
.L_f0_bb4:
\trts
";
    let out = peephole_pi32v2(asm, &HashMap::new());
    assert_eq!(out.matches("r1 = [r15+56]").count(), 1, "{out}");
    assert_eq!(out.matches("goto .L_f0_bb1").count(), 2, "{out}");
}

#[test]
fn issue523_subword_forwarding_respects_moves_and_compound_writes() {
    let asm = "\
__aun_fn_0_f:
\th[r15+40] = r0
\tr0 = r12
\tr0 += 6
\th[r15+44] = r1
\tr1 = r1.l (u)
\tr2 = h[r15+40] (u)
\tr3 = h[r15+44] (u)
\trts
";
    let out = peephole_forward_and_local(asm, &HashMap::new());
    assert!(
        out.contains("r2 = h[r15+40] (u)") && out.contains("r3 = h[r15+44] (u)"),
        "#523: a reload must not forward a register rewritten after the store:\n{out}"
    );

    // Pointer stores cannot reach function-private SSA slots, so forwarding survives them.
    let asm = "\
__aun_fn_0_f:
\th[r15+40] = r0
\t[r6+0] += r2
\th[r7+0] = r3
\tr2 = h[r15+40] (s)
\trts
";
    let mut offs: HashMap<String, HashSet<u32>> = HashMap::new();
    offs.insert("__aun_fn_0_f".to_string(), HashSet::from([40]));
    let out = peephole_forward_and_local(asm, &offs);
    assert!(
        out.contains("r2 = r0.l (s)"),
        "#523: expected forwarding across pointer stores for a private slot:\n{out}"
    );
    let out = peephole_forward_and_local(asm, &HashMap::new());
    assert!(
        out.contains("r2 = h[r15+40] (s)"),
        "#523: a non-private slot reload must survive pointer stores:\n{out}"
    );
}

#[test]
fn issues484_and_485_dead_reused_ssa_and_subword_stores_and_post_fold_dup_ext() {
    let asm = "\
__aun_fn_0_reverb:
.L_f0_bb1:
\tr0 = r4 << 1
\t[r15+260] = r0
\tr0 = r3 * r5
\tr1 = [r15+260]
\tr0 = r1 + r0
\t[r15+260] = r0
\tr0 = r0 - r14
\tr0 = r9
\tr1 = r0.l (u)
\tr0 = r12 - r1
\th[r15+276] = r0
\tr1 = r9.l (u)
\tr0 = r0 - r1
\th[r15+272] = r0
\tr1 = r9.l (u)
\tr2 = h[r15+276] (u)
\tif (r12 < r1) {
\t\tr2 = r0
\t}
\trts
";
    let mut fn_ssa_offs: HashMap<String, HashSet<u32>> = HashMap::new();
    let entry = fn_ssa_offs
        .entry("__aun_fn_0_reverb".to_string())
        .or_default();
    entry.insert(260);
    entry.insert(272);
    entry.insert(276);
    let out = peephole_pi32v2(asm, &fn_ssa_offs);
    assert_eq!(
        out.matches("[r15+260] = r0").count(),
        1,
        "#484: expected dead second [r15+260] = r0 store eliminated:\n{out}"
    );
    assert!(
        !out.contains("h[r15+272] = r0"),
        "#485: expected dead h[r15+272] = r0 store eliminated:\n{out}"
    );
    assert_eq!(
        out.matches("r1 = r9.l (u)").count(),
        1,
        "#485: expected duplicate r1 = r9.l (u) after scratch fold eliminated:\n{out}"
    );
}

#[test]
fn issue490_parallel_pack_alu_mem_and_ac79_mul64_erratum() {
    let asm = "\
__aun_fn_0_pack:
.L_f0_bb0:
\tr3 = h[r4+0] (u)
\tr5 += 1
\tr8 = r0
\tr4 = r1
\tr3 = r3 + r6
\tr11 = [r15+52]
\tr3 = h[r4+0] (s)
\tr5 += 1
\tr1_r0 = r2 * r3 (s)
\tr6 = h[r7+0] (s)
\tr2 = [r3+4]
\tr6 = [r7+8]
\trts
";
    let out = peephole_pi32v2(asm, &HashMap::new());
    assert!(
        out.contains("r5 += 1 # r3 = h[r4+0] (u)"),
        "#491: expected swapped ALU # short-form unsigned MEM:\n{out}"
    );
    assert!(
        !out.contains("r8 = r0 # r4 = r1"),
        "#491: must not pack ALU # ALU:\n{out}"
    );
    assert!(
        !out.contains(" # r11 = [r15+52]"),
        "#491: must not pack r11/[r15+52] in Slot B:\n{out}"
    );
    assert!(
        !out.contains(" # r3 = h[r4+0] (s)"),
        "#491: must not pack signed load in Slot B:\n{out}"
    );
    assert!(
        out.contains("r1_r0 = r2 * r3 (s)\n\tr0 = r0\n\tr6 = h[r7+0] (s)"),
        "#490: must never pack mul64 and must wait for product:\n{out}"
    );
    assert!(
        !out.contains("[r3+4] # r6"),
        "#490: must never pack two memory ops:\n{out}"
    );
}

#[test]
fn issue512_keeps_reused_slot_store_read_after_conditional_branch() {
    let asm = "\
f:
\t[r15+192] = r0
\tr14 = 0
\tifs (r0 < r1) {
\t\t[r15+196] = r1
\t}
\tr0 += -1
\t[r15+192] = r0
\tif (r2 == 0) goto .L_fl
\tr0 = [r15+192]
\tcall g
\tr1 = [r15+196]
\tgoto .L_dn
.L_fl:
\t[r15+196] = r3
\tr1 = [r15+196]
.L_dn:
\trts
";
    let offs = HashMap::from([("f".to_string(), HashSet::from([192u32, 196]))]);
    let out = peephole_dead_ssa_stores(asm, &offs);
    assert_eq!(
        out.matches("[r15+192] = r0").count(),
        1,
        "#512: only the first (overwritten) store is dead:\n{out}"
    );
    let second = out.find("r0 += -1").unwrap();
    assert!(
        out[second..].contains("[r15+192] = r0"),
        "#512: the store read on the fallthrough path must stay:\n{out}"
    );
    assert!(
        out.contains("\t\t[r15+196] = r1"),
        "#512: a predicated store read after a call must stay:\n{out}"
    );
}

#[test]
fn issue529_audits_final_packets_and_all_register_pairs() {
    for width in ["", "h", "b", "d"] {
        for op in ["=", "+=", "-="] {
            let mul = format!("r9_r8 {op} r3 * r15 (s)");
            let load = format!("r2 = {width}[r5+4]");
            for unsafe_asm in [
                format!("r4 = r6 # {load}\n.Llocal:\n; comment\nr7 = 3\n{mul}\n"),
                format!("{mul}\nr4 = r5 # r8 = 0\n{load}\n"),
                format!("{mul}\nr10 = r11\n{load}\nr9_r8 >>>= 15\n"),
            ] {
                assert!(ac79::verify(&unsafe_asm).is_err());
                let fixed = ac79::enforce_text(&unsafe_asm);
                ac79::verify(&fixed).unwrap();
                assert_eq!(ac79::enforce_text(&fixed), fixed);
            }
            assert!(ac79::verify(&format!("{mul} # {load}")).is_err());
            let safe = format!("{load}\nr4 = r2\nr5 = 3\n{mul}\nr9_r8 >>>= 15\n{load}\n");
            assert_eq!(ac79::enforce_text(&safe), safe);
        }
    }
}

#[test]
fn issue529_schedule_independent_work_and_guard_skipped_reads() {
    let mul = "r9_r8 = r2 * r3 (s)";
    let load = "r2 = [r5+12]";
    let asm = format!("r6 = r3 + r4\nr7 = r1\n{load}\n{mul}\n");
    assert_eq!(
        ac79::enforce_text(&asm),
        format!("{load}\nr6 = r3 + r4\nr7 = r1\n{mul}\n")
    );
    for dep in ["r5 = r4", "r4 = r2", "r2 = r1"] {
        let asm = format!("{dep}\n{load}\n{mul}\n");
        assert!(ac79::enforce_text(&asm).starts_with(&format!("{dep}\n{load}\n")));
    }
    for asm in [
        format!("{mul}\nifs (r2 < r3) {{\nr4 = r8\n}}\n{load}\n"),
        format!("{load}\nif (r2 == 0) {{\nr4 = r3\nr6 = r7\n}}\n{mul}\n"),
        format!("{mul}\nr4 = r8 # {load}\n"),
        format!("{mul}\nr8 = 0\nr4 = r8\n{load}\n"),
        format!("{mul}\nr9 = 0\nr4 = r9\n{load}\n"),
    ] {
        assert!(ac79::verify(&asm).is_err(), "{asm}");
        let fixed = ac79::enforce_text(&asm);
        ac79::verify(&fixed).unwrap();
        assert_eq!(ac79::enforce_text(&fixed), fixed);
    }
}

#[test]
fn issue520_rotate_immediate_bound() {
    let asm = ".L_f0_bb1:\n\tif (r12 >= 32) goto .L_f0_bb3\n.L_f0_bb2:\n\tr12 += 1\n\tgoto .L_f0_bb1\n.L_f0_bb3:\n\trts\n";
    let rotated = peephole_rotate_loops(asm);
    assert!(
        rotated.contains("if (r12 < 32) goto .L_f0_bb2"),
        "{rotated}"
    );
}

#[test]
fn issue520_threads_chained_empty_goto_trampolines() {
    let asm = "\
.L_f0_bb1:
\tif (r4 < r12) goto .L_f0_bb2
\tr4 = r4 - r5
\tgoto .L_f0_bb3
.L_f0_bb2:
\tgoto .L_f0_bb3
.L_f0_bb3:
\tgoto .L_f0_bb4
.L_f0_bb4:
\tr4 += 1
\trts
";
    let out = peephole_thread_empty_gotos(asm);
    assert!(out.contains("if (r4 < r12) goto .L_f0_bb4"), "{out}");
    assert!(!out.contains("\tgoto .L_f0_bb4\n.L_f0_bb4:"), "{out}");
}

#[test]
fn issue528_spilled_predicated_flag_and_r14_forwarding_invalidate_clobbered_regs() {
    // Exact #528 shape: spilled bool from `ifs (r0 < r1) { r14 = 1 }` copied through `r0`
    // before `r0 = r10; r0 += -1; [r15+232] = r0` must reload `b[r15+173]`, never `r0.b0 (u)`.
    let asm_select = "\
__aun_fn_0_floor:
.L_f0_bb0:
\tr14 = 0
\tifs (r0 < r1) {
\t\tr14 = 1
\t}
\tr0 = r14
\tb[r15+173] = r0
\tr0 = r10
\tr0 += -1
\t[r15+232] = r0
\tr2 = b[r15+173] (u)
\tif (r2 == 0) goto .L_sel_fl_18
\tr0 = [r15+232]
\tr2 = r0
\tgoto .L_sel_dn_19
.L_sel_fl_18:
\tr2 = r10
.L_sel_dn_19:
\trts
";
    let offs = HashMap::from([("__aun_fn_0_floor".to_string(), HashSet::from([173u32, 232]))]);
    let out = peephole_pi32v2(asm_select, &offs);
    assert!(
        !out.contains("r2 = r0.b0 (u)"),
        "#528: must not forward overwritten r0 into select condition:\n{out}"
    );
    assert!(
        out.contains("r2 = b[r15+173] (u)") || out.contains("r2 = r14.b0 (u)"),
        "#528: must reload spilled flag from b[r15+173] or forward live r14:\n{out}"
    );

    // #528 follow-up 1: `r14 = imm` overwrites `r14` and must invalidate cached stores from `r14`.
    let asm_r14_clobber = "\
__aun_fn_0_r14:
.L_f0_bb0:
\tb[r15+173] = r14
\tr14 = 300
\tr2 = b[r15+173] (u)
\trts
";
    let out_r14 = peephole_pi32v2(asm_r14_clobber, &HashMap::new());
    assert!(
        out_r14.contains("r2 = b[r15+173] (u)") && !out_r14.contains("r2 = r14.b0"),
        "#528: `r14 = 300` clobbered r14 so b[r15+173] must not forward from r14:\n{out_r14}"
    );

    // #528 follow-up 2: dropping `r14 = 300` on `last_r14_store` forwarding must not pretend
    // `r14` now holds `300` when `r14` was overwritten in between.
    let asm_r14_stale_imm = "\
__aun_fn_0_r14_imm:
.L_f0_bb0:
\tr14 = 300
\t[r15+r14] = r3
\tr14 = 0
\tr14 = 300
\tr2 = [r15+r14]
\tr3 = 9
\tr14 = 300
\tr4 = [r15+r14]
\trts
";
    let out_imm = peephole_pi32v2(asm_r14_stale_imm, &HashMap::new());
    // The `r14 = 300` before `r4 = [r15+r14]` MUST survive because the earlier one was elided
    // while `r14` held `0`.
    let load_pos = out_imm.find("r4 = [r15+r14]").unwrap();
    let before_load = out_imm[..load_pos].trim_end();
    assert!(
        before_load.ends_with("r14 = 300"),
        "#528: eliding an earlier `r14 = 300` must not drop the later `r14 = 300`:\n{out_imm}"
    );
}

#[test]
fn issue537_caches_loads_preserves_predicated_consts_and_retains_private_slots() {
    let asm = "\
__aun_fn_0_reload:
.L_f0_bb0:
\tr1 = [r15+428]
\tr2 = r3 - r1
\tr1 = [r15+428]
\tr0 = r15 + 232
\tr4 = h[r0+r2<<1] (s)
\th[r5+0] = r4
\tr0 = r15 + 232
\tr6 = [r15+428]
\tr1 = 0
\tifs (r4 < r1) {
\t\tr4 = r6
\t}
\tr1 = 0
\tifs (r2 < r1) {
\t\tr2 = r6
\t}
\tr0 = r4 + r2
\trts
";
    let offs = HashMap::from([("__aun_fn_0_reload".to_string(), HashSet::from([428u32]))]);
    let out = peephole_pi32v2(asm, &offs);
    // `[r15+428]` loaded once only (second `r1 = [r15+428]` dropped, `r6 = [r15+428]` forwarded
    // across non-r15 store `h[r5+0] = r4` because 428 is private).
    assert_eq!(
        out.matches("[r15+428]").count(),
        1,
        "#537: expected [r15+428] to be loaded only once:\n{out}"
    );
    // `r0 = r15 + 232` computed once only.
    assert_eq!(
        out.matches("r15 + 232").count(),
        1,
        "#537: expected `r15 + 232` to be computed only once:\n{out}"
    );
    // `r1 = 0` survives predicated `ifs (r4 < r1) { r4 = r6 }` and is emitted once only.
    assert_eq!(
        out.matches("r1 = 0").count(),
        1,
        "#537: expected `r1 = 0` to survive predicated block:\n{out}"
    );
}

#[test]
fn issue539_peephole_preserves_ifs_store_post_inc_base_and_live_r14() {
    // 1. `peephole_dead_ssa_stores` must treat `ifs (...) goto` as a conditional branch barrier
    //    so a live SSA store needed on the signed-branch target is never dropped.
    let asm_ifs = "\
__aun_fn_0_ifs:
.L_f0_bb0:
\t[r15+420] = r4
\tr2 = [r15+420]
\tifs (r4 >= r5) goto .L_f0_bb1
\t[r15+420] = r6
\tr0 = r6 + r2
\trts
.L_f0_bb1:
\tr0 = [r15+420]
\trts
";
    let offs_ifs = HashMap::from([("__aun_fn_0_ifs".to_string(), HashSet::from([420u32]))]);
    let out_ifs = peephole_pi32v2(asm_ifs, &offs_ifs);
    assert!(
        out_ifs.contains("[r15+420] = r4"),
        "#539: store before `ifs (...) goto` must survive:\n{out_ifs}"
    );

    // 2. Dropping a dead `b[r15+r14]` store must NOT delete `r14 = 417` when a later live
    //    `b[r15+r14]` store in the same block still depends on `r14 == 417` (after `pass1`
    //    deduplicated the second `r14 = 417`).
    let asm_r14_reuse = "\
__aun_fn_0_r14:
.L_f0_bb0:
\tr14 = 417
\tb[r15+r14] = r4
\tr14 = 417
\tb[r15+r14] = r5
\tr0 = b[r15+r14] (u)
\tgoto .L_f0_bb1
.L_f0_bb1:
\tr14 = 417
\tr0 = b[r15+r14] (u)
\trts
";
    let offs_r14 = HashMap::from([("__aun_fn_0_r14".to_string(), HashSet::from([417u32]))]);
    let out_r14 = peephole_pi32v2(asm_r14_reuse, &offs_r14);
    let bb0_end = out_r14.find(".L_f0_bb1:").unwrap();
    assert!(
        out_r14[..bb0_end].contains("r14 = 417"),
        "#539: live `r14 = 417` for subsequent store must not be dropped:\n{out_r14}"
    );

    // 3. `peephole_forward_and_local` (`pass4bd`) must invalidate the base register of a
    //    post-increment store `h[r5++=2] = r3` (created by `pass3`) so `[r15+428]` is NOT
    //    forwarded to the incremented `r5`.
    let asm_post_inc = "\
__aun_fn_0_pinc:
.L_f0_bb0:
\tr5 = [r15+428]
\th[r5+0] = r3
\tr5 += 2
\tr6 = [r15+428]
\tr0 = r5 + r6
\trts
";
    let offs_pinc = HashMap::from([("__aun_fn_0_pinc".to_string(), HashSet::from([428u32]))]);
    let out_pinc = peephole_pi32v2(asm_post_inc, &offs_pinc);
    assert!(
        out_pinc.contains("r6 = [r15+428]"),
        "#539: reload after `h[r5++=2]` must not forward to incremented r5:\n{out_pinc}"
    );

    // 4. Predicated `if (...) { r14 = 404 }` must clear `r14_imm` in `peephole_dead_ssa_stores`
    //    so a subsequent `b[r15+r14]` is treated as an unknown read rather than missing offset 417.
    let asm_pred_r14 = "\
__aun_fn_0_pred14:
.L_f0_bb0:
\tr14 = 417
\tb[r15+r14] = r4
\tif (r5 != 0) {
\t\tr14 = 404
\t}
\tr0 = b[r15+r14] (u)
\trts
";
    let offs_pred14 = HashMap::from([("__aun_fn_0_pred14".to_string(), HashSet::from([417u32]))]);
    let out_pred14 = peephole_pi32v2(asm_pred_r14, &offs_pred14);
    assert!(
        out_pred14.contains("b[r15+r14] = r4"),
        "#539: store at 417 live on untaken predicated `r14` path must survive:\n{out_pred14}"
    );
}
