use super::*;
use crate::lir::{LirItem, parse_zilog_to_lir};

#[test]
fn outlines_repeated_sequences_and_tail_calls_helpers() {
    let asm = "\
fn_a:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ret
fn_b:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ld a, 5
    ret
";
    let mut items = parse_zilog_to_lir(asm);
    let helpers = outline_lir(&mut items);
    assert!(helpers >= 1);
    assert!(
        items
            .iter()
            .any(|it| matches!(it, LirItem::Label(l) if l == "__aun_out_0"))
    );
    // fn_a's trailing `call __aun_out_0; ret` collapses into `jp __aun_out_0`, which
    // fallthrough layout then eliminates by placing `fn_a:` right before `__aun_out_0:`!
    let text = crate::lir::format_zilog_lir(&items);
    assert!(
        text.contains("fn_a:\n__aun_out_0:")
            || items.iter().any(|it| matches!(
                it,
                LirItem::Inst(LirInst::Jp { cond: None, target }) if target == "__aun_out_0"
            )),
        "expected fn_a to tail-jump or fall through into __aun_out_0:\n{text}"
    );
}

#[test]
fn never_outlines_push_pop_branches_or_port_io() {
    let asm = "\
fn_a:
    push hl
    ld a, 1
    out (0x44), a
    pop hl
    ret
fn_b:
    push hl
    ld a, 1
    out (0x44), a
    pop hl
    ret
";
    let mut items = parse_zilog_to_lir(asm);
    let helpers = outline_lir(&mut items);
    assert_eq!(helpers, 0);
}

#[test]
fn outlines_balanced_push_pop_and_rejects_unbalanced() {
    let balanced = "\
fn_a:
    push ix
    pop de
    add hl, de
    ld a, (hl)
    or a
    ld d, a
    ld e, 0x10
    add hl, de
    ld b, a
    ret
fn_b:
    push ix
    pop de
    add hl, de
    ld a, (hl)
    or a
    ld d, a
    ld e, 0x10
    add hl, de
    inc (hl)
    ret
fn_c:
    push ix
    pop de
    add hl, de
    ld a, (hl)
    or a
    ld d, a
    ld e, 0x10
    add hl, de
    ld (hl), 1
    ret
";
    let mut items = parse_zilog_to_lir(balanced);
    let helpers = outline_lir(&mut items);
    assert!(
        helpers >= 1,
        "balanced push/pop sequence should outline:\n{items:?}"
    );

    let unbalanced = "\
fn_a:
    push hl
    ld a, 1
    di
    pop hl
    ret
fn_b:
    push hl
    ld a, 1
    ei
    pop hl
    ret
";
    let mut items_u = parse_zilog_to_lir(unbalanced);
    let helpers_u = outline_lir(&mut items_u);
    assert_eq!(
        helpers_u, 0,
        "unbalanced push/pop run must not outline:\n{items_u:?}"
    );
}

#[test]
fn collapse_tail_calls_respects_inline_asm_and_unbalanced_stack() {
    let src = "\
f_unbal:
    push hl
    call _callee
    ret
f_asm:
; @aun:asm_begin
    push hl
    call _callee2
; @aun:asm_end
    ret
f_ok:
    call _callee3
    ret
";
    let mut items = parse_zilog_to_lir(src);
    let helpers = outline_lir(&mut items);
    assert_eq!(helpers, 0);
    collapse_tail_calls_lir(&mut items, &HashSet::new(), None);
    let formatted: Vec<String> = items
        .iter()
        .filter_map(|it| match it {
            LirItem::Inst(i) => Some(i.format_zilog()),
            _ => None,
        })
        .collect();
    let joined = formatted.join("\n");
    assert!(
        joined.contains("call _callee\n"),
        "unbalanced call preserved:\n{joined}"
    );
    assert!(
        joined.contains("call _callee2\n"),
        "inline asm call preserved:\n{joined}"
    );
    assert!(
        joined.contains("jp _callee3\n") || joined.ends_with("jp _callee3"),
        "normal call folded:\n{joined}"
    );
}

#[test]
fn skips_tiny_loop_sequences_and_never_nests_outlined_calls() {
    // Repeated 4-byte pair inside a backward-branched loop (savings = 3*4 - (3*3 + 5) ...
    // wait: 3 occurrences * 4B = 12B vs 3*3 + 5 = 14B; test 4 occurrences * 4B = 16B -> savings = 4 < 6).
    // Outside a loop, savings = 4 >= 2 outlines cleanly; inside a loop, it must NOT outline.
    let loop_asm = "\
hot_fn:
hot_fn_bb0:
    ld l, (ix + 2)
    ld e, (ix + 3)
    ld l, (ix + 2)
    ld e, (ix + 3)
    ld l, (ix + 2)
    ld e, (ix + 3)
    ld l, (ix + 2)
    ld e, (ix + 3)
    djnz hot_fn_bb0
    ret
";
    let mut loop_items = parse_zilog_to_lir(loop_asm);
    assert_eq!(
        outline_lir(&mut loop_items),
        0,
        "small sequence saving < 6B inside loop should not pay +27T call overhead"
    );

    let cold_asm = "\
cold_a:
    ld l, (ix + 2)
    ld e, (ix + 3)
    ld h, (ix + 4)
    ld d, (ix + 5)
    ret
cold_b:
    ld l, (ix + 2)
    ld e, (ix + 3)
    ld h, (ix + 4)
    ld d, (ix + 5)
    ret
cold_c:
    ld l, (ix + 2)
    ld e, (ix + 3)
    ld h, (ix + 4)
    ld d, (ix + 5)
    ret
cold_d:
    ld l, (ix + 2)
    ld e, (ix + 3)
    ld h, (ix + 4)
    ld d, (ix + 5)
    ret
";
    let mut cold_items = parse_zilog_to_lir(cold_asm);
    assert_eq!(outline_lir(&mut cold_items), 1);

    // Cold 9B snippets now outline cleanly with >= 3B net savings, whereas <= 5B snippets do not.
    let small_cold_asm = "\
cold_9a:
    ld l, (ix + 2)
    ld h, (ix + 3)
    ld a, (ix + 4)
    ret
cold_9b:
    ld l, (ix + 2)
    ld h, (ix + 3)
    ld a, (ix + 4)
    ret
cold_9c:
    ld l, (ix + 2)
    ld h, (ix + 3)
    ld a, (ix + 4)
    ret
cold_9d:
    ld l, (ix + 2)
    ld h, (ix + 3)
    ld a, (ix + 4)
    ret
";
    let mut small_cold_items = parse_zilog_to_lir(small_cold_asm);
    assert_eq!(
        outline_lir(&mut small_cold_items),
        1,
        "repeated 9B cold fragments should outline cleanly"
    );

    let tiny_5b_asm = "\
cold_5a:
    ld l, (ix + 2)
    ld h, l
    xor a
    ret
cold_5b:
    ld l, (ix + 2)
    ld h, l
    xor a
    ret
cold_5c:
    ld l, (ix + 2)
    ld h, l
    xor a
    ret
cold_5d:
    ld l, (ix + 2)
    ld h, l
    xor a
    ret
";
    let mut tiny_5b_items = parse_zilog_to_lir(tiny_5b_asm);
    assert_eq!(
        outline_lir(&mut tiny_5b_items),
        0,
        "trivial <= 5B fragments should not be outlined even in cold code"
    );

    // Even with larger repeated blocks containing an earlier `__aun_out_0` call, a second
    // outline pass must never pull `call __aun_out_0` inside another `__aun_out_*` helper.
    let nested_asm = "\
f1:
    ld a, (0xC000)
    add a, 0x05
    ld d, a
    ld e, 0x01
    call _ext_a
    ld (0xC001), a
    add a, 0x02
    ld (0xC002), a
    ret
f2:
    ld a, (0xC000)
    add a, 0x05
    ld d, a
    ld e, 0x01
    call _ext_a
    ld (0xC001), a
    add a, 0x02
    ld (0xC002), a
    ret
f3:
    ld a, (0xC000)
    add a, 0x05
    ld d, a
    ld e, 0x01
    call _ext_a
    ld (0xC001), a
    add a, 0x02
    ld (0xC002), a
    ret
";
    let mut nested_items = parse_zilog_to_lir(nested_asm);
    outline_lir(&mut nested_items);
    let mut in_helper = false;
    for it in &nested_items {
        match it {
            LirItem::Label(l) => in_helper = l.starts_with("__aun_out_"),
            LirItem::Inst(LirInst::Call { target, .. }) if in_helper => {
                assert!(
                    !target.starts_with("__aun_out_"),
                    "outlined helper must not call another __aun_out_* helper: {target}"
                );
            }
            _ => {}
        }
    }
}

#[test]
fn skips_large_loops_across_intra_fn_labels_outlines_only_cold_and_skips_4b_pairs() {
    // Large repeated sequence inside a loop containing intra-function `_cmp_0` / `_sk_0`
    // labels must NOT be outlined, while cold occurrences in separate functions outline cleanly.
    let mixed_asm = "\
hot_loop:
hot_loop_bb0:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
hot_loop_cmp_0:
    ld (ix + 1), l
    ld (ix + 2), h
hot_loop_sk_0:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    djnz hot_loop_bb0
    ret
cold_x:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ret
cold_y:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ld a, 1
    ret
";
    let mut mixed_items = parse_zilog_to_lir(mixed_asm);
    let helpers = outline_lir(&mut mixed_items);
    assert_eq!(helpers, 1);
    let text = crate::lir::format_zilog_lir(&mixed_items);
    let outlined_calls: usize = mixed_items
        .iter()
        .filter(|it| matches!(it, LirItem::Inst(LirInst::Call { target, .. } | LirInst::Jp { target, .. }) if target == "__aun_out_0"))
        .count();
    let fallthroughs = usize::from(text.contains("cold_x:\n__aun_out_0:"));
    assert_eq!(
        outlined_calls + fallthroughs,
        2,
        "only cold occurrences (cold_x, cold_y) should be outlined; loop body untouched:\n{text}"
    );

    // Tiny 4-byte `srl h; rr l` repeated outside any loop must NOT be outlined.
    let mut tiny_asm = String::from("shifts:\n");
    for sep in ["inc a", "inc b", "inc c", "inc d", "inc e", "dec a"] {
        tiny_asm.push_str("    srl h\n    rr l\n");
        tiny_asm.push_str(&format!("    {sep}\n"));
    }
    tiny_asm.push_str("    ret\n");
    let mut tiny_items = parse_zilog_to_lir(&tiny_asm);
    assert_eq!(
        outline_lir(&mut tiny_items),
        0,
        "tiny <= 9B fragments should never be outlined"
    );
}

#[test]
fn propagates_loop_hot_along_call_and_tail_jp_edges_while_outlining_cold() {
    let asm = "\
physics_step_frame:
    ld b, 4
physics_step_frame_bb0:
    call step_ball_substep
    djnz physics_step_frame_bb0
    ret
step_ball_substep:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    call sync_ball_px
    jp collide_hull
sync_ball_px:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ret
collide_hull:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ret
cold_init_a:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ret
cold_init_b:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ld a, 1
    ret
";
    let mut items = parse_zilog_to_lir(asm);
    let helpers = outline_lir(&mut items);
    assert_eq!(helpers, 1, "only cold duplicates should outline");
    let text = crate::lir::format_zilog_lir(&items);
    let outlined_calls: usize = items
        .iter()
        .filter(|it| {
            matches!(
                it,
                LirItem::Inst(LirInst::Call { target, .. } | LirInst::Jp { target, .. })
                    if target == "__aun_out_0"
            )
        })
        .count();
    let fallthroughs = usize::from(text.contains("cold_init_a:\n__aun_out_0:"));
    assert_eq!(
        outlined_calls + fallthroughs,
        2,
        "loop-hot callees must not outline, only cold_init_a/b:\n{text}"
    );
}

#[test]
fn forbidden_calls_prevents_outlining_and_tail_collapsing_stack_arg_extern() {
    let asm = "\
stage_a:
    ld a, 5
    push af
    inc sp
    ld hl, 0xEC00
    call _stack_callee
    ld a, (0xC000)
    or a
    ld b, 1
    ld c, 2
    ld d, 3
    ret
stage_b:
    ld a, 5
    push af
    inc sp
    ld hl, 0xEC00
    call _stack_callee
    ld a, (0xC000)
    or a
    ld b, 1
    ld c, 2
    ld d, 3
    ret
tail_caller:
    call _stack_callee
    ret
";
    let mut items = parse_zilog_to_lir(asm);
    let mut forbidden = HashSet::new();
    forbidden.insert("_stack_callee".to_string());
    outline_lir_with_forbidden_calls(&mut items, &forbidden);
    let mut cur_in_helper = false;
    let mut in_helper = false;
    for it in &items {
        if let LirItem::Label(l) = it {
            cur_in_helper = l.starts_with("__aun_out_");
        } else if cur_in_helper
            && matches!(
                it,
                LirItem::Inst(LirInst::Call { target, .. } | LirInst::Jp { target, .. })
                    if target == "_stack_callee"
            )
        {
            in_helper = true;
        }
    }
    assert!(
        !in_helper,
        "outlined helpers must not contain call/jp to stack-arg callee:\n{items:?}"
    );
    let tail_preserved = items.windows(2).any(|w| {
        matches!(
            (&w[0], &w[1]),
            (
                LirItem::Inst(LirInst::Call { target, .. }),
                LirItem::Inst(LirInst::Ret(None))
            ) if target == "_stack_callee"
        )
    });
    assert!(
        tail_preserved,
        "stack-arg call followed by ret must not tail-collapse to jp:\n{items:?}"
    );
}

#[test]
fn main_event_loop_retains_cold_outlining_while_inner_loop_stays_hot() {
    let asm = "\
main:
    jr main_loop
main_loop:
    call _hw_vsync
    ld b, 4
main_inner:
    call inner_hot
    djnz main_inner
    call ui_screen_a
    call ui_screen_b
    jp main_loop
inner_hot:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ret
ui_screen_a:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ret
ui_screen_b:
    ld l, (ix + 1)
    ld h, (ix + 2)
    inc hl
    inc hl
    ld (ix + 1), l
    ld (ix + 2), h
    ld a, 1
    ret
";
    let mut items = parse_zilog_to_lir(asm);
    let helpers = outline_lir(&mut items);
    assert_eq!(
        helpers, 1,
        "cold ui handlers must outline even from main event loop"
    );
    let text = crate::lir::format_zilog_lir(&items);
    let outlined_calls: usize = items
        .iter()
        .filter(|it| {
            matches!(
                it,
                LirItem::Inst(LirInst::Call { target, .. } | LirInst::Jp { target, .. })
                    if target == "__aun_out_0"
            )
        })
        .count();
    let fallthroughs = usize::from(text.contains("ui_screen_a:\n__aun_out_0:"));
    assert_eq!(
        outlined_calls + fallthroughs,
        2,
        "only ui_screen_a and ui_screen_b should outline; inner_hot stays hot:\n{text}"
    );
}

#[test]
fn issue60_backward_tail_ret_jump_does_not_mark_cold_branches_in_loop() {
    // A shared early-return label (`fn_ret_0`) placed before cold branches (from
    // `merge_ret_tails`) creates a backward `jp fn_ret_0` with no path back to the jump,
    // so intervening cold branches must remain outlinable.
    let asm = "\
fn_tail:
    ld a, (0xC000)
    or a
    jr z, fn_tail_branch_b
fn_tail_ret:
    ret
fn_tail_branch_b:
    ld l, (ix + 2)
    ld h, (ix + 3)
    ld a, (ix + 4)
    ld b, 0x55
    ld (0xC001), a
    jp fn_tail_ret
other_cold:
    ld l, (ix + 2)
    ld h, (ix + 3)
    ld a, (ix + 4)
    ld b, 0x55
    ld (0xC002), a
    ret
";
    let mut items = parse_zilog_to_lir(asm);
    let helpers = outline_lir(&mut items);
    assert_eq!(
        helpers, 1,
        "backward jump to shared ret must not poison cold outliner:\n{items:?}"
    );
}

#[test]
fn shares_identical_cold_epilogue_across_functions() {
    let asm = "\
fn_a:
    ld a, (0xC000)
    ld (0xC010), a
    call leave_crit
    pop ix
    ret
fn_b:
    ld a, (0xC001)
    ld (0xC011), a
    call leave_crit
    pop ix
    ret
";
    let mut items = parse_zilog_to_lir(asm);
    let merged = merge_shared_tails(&mut items, &HashSet::new(), None);
    assert_eq!(merged, 1, "{items:?}");
    let text = crate::lir::format_zilog_lir(&items);
    assert!(text.contains("jp fn_b_tail9500"), "{text}");
    assert_eq!(text.matches("call leave_crit").count(), 1, "{text}");
    let bytes: usize = items.iter().map(LirItem::byte_len).sum();
    let orig: usize = parse_zilog_to_lir(asm).iter().map(LirItem::byte_len).sum();
    assert_eq!(orig - bytes, 3, "6B epilogue replaced by a 3B jp:\n{text}");
}

#[test]
fn keeps_shared_tail_copies_in_hot_code() {
    // `hot_fn` is called from a loop, so rewriting its copy would add a `jp` per call;
    // `cold_fn`'s copy is the one rewritten instead.
    let asm = "\
main_like:
    ld b, 4
main_like_bb1:
    call hot_fn
    djnz main_like_bb1
    ret
hot_fn:
    ld a, (0xC000)
    ld (0xC010), a
    call leave_crit
    pop ix
    ret
cold_fn:
    ld a, (0xC001)
    ld (0xC011), a
    call leave_crit
    pop ix
    ret
";
    let mut items = parse_zilog_to_lir(asm);
    assert_eq!(merge_shared_tails(&mut items, &HashSet::new(), None), 1);
    let text = crate::lir::format_zilog_lir(&items);
    assert!(text.contains("jp hot_fn_tail9500"), "{text}");

    // With both copies hot, nothing is rewritten.
    let asm_hot = asm
        .replace("    ret\ncold_fn:", "    call cold_fn\n    ret\ncold_fn:")
        .replace("    call hot_fn\n", "    call hot_fn\n    call cold_fn\n");
    let mut items = parse_zilog_to_lir(&asm_hot);
    assert_eq!(
        merge_shared_tails(&mut items, &HashSet::new(), None),
        0,
        "{items:?}"
    );
}

#[test]
fn event_loop_with_out_of_line_branch_keeps_only_inner_loop_hot() {
    // The outer back edge is laid out before a scene-transition branch.
    // The inner loop must not absorb that outer cycle when walking the CFG.
    let src = r#"main:
main_bb0:
 call tick
 ld a, (0x9000)
 or a
 jp z, main_bb4
 ld b, 4
main_bb1:
 call compute
 djnz main_bb1
main_bb2:
 jp main_bb0
main_bb4:
 call reset
 jp main_bb2
tick:
 ret
reset:
 ret
compute:
 ret
"#;
    let items = parse_zilog_to_lir(src);
    let hot = analyze_hotness(&items);
    for name in ["tick", "reset"] {
        let f = hot.fn_names.iter().position(|n| n == name).unwrap();
        assert!(
            !hot.loop_hot[f],
            "{name} is an event-loop callee, not an inner-loop callee"
        );
    }
    let f = hot.fn_names.iter().position(|n| n == "compute").unwrap();
    assert!(hot.loop_hot[f], "inner counted loop must stay hot");
}

#[test]
fn bounded_main_loop_with_external_call_stays_hot() {
    let src = r#"main:
 ld b, 4
main_bb0:
 call _write_pixel
 call compute
 djnz main_bb0
 ret
compute:
 ret
"#;
    let items = parse_zilog_to_lir(src);
    let hot = analyze_hotness(&items);
    let f = hot.fn_names.iter().position(|n| n == "compute").unwrap();
    assert!(
        hot.loop_hot[f],
        "an external call does not make a bounded loop an event loop"
    );
}

#[test]
fn header_tested_main_loop_with_external_call_stays_hot() {
    let src = r#"main:
main_bb0:
 ld a, (0x9000)
 or a
 jp z, main_bb2
 call _write_pixel
 call compute
 jp main_bb0
main_bb2:
 ret
compute:
 ret
"#;
    let items = parse_zilog_to_lir(src);
    let hot = analyze_hotness(&items);
    let f = hot.fn_names.iter().position(|n| n == "compute").unwrap();
    assert!(hot.loop_hot[f], "header-tested computation must stay hot");
}

#[test]
fn computation_loop_header_can_be_laid_out_after_its_latch() {
    let src = r#"main:
 ld b, 4
 jp main_bb2
main_bb1:
 call compute
 djnz main_bb2
 ret
main_bb2:
 ld a, (0x9000)
 or a
 jp nz, main_bb1
 ret
compute:
 ret
"#;
    let items = parse_zilog_to_lir(src);
    let hot = analyze_hotness(&items);
    let f = hot.fn_names.iter().position(|n| n == "compute").unwrap();
    assert!(
        hot.loop_hot[f],
        "natural back edges need not be textual backward branches"
    );
}

#[test]
fn event_loop_continue_edges_share_one_region() {
    let src = r#"main:
main_bb0:
    call tick
    ld a, (0x9000)
    or a
    jp z, main_bb2
    call reset
    jp main_bb0
main_bb2:
    call scene
    jp main_bb0
tick:
    ret
reset:
    ret
scene:
    ret
"#;
    let items = parse_zilog_to_lir(src);
    let hot = analyze_hotness(&items);
    for name in ["tick", "reset", "scene"] {
        let f = hot.fn_names.iter().position(|n| n == name).unwrap();
        assert!(
            !hot.loop_hot[f],
            "{name}: continue arms belong to one event loop"
        );
    }
}

#[test]
fn out_of_line_loop_stub_marks_callee_loop_hot() {
    // The call sits in a stub laid out after the loop's `djnz` that jumps back into the
    // loop; its callee must count as loop-hot even though the call is outside the
    // textual `[header, back edge]` span.
    let asm = "\
isr:
    ld b, 9
isr_bb1:
    ld a, (hl)
    or a
    jp nz, __scan_cold_save_isr_1
isr_bb2:
    inc hl
    djnz isr_bb1
    jr isr_bb3
__scan_cold_save_isr_1:
    push bc
    call step
    pop bc
__scan_reenter_isr_1:
    jr isr_bb2
isr_bb3:
    ret
step:
    ld a, 1
    ret
";
    let items = parse_zilog_to_lir(asm);
    let hot = analyze_hotness(&items);
    let step = hot.fn_names.iter().position(|n| n == "step").unwrap();
    assert!(
        hot.loop_hot[step],
        "callee of out-of-line loop stub must be loop-hot"
    );
}

#[test]
fn parameterized_outlining_hoists_differing_immediate_loads() {
    // The three copies differ only in the immediate loaded into A mid-sequence. A is not
    // touched before that load, so it stays at each call site and one helper is shared.
    let body = |imm: &str| {
        format!(
            "    ld e, (hl)\n    inc hl\n    ld a, {imm}\n    add a, e\n    ld (0xC000), a\n    ld (0xC002), hl\n    ret\n"
        )
    };
    let asm = format!(
        "fn_a:\n{}fn_b:\n{}fn_c:\n{}",
        body("0x11"),
        body("0x22"),
        body("0x33")
    );
    let mut items = parse_zilog_to_lir(&asm);
    let orig: usize = items.iter().map(LirItem::byte_len).sum();
    assert_eq!(outline_lir(&mut items), 1);
    let text = crate::lir::format_zilog_lir(&items);
    for imm in ["0x11", "0x22", "0x33"] {
        assert!(
            text.contains(&format!("ld a, {imm}")),
            "{imm} must stay at its call site:\n{text}"
        );
    }
    let helper = text
        .split("__aun_out_0:")
        .nth(1)
        .expect("helper emitted")
        .split("ret\n")
        .next()
        .unwrap();
    assert!(
        !helper.contains("ld a,"),
        "hoisted loads must not be in the helper:\n{text}"
    );
    assert!(
        helper.contains("ld e, (hl)") && helper.contains("add a, e"),
        "{text}"
    );
    let now: usize = items.iter().map(LirItem::byte_len).sum();
    assert!(now < orig, "expected a size win ({orig} -> {now}):\n{text}");
}

#[test]
fn param_window_key_refuses_hoisting_past_a_use_of_the_register() {
    // `ld e, a` reads A before `ld a, 0x05`, so the load cannot move to the window start.
    let items = parse_zilog_to_lir("    ld e, a\n    ld a, 0x05\n    add a, e\n");
    let insts: Vec<LirInst> = items
        .into_iter()
        .filter_map(|it| match it {
            LirItem::Inst(i) => Some(i),
            _ => None,
        })
        .collect();
    assert!(param_window_key(&insts).is_none());
    // A leading immediate load is just an exact sub-window; nothing to parameterize.
    let items = parse_zilog_to_lir("    ld a, 0x05\n    add a, e\n    ld (0xC000), a\n");
    let insts: Vec<LirInst> = items
        .into_iter()
        .filter_map(|it| match it {
            LirItem::Inst(i) => Some(i),
            _ => None,
        })
        .collect();
    assert!(param_window_key(&insts).is_none());
}

#[test]
fn issue92_superopt_after_outliner_preserves_cross_site_outlining() {
    // Both functions share an identical 11-byte sequence, but `d` is dead after `fn_a`
    // and live after `fn_b`. Running superopt first rewrites only `fn_a` (`ld d, c; ld a, 3;
    // sub d` -> `ld a, 3; sub c`), breaking sequence identity for the outliner. Running
    // outliner first keeps the helper and shrinks total size.
    let asm = "\
fn_a:
    ld d, c
    ld a, 0x03
    sub d
    ld (0xC000), a
    ld a, 0x05
    ld (0xC001), a
    ld (0xC002), a
    ret ; @live=a
fn_b:
    ld d, c
    ld a, 0x03
    sub d
    ld (0xC000), a
    ld a, 0x05
    ld (0xC001), a
    ld (0xC003), a
    ret ; @live=a,d
";
    let mut items_before = parse_zilog_to_lir(asm);
    let mut annots_before = crate::superopt::parse_annotations(asm);
    crate::superopt::optimize_lir(&mut items_before, &mut annots_before);
    let helpers_before = outline_lir(&mut items_before);

    let mut items_after = parse_zilog_to_lir(asm);
    let mut annots_after = crate::superopt::parse_annotations(asm);
    let helpers_after = outline_lir_with_options_and_annots(
        &mut items_after,
        &HashSet::new(),
        "__aun_out_",
        Some(&mut annots_after),
    );
    crate::superopt::optimize_lir(&mut items_after, &mut annots_after);

    assert_eq!(helpers_before, 0, "superopt-first diverges the two sites");
    assert_eq!(
        helpers_after, 1,
        "outliner-first preserves cross-site outlining"
    );
    let bytes_before: usize = items_before.iter().map(LirItem::byte_len).sum();
    let bytes_after: usize = items_after.iter().map(LirItem::byte_len).sum();
    assert!(
        bytes_after < bytes_before,
        "expected outliner-first ({bytes_after} B) < superopt-first ({bytes_before} B)"
    );
}

#[test]
fn issue92_merge_shared_tails_merges_live_annotations_for_superopt() {
    // `fn_a` leaves `d` dead on return, while `fn_b` keeps `d` live. After cross-jumping
    // merges their identical tails, the kept `ret` must carry the union `@live=a,d` so
    // superopt does not drop `ld d, c` and corrupt `fn_b`'s return state.
    let asm = "\
fn_a:
    ld b, 0x01
    ld d, c
    ld a, 0x03
    sub d
    ld (0xC000), a
    ret ; @live=a
fn_b:
    ld b, 0x02
    ld d, c
    ld a, 0x03
    sub d
    ld (0xC000), a
    ret ; @live=a,d
";
    let mut items = parse_zilog_to_lir(asm);
    let mut annots = crate::superopt::parse_annotations(asm);
    let merged = merge_shared_tails(&mut items, &HashSet::new(), Some(&mut annots));
    assert_eq!(merged, 1);
    let rewrites = crate::superopt::optimize_lir(&mut items, &mut annots);
    let text = crate::lir::format_zilog_lir(&items);
    assert_eq!(
        rewrites, 0,
        "superopt must not clobber D live in fn_b across shared tail:\n{text}"
    );
    assert!(
        text.contains("ld d, c"),
        "ld d, c must be preserved:\n{text}"
    );
}

#[test]
fn parameterized_outlining_unifies_imm_mem_and_reg_hoisted_loads() {
    // Three cold call sites share the same body (`ld e, (hl); inc hl; add a, e; ld (0xC000), a;
    // ld (0xC002), hl`) while loading `a` from different sources: immediate, `(ix + d)`, and `b`.
    let asm = "\
fn_a:
    ld e, (hl)
    inc hl
    ld a, 0x11
    add a, e
    ld (0xC000), a
    ld (0xC002), hl
    ret
fn_b:
    ld e, (hl)
    inc hl
    ld a, (ix + 4)
    add a, e
    ld (0xC000), a
    ld (0xC002), hl
    ret
fn_c:
    ld e, (hl)
    inc hl
    ld a, b
    add a, e
    ld (0xC000), a
    ld (0xC002), hl
    ret
";
    let mut items = parse_zilog_to_lir(asm);
    let helpers = outline_lir(&mut items);
    let text = crate::lir::format_zilog_lir(&items);
    assert_eq!(
        helpers, 1,
        "expected 1 shared helper across imm/(ix+d)/reg loads:\n{text}"
    );
    assert!(
        text.contains("ld a, 0x11\n    jp __aun_out_0")
            || text.contains("ld a, 0x11\n__aun_out_0:"),
        "{text}"
    );
    assert!(
        text.contains("ld a, (ix + 4)\n    jp __aun_out_0")
            || text.contains("ld a, (ix + 4)\n__aun_out_0:"),
        "{text}"
    );
    assert!(
        text.contains("ld a, b\n    jp __aun_out_0") || text.contains("ld a, b\n__aun_out_0:"),
        "{text}"
    );
}

#[test]
fn parameterized_outlining_sinks_differing_stores_and_reg_copies() {
    // Three cold sites share the same computation + trailing `inc b; inc b` while storing `a`
    // into different destinations (`(0xC010)`, `(ix + 6)`, and `c`) before the trailing `inc b`s.
    let asm = "\
fn_a:
    add a, e
    ld e, (hl)
    inc hl
    add a, e
    ld (0xC010), a
    inc b
    inc b
    inc b
    ret
fn_b:
    add a, e
    ld e, (hl)
    inc hl
    add a, e
    ld (ix + 6), a
    inc b
    inc b
    inc b
    ret
fn_c:
    add a, e
    ld e, (hl)
    inc hl
    add a, e
    ld c, a
    inc b
    inc b
    inc b
    ret
";
    let mut items = parse_zilog_to_lir(asm);
    let helpers = outline_lir(&mut items);
    let text = crate::lir::format_zilog_lir(&items);
    assert_eq!(
        helpers, 1,
        "expected 1 shared helper with sunk stores/copies:\n{text}"
    );
    assert!(
        text.contains("call __aun_out_0\n    ld (0xC010), a"),
        "{text}"
    );
    assert!(
        text.contains("call __aun_out_0\n    ld (ix + 6), a"),
        "{text}"
    );
    assert!(text.contains("call __aun_out_0\n    ld c, a"), "{text}");
}

#[test]
fn param_window_key_respects_memory_and_reg_dependencies() {
    let parse_insts = |asm: &str| -> Vec<LirInst> {
        parse_zilog_to_lir(asm)
            .into_iter()
            .filter_map(|it| match it {
                LirItem::Inst(i) => Some(i),
                _ => None,
            })
            .collect()
    };
    // Memory load must NOT hoist past a memory write (`ld (0xC000), a`).
    let mem_waw = parse_insts("ld (0xC000), a\nld c, (ix + 4)\nadd a, c");
    assert!(param_window_key(&mem_waw).is_none());

    // Memory store must NOT sink past a subsequent memory read (`ld e, (hl)`).
    let store_raw = parse_insts("add a, b\nld (0xC000), a\nld e, (hl)");
    assert!(param_window_key(&store_raw).is_none());

    // Memory store must NOT sink past an instruction that overwrites its source register (`inc a`).
    let store_war = parse_insts("add a, b\nld (0xC000), a\ninc a");
    assert!(param_window_key(&store_war).is_none());

    // Reg-to-reg copy must NOT hoist past an instruction that overwrites its source (`inc b`).
    let copy_raw = parse_insts("inc b\nld a, b\nadd a, c");
    assert!(param_window_key(&copy_raw).is_none());
}

#[test]
fn issue134_invariant_leading_mem_load_stays_in_helper_while_varying_imm_hoists() {
    // Issue #134: When every call site loads the same memory address into HL before a
    // varying `ld de, imm`, `ld hl, (0xC000)` must stay inside the outlined helper while
    // only `ld de, imm` is hoisted to each call site.
    let src = "\
tick_a:
    ld hl, (0xC000)
    ld de, 0x0030
    or a
    sbc hl, de
    ld a, l
    jr c, tick_a_1
    ld hl, (0xC000)
    ld de, 0x0030
    or a
    sbc hl, de
    srl h
    rr l
    srl h
    rr l
    ld a, l
tick_a_1:
    ld hl, (0xC000)
    ld de, 0x00E0
    or a
    sbc hl, de
    ld a, l
    jr c, tick_a_2
    ld hl, (0xC000)
    ld de, 0x00E0
    or a
    sbc hl, de
    srl h
    rr l
    srl h
    rr l
    ld a, l
tick_a_2:
    ld hl, (0xC000)
    ld de, 0x01A0
    or a
    sbc hl, de
    ld a, l
    jr c, tick_a_3
    ld hl, (0xC000)
    ld de, 0x01A0
    or a
    sbc hl, de
    srl h
    rr l
    srl h
    rr l
    ld a, l
tick_a_3:
    ld hl, (0xC000)
    ld de, 0x0240
    or a
    sbc hl, de
    ld a, l
    ret c
    ld hl, (0xC000)
    ld de, 0x0240
    or a
    sbc hl, de
    srl h
    rr l
    srl h
    rr l
    ld a, l
    ret
";
    let mut items = parse_zilog_to_lir(src);
    let helpers = outline_lir(&mut items);
    let out = crate::lir::format_zilog_lir(&items);
    assert!(
        helpers >= 2,
        "expected both the shift helper and the 7 B compare helper to be outlined:\n{out}"
    );
    let mem_loads = out.matches("ld hl, (0xC000)").count();
    assert_eq!(
        mem_loads, 2,
        "invariant `ld hl, (0xC000)` must live inside the two helpers rather than being hoisted to all 6 call sites:\n{out}"
    );
}

#[test]
fn layout_fallthrough_units_eliminates_tail_jumps_across_functions() {
    let asm = "\
entry_fn:
    call fn_a
    ret
fn_b:
    inc a
    ret
fn_a:
    add a, b
    jp fn_b
";
    let mut items = parse_zilog_to_lir(asm);
    let eliminated = layout_fallthrough_units(&mut items, None);
    let out = crate::lir::format_zilog_lir(&items);
    assert_eq!(eliminated, 1, "expected fn_a -> fn_b fallthrough:\n{out}");
    assert!(
        !out.contains("jp fn_b"),
        "trailing `jp fn_b` should be eliminated by fallthrough layout:\n{out}"
    );
    let pos_a = out.find("fn_a:").unwrap();
    let pos_b = out.find("fn_b:").unwrap();
    assert!(pos_a < pos_b, "fn_a must precede fn_b:\n{out}");
}

#[test]
fn issue201_tail_calls_after_stack_arg_extern_and_outlined_helpers() {
    let asm = "\
s5b_check_crescendo:
    ld a, 0x7A
    push af
    inc sp
    call _physics_spawn_particles
    ld a, 0x08
    call stage_common_set_event
    ld a, 0x08
    call sfx_play
    ret

stage_common_start_fever:
    ld a, 0x08
    call sfx_play
    call __aun_out_3
    ret
";
    let mut items = parse_zilog_to_lir(asm);
    let mut forbidden = HashSet::new();
    forbidden.insert("_physics_spawn_particles".to_string());
    collapse_tail_calls_lir(&mut items, &forbidden, None);
    let out = crate::lir::format_zilog_lir(&items);
    assert!(
        out.contains("jp sfx_play") && !out.contains("call sfx_play\n    ret"),
        "issue #201(b): final call after callee-cleanup stack-arg call must become jp:\n{out}"
    );
    assert!(
        out.contains("jp __aun_out_3") && !out.contains("call __aun_out_3"),
        "issue #201(a): trailing call to outlined helper must become jp:\n{out}"
    );
}

#[test]
fn issue308_size_mode_outlines_short_call_setups_in_loop_called_fn() {
    // `tvram_update` is called from a loop in `main_loop` and contains repeated 5B
    // `ld c, 0x04; call put_str` setups. Speed mode skips it; `--opt=size` outlines it.
    let asm = "\
main_loop:
    call tvram_update
    jr main_loop
tvram_update:
    ld de, __aun_str_0
    ld a, 0x01
    ld c, 0x04
    call put_str
    ld de, __aun_str_1
    ld a, 0x02
    ld c, 0x04
    call put_str
    ld de, __aun_str_2
    ld a, 0x03
    ld c, 0x04
    call put_str
    ld de, __aun_str_3
    ld a, 0x04
    ld c, 0x04
    call put_str
    ld de, __aun_str_4
    ld a, 0x05
    ld c, 0x04
    call put_str
    ret
";
    let mut speed_items = parse_zilog_to_lir(asm);
    assert_eq!(
        outline_lir(&mut speed_items),
        0,
        "speed mode should not outline loop-called callee"
    );

    let mut size_items = parse_zilog_to_lir(asm);
    let helpers = outline_lir_with_goal_and_annots(
        &mut size_items,
        &HashSet::new(),
        "__aun_out_",
        None,
        true,
        &HashSet::new(),
    );
    let out = crate::lir::format_zilog_lir(&size_items);
    assert!(
        helpers >= 1 && out.contains("__aun_out_0:") && out.contains("jp put_str"),
        "issue #308: --opt=size should outline 5B `ld c, 0x04; call put_str` into tail-jumped helper:\n{out}"
    );
}

#[test]
fn issue564_skips_outlining_in_speed_budget_and_bcd_runtime_fns() {
    let mut prog = aun_ir::IrProgram {
        opt_goal: aun_ir::OptGoal::Size,
        ..Default::default()
    };
    let make_stub = |id: u32, name: &str, is_hot: bool, budget: Option<(Option<String>, u32)>| {
        aun_ir::IrFunction {
            id,
            name: name.to_string(),
            is_pub: true,
            inline_hint: aun_ir::InlineHint::default(),
            is_hot,
            param_count: 0,
            locals: Vec::new(),
            ret_ty: aun_ir::IrType::Unit,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: budget,
            loop_bounds: HashMap::new(),
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            blocks: Vec::new(),
            next_val: 0,
            ..Default::default()
        }
    };
    prog.functions
        .push(make_stub(0, "Game::Play::s3_speed", false, None));
    prog.functions[0].opt_goal = Some(aun_ir::OptGoal::Speed);
    prog.functions.push(make_stub(
        1,
        "step_spring",
        false,
        Some((Some("frame".to_string()), 2500)),
    ));
    prog.functions
        .push(make_stub(2, "cold_size_fn", false, None));

    let asm = "\
Game__Play__s3_speed:
    ld h, 0x00
    add hl, hl
    add hl, de
    ld e, (hl)
    inc hl
    ld d, (hl)
    ld h, 0x00
    add hl, hl
    add hl, de
    ld e, (hl)
    inc hl
    ld d, (hl)
    ld h, 0x00
    add hl, hl
    add hl, de
    ld e, (hl)
    inc hl
    ld d, (hl)
    ret

step_spring:
    ld de, 0x0004
    add hl, de
    ex de, hl
    ld hl, 0x0008
    or a
    sbc hl, de
    ld de, 0x0004
    add hl, de
    ex de, hl
    ld hl, 0x0008
    or a
    sbc hl, de
    ld de, 0x0004
    add hl, de
    ex de, hl
    ld hl, 0x0008
    or a
    sbc hl, de
    ret

__aun_bcd_add_10_sat:
    ld a, (bc)
    adc a, (hl)
    daa
    ld (de), a
    inc hl
    inc bc
    inc de
    ld a, (bc)
    adc a, (hl)
    daa
    ld (de), a
    inc hl
    inc bc
    inc de
    ld a, (bc)
    adc a, (hl)
    daa
    ld (de), a
    inc hl
    inc bc
    inc de
    ret

cold_size_fn:
    ld hl, 0x1234
    ld de, 0x5678
    add hl, de
    ld (0xC000), hl
    ld hl, 0x1234
    ld de, 0x5678
    add hl, de
    ld (0xC000), hl
    ld hl, 0x1234
    ld de, 0x5678
    add hl, de
    ld (0xC000), hl
    ret
";
    let mut items = parse_zilog_to_lir(asm);
    let helpers = outline_lir_for_program(&prog, &mut items, &HashSet::new(), "__aun_out_", None);
    let out = crate::lir::format_zilog_lir(&items);
    let extract = |label: &str| -> String {
        out.lines()
            .skip_while(|l| l.trim() != label)
            .skip(1)
            .take_while(|l| !l.trim().ends_with(':'))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert!(
        helpers >= 1 && extract("cold_size_fn:").contains("__aun_out_"),
        "cold size-mode function should still be outlined:\n{out}"
    );
    assert!(
        !extract("Game__Play__s3_speed:").contains("__aun_out_"),
        "issue #564: [opt] speed function must not be outlined:\n{out}"
    );
    assert!(
        !extract("step_spring:").contains("__aun_out_"),
        "issue #564: #[budget] function must not be outlined:\n{out}"
    );
    assert!(
        !extract("__aun_bcd_add_10_sat:").contains("__aun_out_"),
        "issue #564: BCD runtime helper must not be outlined:\n{out}"
    );
}

#[test]
fn issue582_skips_4byte_micro_outlining_under_size_mode() {
    // 4-byte non-call fragments (`sub 0x01; adc a, 0x00` and `ld a, (0xEF9E); or a`) save only
    // 1 byte per call site while adding +27 T (`call` + `ret`). Even repeated 8 times under
    // `OptGoal::Size`, they must stay inline.
    let mut asm = String::new();
    for i in 0..8u16 {
        let dst = 0xEF00u16 + i;
        asm.push_str(&format!(
            "s5a_dec_{i}:\n    ld a, (0xEF9E)\n    or a\n    jr z, s5a_dec_{i}_skip\n    sub 0x01\n    adc a, 0x00\n    ld (0x{dst:04X}), a\ns5a_dec_{i}_skip:\n    ret\n"
        ));
    }
    let mut items = parse_zilog_to_lir(&asm);
    let helpers = outline_lir_with_goal_and_annots(
        &mut items,
        &HashSet::new(),
        "__aun_out_",
        None,
        true,
        &HashSet::new(),
    );
    let out = crate::lir::format_zilog_lir(&items);
    assert_eq!(
        helpers, 0,
        "issue #582: 4-byte non-call fragments must not be outlined under size_mode:\n{out}"
    );
    assert!(
        !out.contains("__aun_out_"),
        "issue #582: expected no __aun_out_ helpers:\n{out}"
    );
}

#[test]
fn issue648_skips_6byte_non_call_and_inline_always_outlining() {
    // 6-byte non-call fragments (`s5a_dec3` saturating decrement, bool-to-reg, index-pair load)
    // save only 3 B/site while paying +27 T (`call` + `ret`) and must not be outlined in either
    // speed or size mode.
    let asm = "\
s5a_dec3:
    ld a, (hl)
    sub 0x01
    adc a, 0x00
    ld (hl), a
    inc hl
    ld a, (hl)
    sub 0x01
    adc a, 0x00
    ld (hl), a
    inc hl
    ld a, (hl)
    sub 0x01
    adc a, 0x00
    ld (hl), a
    ret
s5a_dec_other:
    ld hl, 0xEF20
    ld a, (hl)
    sub 0x01
    adc a, 0x00
    ld (hl), a
    ret
s5a_pairs:
    ld l, (ix + 5)
    ld h, (ix + 6)
    ld (0xC000), hl
    ld l, (ix + 5)
    ld h, (ix + 6)
    ld (0xC002), hl
    ld l, (ix + 5)
    ld h, (ix + 6)
    ld (0xC004), hl
    ld l, (ix + 5)
    ld h, (ix + 6)
    ld (0xC006), hl
    ret
";
    for size_mode in [false, true] {
        let mut items = parse_zilog_to_lir(asm);
        let helpers = outline_lir_with_goal_and_annots(
            &mut items,
            &HashSet::new(),
            "__aun_out_",
            None,
            size_mode,
            &HashSet::new(),
        );
        let out = crate::lir::format_zilog_lir(&items);
        if size_mode {
            // #865: `sat_dec_hl` (`ld a, (hl); sub 0x01; adc a, 0x00; ld (hl), a`) is an
            // explicitly allowed size-mode idiom (1 helper), while generic 6-byte non-call
            // fragments (`s5a_pairs`) must still remain inline (#648).
            assert_eq!(
                helpers, 1,
                "issue #648/#865: only sat_dec_hl idiom should outline under size_mode=true:\n{out}"
            );
            let pairs = out.split("s5a_pairs:").nth(1).unwrap_or("");
            assert!(
                !pairs.contains("__aun_out_"),
                "issue #648: generic 6-byte non-call fragments in s5a_pairs must not outline:\n{out}"
            );
        } else {
            assert_eq!(
                helpers, 0,
                "issue #648: 6-byte non-call fragments must not outline (size_mode=false):\n{out}"
            );
        }
    }

    // Short (< 10 B) non-call fragments in a loop-called (`loop_hot`) callee stay inline under
    // size mode so inner-loop callees do not pay +27 T per iteration for 7-9 B helpers.
    let loop_callee_asm = "\
outer_loop:
outer_loop_bb0:
    call hot_callee
    djnz outer_loop_bb0
    ret
hot_callee:
    ld a, (hl)
    sub 0x01
    adc a, 0x00
    ld (hl), a
    inc hl
    ld (0xC000), a
    ld a, (hl)
    sub 0x01
    adc a, 0x00
    ld (hl), a
    inc hl
    ld (0xC001), a
    ld a, (hl)
    sub 0x01
    adc a, 0x00
    ld (hl), a
    inc hl
    ld (0xC002), a
    ret
";
    let mut lc_items = parse_zilog_to_lir(loop_callee_asm);
    let lc_helpers = outline_lir_with_goal_and_annots(
        &mut lc_items,
        &HashSet::new(),
        "__aun_out_",
        None,
        true,
        &HashSet::new(),
    );
    let lc_out = crate::lir::format_zilog_lir(&lc_items);
    assert_eq!(
        lc_helpers, 0,
        "issue #648: 7-byte non-call fragment in loop-called callee must not outline under size mode:\n{lc_out}"
    );

    // `#[inline(always)]` functions must be protected in `outline_lir_for_program`.
    let mut prog = aun_ir::IrProgram {
        opt_goal: aun_ir::OptGoal::Size,
        ..Default::default()
    };
    prog.functions.push(aun_ir::IrFunction {
        id: 0,
        name: "inline_always_fn".to_string(),
        is_pub: true,
        inline_hint: aun_ir::InlineHint::Always,
        is_hot: false,
        param_count: 0,
        locals: Vec::new(),
        ret_ty: aun_ir::IrType::Unit,
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        allow_regs: Vec::new(),
        requires_banks: Vec::new(),
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        branch_hints: HashMap::new(),
        unroll_hints: Default::default(),
        blocks: Vec::new(),
        next_val: 0,
        ..Default::default()
    });
    let ia_asm = "\
inline_always_fn:
    ld hl, 0x1234
    ld de, 0x5678
    add hl, de
    ld (0xC000), hl
    ld hl, 0x1234
    ld de, 0x5678
    add hl, de
    ld (0xC000), hl
    ld hl, 0x1234
    ld de, 0x5678
    add hl, de
    ld (0xC000), hl
    ret
";
    let mut ia_items = parse_zilog_to_lir(ia_asm);
    let ia_helpers =
        outline_lir_for_program(&prog, &mut ia_items, &HashSet::new(), "__aun_out_", None);
    assert_eq!(
        ia_helpers, 0,
        "issue #648: #[inline(always)] function must not be outlined"
    );
}

#[test]
fn issue802_reinlines_single_use_outliner_helper_and_skips_low_gain_loop_hot() {
    // 1. A single-use `__aun_out_*` helper (net +4 B, +27 T) must be re-inlined and deleted.
    let single_use = "\
caller:
    ld a, 0x01
    call __aun_out_7
    ret
__aun_out_7:
    ld a, b
    add a, 0x10
    ld l, a
    ld h, 0x00
    push ix
    pop de
    add hl, de
    ld a, (hl)
    or a
    ret
";
    let mut items = parse_zilog_to_lir(single_use);
    reinline_unprofitable_outliner_helpers(&mut items, "__aun_out_", None);
    let text = crate::lir::format_zilog_lir(&items);
    assert!(
        !text.contains("__aun_out_7"),
        "issue #802: single-use outliner helper must be re-inlined and removed:\n{text}"
    );
    assert!(
        text.contains("add a, 0x10") && text.contains("push ix"),
        "issue #802: helper body must be inlined at caller:\n{text}"
    );

    // 2. A 12 B fragment with 2 occurrences in a loop-hot callee saves only 5 B (< 9 B floor)
    // and must NOT be outlined even in size mode.
    let loop_hot_low_gain = "\
main:
    ld b, 4
main_bb0:
    call hot_step
    djnz main_bb0
    ret
hot_step:
    ld a, b
    add a, 0x10
    ld l, a
    ld h, 0x00
    push ix
    pop de
    add hl, de
    ld a, (hl)
    or a
    ld (0xC000), a
    ld a, b
    add a, 0x10
    ld l, a
    ld h, 0x00
    push ix
    pop de
    add hl, de
    ld a, (hl)
    or a
    ld (0xC001), a
    ret
";
    let mut hot_items = parse_zilog_to_lir(loop_hot_low_gain);
    let n_helpers =
        outline_lir_with_options_and_annots(&mut hot_items, &HashSet::new(), "__aun_out_", None);
    assert_eq!(
        n_helpers,
        0,
        "issue #802: low-gain (< 9 B saved) 2-site fragment in loop-hot code must not be outlined:\n{}",
        crate::lir::format_zilog_lir(&hot_items)
    );
}

#[test]
fn issue954_outlines_dense_4_to_6b_cold_sequences_even_when_mixed_with_loop_hot() {
    // 1. 5-byte `rrca*3; and 0x1F` appears 1× in a loop-hot callee and 6× in cold functions.
    // Under size mode, the 6 cold occurrences must outline (-6 B) while the loop-hot callee
    // stays inline.
    let mut asm = String::from(
        "\
main:
    ld b, 4
main_bb0:
    call hot_shift
    djnz main_bb0
    ret
hot_shift:
    rrca
    rrca
    rrca
    and 0x1F
    ld (0xC000), a
    ret
",
    );
    for i in 0..6u16 {
        let dst = 0xC100u16 + i;
        asm.push_str(&format!(
            "cold_shift_{i}:\n    rrca\n    rrca\n    rrca\n    and 0x1F\n    ld (0x{dst:04X}), a\n    ret\n"
        ));
    }
    let mut items = parse_zilog_to_lir(&asm);
    let helpers = outline_lir_with_goal_and_annots(
        &mut items,
        &HashSet::new(),
        "__aun_out_",
        None,
        true,
        &HashSet::new(),
    );
    let out = crate::lir::format_zilog_lir(&items);
    assert_eq!(
        helpers, 1,
        "issue #954: expected 5 B rrca*3+and to outline across 6 cold sites:\n{out}"
    );
    let hot_body = out
        .split("hot_shift:")
        .nth(1)
        .unwrap()
        .split("cold_shift_0:")
        .next()
        .unwrap();
    assert!(
        !hot_body.contains("call __aun_out_"),
        "issue #954: loop-hot site must remain inline:\n{hot_body}"
    );
    assert_eq!(
        out.matches("call __aun_out_0").count(),
        6,
        "issue #954: all 6 cold sites must call __aun_out_0:\n{out}"
    );

    // Speed mode must leave dense 5-byte fragments inline.
    let mut speed_items = parse_zilog_to_lir(&asm);
    let speed_helpers = outline_lir_with_goal_and_annots(
        &mut speed_items,
        &HashSet::new(),
        "__aun_out_",
        None,
        false,
        &HashSet::new(),
    );
    assert_eq!(
        speed_helpers, 0,
        "issue #954: speed mode must not outline 5-byte sequences"
    );

    // 2. 4-byte dense 4-instruction sequence `ld e, (hl); inc hl; ld d, (hl); ex de, hl`
    // repeated 10× in cold functions saves 10 - 5 = 5 B (>= 4 B floor) under size mode.
    let mut asm4 = String::new();
    for i in 0..10u16 {
        let dst = 0xC200u16 + i * 2;
        asm4.push_str(&format!(
            "ld_ind_{i}:\n    ld e, (hl)\n    inc hl\n    ld d, (hl)\n    ex de, hl\n    ld (0x{dst:04X}), hl\n    ret\n"
        ));
    }
    let mut items4 = parse_zilog_to_lir(&asm4);
    let helpers4 = outline_lir_with_goal_and_annots(
        &mut items4,
        &HashSet::new(),
        "__aun_out_",
        None,
        true,
        &HashSet::new(),
    );
    let out4 = crate::lir::format_zilog_lir(&items4);
    assert_eq!(
        helpers4, 1,
        "issue #954: 10× 4 B dense sequence should outline (-5 B) under size mode:\n{out4}"
    );
    assert_eq!(out4.matches("call __aun_out_0").count(), 10);

    // 3. External catalog reuse must also filter out loop-hot sites while reusing at cold sites.
    let catalog = extract_outliner_catalog(&items, "__aun_out_", &HashSet::new());
    let mut child_asm = String::from(
        "\
child_main:
    ld b, 3
child_main_bb0:
    call child_hot
    djnz child_main_bb0
    ret
child_hot:
    rrca
    rrca
    rrca
    and 0x1F
    ld (0xC300), a
    ret
child_cold:
    rrca
    rrca
    rrca
    and 0x1F
    ld (0xC301), a
    ret
",
    );
    let _ = &mut child_asm;
    let mut child_items = parse_zilog_to_lir(&child_asm);
    let child_helpers = outline_lir_with_goal_and_annots_and_catalog(
        &mut child_items,
        &HashSet::new(),
        "__aun_out_c_",
        &catalog,
        None,
        true,
        &HashSet::new(),
    );
    let child_out = crate::lir::format_zilog_lir(&child_items);
    assert_eq!(
        child_helpers, 0,
        "reusing catalog helper emits 0 new helpers"
    );
    let child_cold = child_out.split("child_cold:").nth(1).unwrap();
    assert!(
        child_cold.contains("call __aun_out_0"),
        "issue #954: cold child site must reuse ancestor helper even when sibling is loop-hot:\n{child_out}"
    );
    let child_hot = child_out
        .split("child_hot:")
        .nth(1)
        .unwrap()
        .split("child_cold:")
        .next()
        .unwrap();
    assert!(
        !child_hot.contains("call __aun_out_0"),
        "issue #954: loop-hot child site must stay inline:\n{child_hot}"
    );
}

#[test]
fn outlines_balanced_exx_and_ex_af_cold_sequences() {
    // 1. Repeated cold balanced `exx; ...; exx` sequence outlines and preserves even parity.
    let exx_asm = "\
fn_exx_a:
    exx
    ld hl, 0x1234
    ld de, 0x5678
    add hl, de
    ld (0xC000), hl
    exx
    ld a, 1
    ret
fn_exx_b:
    exx
    ld hl, 0x1234
    ld de, 0x5678
    add hl, de
    ld (0xC000), hl
    exx
    ld a, 2
    ret
";
    let mut items = parse_zilog_to_lir(exx_asm);
    let helpers = outline_lir(&mut items);
    let out = crate::lir::format_zilog_lir(&items);
    assert_eq!(helpers, 1, "balanced exx sequence should outline:\n{out}");
    assert_eq!(out.matches("call __aun_out_0").count(), 2, "{out}");
    let helper_body = out.split("__aun_out_0:").nth(1).unwrap();
    assert_eq!(
        helper_body.matches("exx").count(),
        2,
        "outlined helper must keep exx parity balanced:\n{out}"
    );

    // 2. Repeated cold balanced `ex af, af'; ...; ex af, af'` sequence also outlines cleanly.
    let ex_af_asm = "\
fn_af_a:
    ex af, af'
    ld a, (0xC000)
    add a, 0x05
    ld (0xC001), a
    ex af, af'
    ld b, 1
    ret
fn_af_b:
    ex af, af'
    ld a, (0xC000)
    add a, 0x05
    ld (0xC001), a
    ex af, af'
    ld b, 2
    ret
";
    let mut af_items = parse_zilog_to_lir(ex_af_asm);
    let af_helpers = outline_lir(&mut af_items);
    let af_out = crate::lir::format_zilog_lir(&af_items);
    assert_eq!(
        af_helpers, 1,
        "balanced ex af, af' sequence should outline:\n{af_out}"
    );
    let af_helper_body = af_out.split("__aun_out_0:").nth(1).unwrap();
    assert_eq!(
        af_helper_body.matches("ex af, af'").count(),
        2,
        "outlined helper must keep ex af, af' parity balanced:\n{af_out}"
    );

    // 3. Parameterized hoisting/sinking must NEVER move a load/store across `exx`.
    // Inner body without `ld b, imm` is 5 B (< 7 B speed cutoff), while `exx; ...; exx` is 7 B.
    let no_hoist_asm = "\
fn_nh_a:
    exx
    ld b, 0x11
    add hl, bc
    ld a, (hl)
    ld (0xC000), a
    exx
    ld c, 1
    ret
fn_nh_b:
    exx
    ld b, 0x22
    add hl, bc
    ld a, (hl)
    ld (0xC000), a
    exx
    ld c, 2
    ret
fn_nh_c:
    exx
    ld b, 0x33
    add hl, bc
    ld a, (hl)
    ld (0xC000), a
    exx
    ld c, 3
    ret
";
    let mut nh_items = parse_zilog_to_lir(no_hoist_asm);
    let nh_helpers = outline_lir(&mut nh_items);
    assert_eq!(
        nh_helpers,
        0,
        "parameterized hoisting must not cross exx:\n{}",
        crate::lir::format_zilog_lir(&nh_items)
    );
}

#[test]
fn never_outlines_unbalanced_bank_switch_or_call_while_swapped() {
    // 1. Unbalanced `exx` (7 B with exx, 6 B without) must NOT outline.
    let unbalanced_exx = "\
fn_u1:
    exx
    ld hl, 0x1234
    ld de, 0x5678
    di
    exx
    ret
fn_u2:
    exx
    ld hl, 0x1234
    ld de, 0x5678
    ei
    exx
    ret
fn_u3:
    exx
    ld hl, 0x1234
    ld de, 0x5678
    halt
    exx
    ret
";
    let mut u_items = parse_zilog_to_lir(unbalanced_exx);
    assert_eq!(
        outline_lir(&mut u_items),
        0,
        "unbalanced exx must not outline:\n{}",
        crate::lir::format_zilog_lir(&u_items)
    );

    // 2. `exx; ...; call foo; exx` (7 B total, 5 B without exx) must NOT outline.
    let swapped_call = "\
fn_c1:
    exx
    ld a, 0x01
    call foo
    exx
    ld b, 1
    ret
fn_c2:
    exx
    ld a, 0x01
    call foo
    exx
    ld b, 2
    ret
fn_c3:
    exx
    ld a, 0x01
    call foo
    exx
    ld b, 3
    ret
";
    let mut c_items = parse_zilog_to_lir(swapped_call);
    assert_eq!(
        outline_lir(&mut c_items),
        0,
        "call while GPR bank is swapped must not outline:\n{}",
        crate::lir::format_zilog_lir(&c_items)
    );

    // 3. `ex af, af'; ...; call foo; ex af, af'` must NOT outline either.
    let swapped_af_call = "\
fn_ac1:
    ex af, af'
    ld a, 0x01
    call foo
    ex af, af'
    ld b, 1
    ret
fn_ac2:
    ex af, af'
    ld a, 0x01
    call foo
    ex af, af'
    ld b, 2
    ret
fn_ac3:
    ex af, af'
    ld a, 0x01
    call foo
    ex af, af'
    ld b, 3
    ret
";
    let mut ac_items = parse_zilog_to_lir(swapped_af_call);
    assert_eq!(
        outline_lir(&mut ac_items),
        0,
        "call while AF bank is swapped must not outline:\n{}",
        crate::lir::format_zilog_lir(&ac_items)
    );
}

#[test]
fn shadow_isr_and_alt_bank_do_not_outline_bank_switching_windows() {
    // 1. `using(shadow)` ISR body enters `(Alt, Alt)` via `ex af, af'; exx`; balanced
    // `exx; ld hl, ...; ld de, ...; exx` inside it (8 B, inner 6 B < 7 B) must NOT outline.
    let shadow_isr_asm = "\
isr_shadow:
    ex af, af'
    exx
    ld a, (0xC000)
    or a
    jr z, isr_shadow_bb1
    exx
    ld hl, 0x1234
    ld de, 0x5678
    exx
isr_shadow_bb1:
    exx
    ld hl, 0x1234
    ld de, 0x5678
    exx
    exx
    ex af, af'
    ei
    reti
";
    let mut isr_items = parse_zilog_to_lir(shadow_isr_asm);
    let main_bank = compute_item_main_bank(&isr_items);
    let exx_indices: Vec<usize> = isr_items
        .iter()
        .enumerate()
        .filter_map(|(i, it)| matches!(it, LirItem::Inst(LirInst::Exx)).then_some(i))
        .collect();
    // Every `exx` inside the shadow ISR has incoming `af == Alt`, so none is in `(Main, Main)`.
    assert!(exx_indices.iter().all(|&i| !main_bank[i]), "{main_bank:?}");
    assert_eq!(
        outline_lir(&mut isr_items),
        0,
        "using(shadow) ISR body must not outline bank-switching windows:\n{}",
        crate::lir::format_zilog_lir(&isr_items)
    );

    // 2. External catalog reuse: a balanced `exx; ...; exx` helper extracted from a main-bank
    // caller may be reused in another `(Main, Main)` function, but NEVER in a `using(shadow)` ISR
    // or after an ambiguous CFG merge / inline-asm poison.
    let main_asm = "\
main_a:
    exx
    ld hl, 0x1234
    ld de, 0x5678
    exx
    ld a, 1
    ret
main_b:
    exx
    ld hl, 0x1234
    ld de, 0x5678
    exx
    ld a, 2
    ret
main_c:
    exx
    ld hl, 0x1234
    ld de, 0x5678
    exx
    ld a, 3
    ret
";
    let mut main_items = parse_zilog_to_lir(main_asm);
    assert_eq!(outline_lir(&mut main_items), 1);
    let catalog = extract_outliner_catalog(&main_items, "__aun_out_", &HashSet::new());
    assert_eq!(catalog.len(), 1);

    let mixed_child_asm = "\
child_isr:
    ex af, af'
    exx
    exx
    ld hl, 0x1234
    ld de, 0x5678
    exx
    exx
    ex af, af'
    ei
    reti
child_merged:
    or a
    jr z, child_merged_bb1
    exx
child_merged_bb1:
    exx
    ld hl, 0x1234
    ld de, 0x5678
    exx
    ld a, 7
    ret
child_asm_poison:
; @aun:asm_begin
    nop
; @aun:asm_end
    exx
    ld hl, 0x1234
    ld de, 0x5678
    exx
    ld a, 8
    ret
child_ok:
    exx
    ld hl, 0x1234
    ld de, 0x5678
    exx
    ld a, 9
    ret
";
    let mut child_items = parse_zilog_to_lir(mixed_child_asm);
    outline_lir_with_goal_and_annots_and_catalog(
        &mut child_items,
        &HashSet::new(),
        "__aun_out_c_",
        &catalog,
        None,
        false,
        &HashSet::new(),
    );
    let child_out = crate::lir::format_zilog_lir(&child_items);
    let isr_part = child_out
        .split("child_isr:")
        .nth(1)
        .unwrap()
        .split("child_merged:")
        .next()
        .unwrap();
    let merged_part = child_out
        .split("child_merged:")
        .nth(1)
        .unwrap()
        .split("child_asm_poison:")
        .next()
        .unwrap();
    let poison_part = child_out
        .split("child_asm_poison:")
        .nth(1)
        .unwrap()
        .split("child_ok:")
        .next()
        .unwrap();
    let ok_part = child_out.split("child_ok:").nth(1).unwrap();
    assert!(
        !isr_part.contains("__aun_out_0"),
        "shadow ISR must not reuse bank-switching catalog helper:\n{child_out}"
    );
    assert!(
        !merged_part.contains("__aun_out_0"),
        "conflicting CFG merge must poison bank state:\n{child_out}"
    );
    assert!(
        !poison_part.contains("__aun_out_0"),
        "inline asm must poison subsequent bank state:\n{child_out}"
    );
    assert!(
        ok_part.contains("call __aun_out_0"),
        "main-bank caller should reuse bank-switching catalog helper:\n{child_out}"
    );
}

#[test]
fn extract_outliner_catalog_checks_bank_parity_and_swapped_calls() {
    let helpers_asm = "\
__aun_out_ok_exx:
    exx
    ld hl, 0x1234
    ld de, 0x5678
    exx
    ret
__aun_out_ok_af:
    ex af, af'
    ld a, (0xC000)
    add a, 1
    ex af, af'
    ret
__aun_out_ok_tail:
    exx
    ld hl, 0x1234
    exx
    jp helper_callee
__aun_out_bad_exx:
    exx
    ld hl, 0x1234
    ld de, 0x5678
    ret
__aun_out_bad_af:
    ex af, af'
    ld a, (0xC000)
    add a, 1
    ret
__aun_out_bad_tail:
    exx
    ld hl, 0x1234
    jp helper_callee
__aun_out_bad_call:
    exx
    call helper_callee
    exx
    ret
";
    let items = parse_zilog_to_lir(helpers_asm);
    let catalog = extract_outliner_catalog(&items, "__aun_out_", &HashSet::new());
    let syms: Vec<&str> = catalog.iter().map(|e| e.sym.as_str()).collect();
    assert_eq!(
        syms,
        vec!["__aun_out_ok_exx", "__aun_out_ok_af", "__aun_out_ok_tail"],
        "catalog must accept balanced bank-switch helpers and reject unbalanced or swapped-call helpers"
    );
}
