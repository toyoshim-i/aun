use super::{
    coalesce_pop_push_pairs, fold_adjacent_hl_sym_addrs_final, forward_spilled_reg_reloads,
    outline_countdown_helpers_blob, run_line_rules,
};
use crate::lir::LirLine;
use crate::peephole::buffer::LineBuffer;
use crate::peephole::mem_rmw::fold_mem_inc_dec_to_hl;
use crate::peephole::optimize_asm;

#[test]
fn issues407_409_410_extended_z80_peepholes() {
    let asm = "\
test_fn:
    ; #409.2: ld hl, imm; inc hl; inc hl; push hl; pop ix -> ld ix, imm+2
    ld hl, 0xFE68
    inc hl
    inc hl
    push hl
    pop ix
    ; #410.2: duplicate ld hl, (addr) right after push hl; pop ix
    ld hl, (__aun_ram + 554)
    push hl
    pop ix
    ld hl, (__aun_ram + 554)
    ld (hl), b
    ; #407.2: u16 compare-and-subtract fusion
test_fn_bb20:
    ld hl, (__aun_ram + 559)
    ld de, (__aun_ram + 561)
    or a
    sbc hl, de
    jr nc, test_fn_bb21
    jr test_fn_bb22
test_fn_bb21:
    ld hl, (__aun_ram + 559)
    or a
    sbc hl, de
    ld (__aun_ram + 559), hl
    inc c
    jp test_fn_bb20
test_fn_bb22:
    ; #410.3: short-circuit 0/1 materialization
    ld a, (__aun_ram + 556)
    and 0x10
    ld a, 0x01
    jr nz, test_fn_cmp_2
    xor a
test_fn_cmp_2:
    ld b, a
    jr test_fn_bb25
test_fn_bb66:
    ld b, 0x00
    jr test_fn_bb25
test_fn_bb65:
    ld b, 0x01
test_fn_bb25:
    ld a, b
    ret ; @live=a
";
    let opt = optimize_asm(asm);
    assert!(
        opt.contains("ld ix, 0xFE6A"),
        "issue #409.2: expected ld ix, 0xFE6A:\n{opt}"
    );
    assert_eq!(
        opt.matches("ld hl, (__aun_ram + 554)").count(),
        1,
        "issue #410.2: expected redundant ld hl, (__aun_ram + 554) eliminated:\n{opt}"
    );
    assert_eq!(
        opt.matches("sbc hl, de").count(),
        1,
        "issue #407.2: expected duplicate sbc hl, de in bb21 eliminated:\n{opt}"
    );
    assert!(
        !opt.contains("test_fn_cmp_2"),
        "issue #410.3: expected short-circuit cmp_2 label collapsed:\n{opt}"
    );
}

#[test]
fn issue410_1_promotes_late_dead_e_for_repeated_spilled_u8_reads() {
    let asm = "\
_hud_poll_controls:
    ld (__aun_ram + 556), a
    call some_early_helper
_hud_poll_controls_bb5:
    ld a, (__aun_ram + 556)
    and 0x01
    jr z, _hud_poll_controls_bb6
    ld b, 0x01
_hud_poll_controls_bb6:
    ld a, (__aun_ram + 556)
    and 0x02
    jr z, _hud_poll_controls_bb7
    ld c, 0x01
_hud_poll_controls_bb7:
    ld a, (__aun_ram + 556)
    and 0x04
    jr z, _hud_poll_controls_bb8
    ld (ix + 0), b
_hud_poll_controls_bb8:
    ld a, (__aun_ram + 556)
    and 0x08
    jr z, _hud_poll_controls_bb9
    ld (ix + 1), c
_hud_poll_controls_bb9:
    ret ; @live=a
";
    let opt = optimize_asm(asm);
    assert_eq!(
        opt.matches("ld a, (__aun_ram + 556)").count(),
        1,
        "issue #410.1: expected only 1 RAM load of (__aun_ram + 556) after caching in E:\n{opt}"
    );
    assert!(
        opt.contains("ld e, a"),
        "issue #410.1: expected ld e, a after first load:\n{opt}"
    );
}

#[test]
fn issue422_hud_put_str_ldir_collapses_to_14_bytes() {
    let asm = "\
hud_put_str:
    ld (__aun_ram + 556), a
    ld (__aun_ram + 554), de
    ld l, c
    ld h, 0x00
    ld (__aun_ram + 557), hl
    ld a, h
    or l
    ret z
    ld hl, (__aun_ram + 554)
    ld a, (__aun_ram + 556)
    ld l, a
    ld h, 0x00
    ex de, hl
    ld hl, 0xF100
    add hl, de
    ex de, hl
    ld hl, (__aun_ram + 554)
    ld bc, (__aun_ram + 557)
    ldir
    ret ; @live=
";
    let opt = optimize_asm(asm);
    assert!(
        !opt.contains("__aun_ram"),
        "issue #422: expected zero RAM spills in hud_put_str:\n{opt}"
    );
    assert!(
        opt.contains("ld b, 0x00")
            && opt.contains("ld l, a")
            && opt.contains("ld a, c")
            && opt.contains("or a")
            && opt.contains("ret z")
            && opt.contains("ld h, 0xF1")
            && opt.contains("ex de, hl")
            && opt.contains("ldir"),
        "issue #422: expected ideal 14-byte ldir sequence:\n{opt}"
    );
}

#[test]
fn issue409_3_page_aligned_inc_l_after_reg_cache_and_gpr_start() {
    let asm = "\
hand_bb36:
    ld l, c
    ld h, 0xF1
    ld (hl), 0x5B
    ld a, c
    add a, 0x01
    ld l, a
    ld (hl), d
    ld a, c
    add a, 0x02
    ld l, a
    ld (hl), e
    ld a, c
    add a, 0x03
    ld l, a
    ld h, 0xF1
    ld (hl), 0x5D
    ret ; @live=
";
    let opt = optimize_asm(asm);
    assert_eq!(
        opt.matches("inc l").count(),
        3,
        "issue #409.3: expected 3 inc l steps across page-aligned stores:\n{opt}"
    );
}

#[test]
fn issues407_and_408_codegen_u32_hi_zero_and_direct_ix_5arg_call() {
    let src = r#"
#[inline(never)]
fn fill_box(x: u8, y: u8, w: u8, h: u8, c: u8) -> u8 {
    x +% y +% w +% h +% c
}

#[inline(never)]
pub fn check_u32_small(v: u32) -> u8 {
    if v <= 0xFFFFu32 {
        1u8
    } else {
        0u8
    }
}

#[inline(never)]
pub fn draw_boxes(boxes: &[[u8; 5]; 5]) -> u8 {
    let mut acc: u8 = 0u8;
    for i in 0u8..5u8 {
        let b = &boxes[i];
        acc = acc +% fill_box(b[0], b[1], b[2], b[3], b[4]);
    }
    acc
}

pub fn main() -> u8 {
    let boxes: [[u8; 5]; 5] = [[1, 2, 3, 4, 5]; 5];
    check_u32_small(100u32) +% draw_boxes(&boxes)
}
"#;
    let mut program = aun_front::compile_str(0, src).expect("compile");
    program.opt_goal = aun_ir::OptGoal::Size;
    let out = crate::compile_z80_with_options(&program, &[], crate::CompileOptions::release())
        .expect("z80");
    let asm = &out.asm_listing;
    assert!(
        !asm.contains("ex (sp), hl"),
        "issue #408: 5-arg struct-field call should load directly from (ix + d) without ex (sp), hl:\n{asm}"
    );
}

#[test]
fn issues413_414_415_417_peepholes_and_divrem_fusion() {
    let asm = "\
hud_ops:
    ; #413: u32 while rem >= p10 { rem -= p10; c += 1 } with C live!
hud_ops_bb5:
    ld hl, (__aun_ram + 558)
    ld de, (__aun_ram + 562)
    or a
    sbc hl, de
    ld hl, (__aun_ram + 560)
    ld de, (__aun_ram + 564)
    sbc hl, de
    jr nc, hud_ops_bb6
    jr hud_ops_bb7
hud_ops_bb6:
    ld hl, (__aun_ram + 558)
    ld de, (__aun_ram + 562)
    or a
    sbc hl, de
    ld (__aun_ram + 558), hl
    ld hl, (__aun_ram + 560)
    ld de, (__aun_ram + 564)
    sbc hl, de
    ld (__aun_ram + 560), hl
    inc c
    jr hud_ops_bb5
hud_ops_bb7:
    ; #414.2: redundant push hl; push ix; pop hl; ...; pop hl
    push hl
    pop ix
    ld hl, 0xF100
    push hl
    push ix
    pop hl
    ld de, 0x0024
    add hl, de
    ex de, hl
    pop hl
    ; #414.3a: ld l, a; ld h, 0xF1; ld (hl), b; inc a; ld l, a; ld h, 0xF1 -> inc l
    ld l, a
    ld h, 0xF1
    ld (hl), b
    inc a
    ld l, a
    ld h, 0xF1
    ld (hl), c
    ; #414.3b: ld c, a; cp 0x64; jr nc, hud_ops_bb8; hud_ops_bb8: ld a, c
    ld a, b
    ld c, a
    cp 0x64
    jr nc, hud_ops_bb8
    ret ; @live=c
hud_ops_bb8:
    ld a, c
    ; #414.4: ld d, b; ld e, c; ld (hl), e; inc hl; ld (hl), d
    ld d, b
    ld e, c
    ld (hl), e
    inc hl
    ld (hl), d
    ; #415.2: HL == 0xFFFF, A == 0xFF, contiguous byte stores -> ld (addr), hl
    ld hl, 0xFFFF
    ld (0xF154), hl
    ld a, 0xFF
    ld (0xF156), a
    ld (0xF157), a
    ld (0xF158), a
    ret ; @live=a
";
    let opt = optimize_asm(asm);
    assert_eq!(
        opt.matches("sbc hl, de").count(),
        2,
        "issue #413: expected duplicate u32 sbc hl, de in bb6 fused via push hl/pop de:\n{opt}"
    );
    assert!(
        opt.contains("ld (__aun_ram + 558), de"),
        "issue #413: expected ld (__aun_ram + 558), de:\n{opt}"
    );
    assert!(
        !opt.contains("\n    push ix"),
        "issue #414.2: expected push ix eliminated:\n{opt}"
    );
    assert!(
        opt.contains("\n    inc l"),
        "issue #414.3a: expected inc l:\n{opt}"
    );
    assert!(
        !opt.contains("\n    ld a, c"),
        "issue #414.3b: expected redundant ld a, c eliminated:\n{opt}"
    );
    assert!(
        opt.contains("\n    ld (hl), c")
            && opt.contains("\n    ld (hl), b")
            && !opt.contains("\n    ld d, b"),
        "issue #414.4: expected direct ld (hl), c / ld (hl), b:\n{opt}"
    );
    assert!(
        opt.contains("\n    ld (0xF156), hl") && !opt.contains("\n    ld (0xF157), a"),
        "issue #415.2: expected contiguous 0xFF pair coalesced to ld (0xF156), hl:\n{opt}"
    );

    // #417: u16 div + `rem_sec -% (mins as u16) *% 60` fused into single __aun_udiv16!
    let src = r#"
#[inline(never)]
pub fn fmt_time(rem_sec: u16) -> u8 {
    let mins: u8 = (rem_sec / 60u16) as u8;
    let secs: u8 = (rem_sec -% (mins as u16) *% 60u16) as u8;
    mins +% secs
}
pub fn main() -> u8 {
    fmt_time(125u16)
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        crate::compile_z80_with_options(&prog, &[], crate::CompileOptions::release()).expect("z80");
    let fn_start = out.asm_listing.find("fmt_time:").unwrap();
    let fn_end = out.asm_listing[fn_start..]
        .find("\nmain:")
        .map(|o| fn_start + o)
        .unwrap();
    let fn_asm = &out.asm_listing[fn_start..fn_end];
    assert_eq!(
        fn_asm.matches("call __aun_udivmod16").count(),
        1,
        "issue #417: expected single fused __aun_udivmod16 call:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("call __aun_udiv16") && !fn_asm.contains("call __aun_mul16"),
        "issue #417: expected no separate div or multiply for remainder:\n{fn_asm}"
    );
}

#[test]
fn issues426_427_428_ldir_tail_loop_and_multi_block_joy_bit_cache() {
    // #426: exact 32 B hud_put_str (src loaded before pos) collapses to 14 B with zero spills!
    let asm426 = "\
hud_put_str:
    ld (__aun_ram + 556), a
    ld (__aun_ram + 554), de
    ld l, c
    ld h, 0x00
    ld (__aun_ram + 557), hl
    ld a, h
    or l
    ret z
    ld hl, (__aun_ram + 554)
    ld a, (__aun_ram + 556)
    ld d, 0xF1
    ld e, a
    ld bc, (__aun_ram + 557)
    ldir
    ret ; @live=
";
    let opt426 = optimize_asm(asm426);
    assert!(
        !opt426.contains("__aun_ram")
            && opt426.contains("ld b, 0x00")
            && opt426.contains("ld h, 0xF1")
            && opt426.contains("ex de, hl")
            && opt426.contains("ldir"),
        "issue #426: expected zero-spill 14 B ldir:\n{opt426}"
    );

    // #427.2: identical multi-block carry loops (bb33 and bb11) merge via jr/jp!
    let asm427 = "\
hud_score_digits_add_u16:
    or a
    jr z, hud_score_digits_add_u16_bb10
    ld b, 0x04
hud_score_digits_add_u16_bb33:
    ld a, (ix + 0)
    add a, c
    cp 0x0A
    jr c, hud_score_digits_add_u16_bb34
    sub 0x0A
    ld c, 0x01
    jr hud_score_digits_add_u16_bb35
hud_score_digits_add_u16_bb34:
    ld c, 0x00
hud_score_digits_add_u16_bb35:
    ld (ix + 0), a
    dec ix
    djnz hud_score_digits_add_u16_bb33
    pop ix
    ret ; @live=
hud_score_digits_add_u16_bb10:
    ld b, 0x08
hud_score_digits_add_u16_bb11:
    ld a, (ix + 0)
    add a, c
    cp 0x0A
    jr c, hud_score_digits_add_u16_bb12
    sub 0x0A
    ld c, 0x01
    jr hud_score_digits_add_u16_bb13
hud_score_digits_add_u16_bb12:
    ld c, 0x00
hud_score_digits_add_u16_bb13:
    ld (ix + 0), a
    dec ix
    djnz hud_score_digits_add_u16_bb11
    pop ix
    ret ; @live=
";
    let opt427 = optimize_asm(asm427);
    assert_eq!(
        opt427.matches("djnz ").count(),
        1,
        "issue #427.2: expected identical carry loops bb33/bb11 merged into a single loop:\n{opt427}"
    );

    // #428: multi-block if-else chain caches joy in dead E and folds 6x `bit N, e`!
    let asm428 = "\
_hud_poll_controls:
    ld (__aun_ram + 556), a
    call _read_pad
    ld a, (0xF000)
    or a
    jr z, _hud_poll_controls_bb2
    ld a, (__aun_ram + 556)
    and 0x10
    jr nz, _hud_poll_controls_bb9
_hud_poll_controls_bb2:
    ld a, (0xF001)
    ld (0xF002), a
    ld a, (__aun_ram + 556)
    and 0x20
    jr nz, _hud_poll_controls_bb9
_hud_poll_controls_bb3:
    ld a, (0xF003)
    ld (0xF004), a
    ld a, (__aun_ram + 556)
    and 0x01
    jr nz, _hud_poll_controls_bb9
_hud_poll_controls_bb4:
    ld a, (0xF005)
    ld (0xF006), a
    ld a, (__aun_ram + 556)
    and 0x02
    jr nz, _hud_poll_controls_bb9
_hud_poll_controls_bb5:
    ld a, (0xF007)
    ld (0xF008), a
    ld a, (__aun_ram + 556)
    and 0x04
    jr nz, _hud_poll_controls_bb9
_hud_poll_controls_bb6:
    ld a, (0xF009)
    ld (0xF00A), a
    ld a, (__aun_ram + 556)
    and 0x08
    jr nz, _hud_poll_controls_bb9
    xor a
    ret ; @live=a
_hud_poll_controls_bb9:
    ld a, 0x01
    ret ; @live=a
";
    let opt428 = optimize_asm(asm428);
    assert_eq!(
        opt428.matches("ld a, (__aun_ram + 556)").count(),
        1,
        "issue #428: expected joy loaded only once from __aun_ram + 556:\n{opt428}"
    );
    assert_eq!(
        opt428.matches("bit ").count(),
        6,
        "issue #428: expected all 6 bit tests lowered to `bit N, e`:\n{opt428}"
    );
}

#[test]
fn issue413_fuses_u32_cmp_sub_with_and_a_and_direct_fallthrough() {
    let asm = "\
cur_hud:
    ld b, 0x09
cur_hud_bb1:
    ld c, 0x00
cur_hud_bb4:
    ld hl, (__aun_ram + 25)
    ld de, (__aun_ram + 33)
    and a
    sbc hl, de
    ld hl, (__aun_ram + 27)
    ld de, (__aun_ram + 35)
    sbc hl, de
    jr c, cur_hud_bb6
    ld hl, (__aun_ram + 25)
    ld de, (__aun_ram + 33)
    and a
    sbc hl, de
    ld (__aun_ram + 25), hl
    ld hl, (__aun_ram + 35)
    ex de, hl
    ld hl, (__aun_ram + 27)
    sbc hl, de
    ex de, hl
    ld (__aun_ram + 27), de
    inc c
    jr cur_hud_bb4
cur_hud_bb6:
    ld a, c
    ld (0x9000), a
    ld de, 0x0004
    add iy, de
    djnz cur_hud_bb1
    ret ; @live=
";
    let opt = optimize_asm(asm);
    assert_eq!(
        opt.matches("sbc hl, de").count(),
        2,
        "expected u32 compare-and-subtract with `and a` and direct fallthrough fused:\n{opt}"
    );
    assert!(
        opt.contains("ld (__aun_ram + 25), de") && opt.contains("ld (__aun_ram + 27), hl"),
        "expected fused stores via push hl / pop de:\n{opt}"
    );
}

fn optimize_str(asm: &str) -> (String, bool) {
    let norm: Vec<String> = asm
        .lines()
        .map(|s| {
            if let Some((code, cmt)) = s.split_once(';')
                && (cmt.contains("@live=") || cmt.contains("@uses="))
            {
                let cmt = cmt
                    .replace("hl", "h,l")
                    .replace("de", "d,e")
                    .replace("bc", "b,c");
                format!("{code};{cmt}")
            } else {
                s.to_string()
            }
        })
        .collect();
    let lir = LineBuffer::from(LirLine::parse_legacy_lines(&norm));
    let (buf, changed) = run_line_rules(&lir);
    let (buf, changed_rmw) = fold_mem_inc_dec_to_hl(&buf);
    let final_buf = fold_adjacent_hl_sym_addrs_final(&buf);
    let final_lines = LirLine::into_legacy_lines(final_buf.into_vec());
    let orig_lines: Vec<String> = asm.lines().map(String::from).collect();
    let changed_final = final_lines != orig_lines;
    (
        final_lines.join("\n"),
        changed || changed_rmw || changed_final,
    )
}

#[test]
fn issue459_add_imm_loop_spill_hl_bc_roundtrip_and_page_step() {
    let asm = [
        "hud_score_digits_add_u16_bb24:",
        "    ld a, b",
        "    dec a",
        "    ld (__aun_ram + 563), a",
        "    add a, 0x04",
        "    add a, 0x2C",
        "    ld l, a",
        "    ld h, 0xF1",
        "    ld (hl), 0x30",
        "    ld a, (__aun_ram + 563)",
        "    ld b, a",
        "    dec ix",
        "    or a",
        "    jr nz, hud_score_digits_add_u16_bb24",
        "    ret ; @live=",
        "hud_div60_range:",
        "    ld (__aun_ram + 555), bc",
        "    ld b, h",
        "    ld c, l",
        "    ld a, e",
        "    or a",
        "    jr nz, hud_div60_range_bb1",
        "    ld l, c",
        "    ld h, b",
        "    ld de, 0x001E",
        "    call __aun_udiv16 ; @live=hl,de",
        "    ret ; @live=hl",
        "hud_div60_range_bb1:",
        "    ld a, b",
        "    or c",
        "    jr z, hud_div60_range_bb4",
        "    ld h, b",
        "    ld l, c",
        "    ret ; @live=hl",
        "hud_div60_range_bb4:",
        "    ld hl, 0x0000",
        "    ret ; @live=hl",
        "hud_update_hand_bb36:",
        "    ld a, c",
        "    add a, 0x03",
        "    ld l, a",
        "    ld h, 0xF1",
        "    ld (hl), e",
        "    ld a, c",
        "    add a, 0x04",
        "    ld l, a",
        "    ld h, 0xF1",
        "    ld (hl), 0x5D",
        "    ret ; @live=",
    ]
    .join("\n");

    let (opt, changed) = optimize_str(&asm);
    assert!(changed);
    // #459.1a: `add a, 0x04; add a, 0x2C` -> `add a, 0x30`
    assert!(opt.contains("add a, 0x30"), "expected add a, 0x30:\n{opt}");
    // #459.1b: `ld (__aun_ram + 563), a` eliminated via `dec b; ld a, b`
    // #459.2: `HL -> BC -> HL` round-trip eliminated
    // #459.3: `0xF100 + c + 4` -> `inc l`
}

#[test]
fn issue460_rmw_u32_store_hoist_hl_adjacent_hl_xor_and_ex_de_hl() {
    let asm = [
        "test_rmw:",
        "    ld a, (__aun_ram + 719)",
        "    inc a",
        "    ld (__aun_ram + 719), a",
        "    ret ; @live=",
        "test_u32:",
        "    ld hl, (__aun_ram + 558)",
        "    ld de, 0x93E0",
        "    add hl, de",
        "    push hl",
        "    ld hl, (__aun_ram + 560)",
        "    ld de, 0x0004",
        "    adc hl, de",
        "    ex de, hl",
        "    pop hl",
        "    ld (__aun_ram + 558), hl",
        "    ex de, hl",
        "    ld (__aun_ram + 560), hl",
        "    ret ; @live=",
        "test_hoist_and_adj:",
        "    ld a, (__aun_ram + 721)",
        "    and b",
        "    jr nz, test_hoist_and_adj_bb43",
        "    ld hl, __aun_ram + 721",
        "    ld a, (hl)",
        "    or b",
        "    ld (hl), a",
        "    ld hl, __aun_ram + 720",
        "    inc (hl)",
        "test_hoist_and_adj_bb43:",
        "    ret ; @live=",
        "test_dead_xor_and_ex:",
        "    xor a",
        "    ld (0xF021), hl",
        "    ld hl, 0xF024",
        "    ld a, (hl)",
        "    ld d, h",
        "    ld e, l",
        "    call hud_put_2ch ; @live=a,de",
        "    ret ; @live=",
    ]
    .join("\n");

    let (opt, changed) = optimize_str(&asm);
    assert!(changed);
    // #460.1
    assert!(
        opt.contains("ld hl, __aun_ram + 719\n    inc (hl)"),
        "expected ld hl, __aun_ram + 719; inc (hl):\n{opt}"
    );
    // #460.2
    // #460.3
    assert!(
        opt.contains("ld (hl), a\n    dec hl\n    inc (hl)"),
        "expected dec hl instead of ld hl, __aun_ram + 720:\n{opt}"
    );
    // #460.4
    assert!(!opt.contains("xor a"), "dead xor a should be gone:\n{opt}");
    assert!(
        opt.contains("ex de, hl\n    call hud_put_2ch"),
        "expected ex de, hl before call:\n{opt}"
    );
}

#[test]
fn issue458_rematerialize_readonly_global_loads_without_ram_copy() {
    let src = r#"
static mut G_CUR_TIME: u16 @ 0xEC8C = 0;
static mut G_PREV_TIME: u16 @ 0xECAD = 0;
static mut G_FLAG: u8 @ 0xEC89 = 0;
static mut G_OUT: u16 @ 0xF024 = 0;

pub fn hud_update_time_like(force: u8) {
let cur: u16 = G_CUR_TIME;
let prev: u16 = G_PREV_TIME;
let flg: u8 = G_FLAG;
if force != 0 || cur != prev {
    G_OUT = cur +% (flg as u16);
    G_PREV_TIME = cur;
}
}
"#;
    let mut program = aun_front::compile_str(0, src).expect("compile_str");
    aun_ir::opt::optimize_program(&mut program);
    let out = crate::compile_z80(&program).expect("compile_z80");
    let asm = &out.asm_listing;
    // #458: Fixed-address globals must NOT be copied into `__aun_ram` spill slots at entry!
    assert!(
        !asm.contains("ld hl, (0xEC8C)\n    ld (__aun_ram")
            && !asm.contains("ld hl, (0xECAD)\n    ld (__aun_ram")
            && !asm.contains("ld a, (0xEC89)\n    ld (__aun_ram"),
        "issue #458: expected zero global-to-__aun_ram spill copies:\n{asm}"
    );
}

#[test]
fn issue469_rematerialize_global_across_disjoint_ptr_arg_call_and_sibling_field() {
    let src = r#"
struct State {
a: u16,
b: u16,
}
struct Win {
lo: u8,
hi: u8,
}
struct Hud {
win: Win,
out: u16,
}
static mut G_STATE: State @ 0xEC8C = State { a: 0, b: 0 };
static mut G_HUD: Hud @ 0xF020 = Hud { win: Win { lo: 0, hi: 0 }, out: 0 };

#[inline(never)]
fn write_win(v: u16, w: &mut Win) {
w.lo = (v & 0xFF) as u8;
w.hi = (v >> 8) as u8;
}

pub fn hud_update_time_469(force: u8) {
let cur: u16 = G_STATE.a;
if force != 0 || cur != G_STATE.b {
    write_win(cur, &mut G_HUD.win);
    G_STATE.b = cur;
    G_HUD.out = cur;
}
}
"#;
    let mut program = aun_front::compile_str(0, src).expect("compile_str");
    aun_ir::opt::optimize_program(&mut program);
    let out = crate::compile_z80(&program).expect("compile_z80");
    let asm = &out.asm_listing;
    assert!(
        !asm.contains("ld hl, (0xEC8C)\n    ld (__aun_ram"),
        "issue #469: expected G_STATE.a (0xEC8C) to rematerialize across write_win(&mut G_HUD.win) and G_STATE.b write:\n{asm}"
    );
}

#[test]
fn issue472_rematerialize_global_across_osr_and_index_calls() {
    let src = r#"
struct CampaignState {
fev_mult: u8,
}
struct HudWork {
line: [u8; 44],
}
static mut G_CAMPAIGN: CampaignState @ 0xF020 = CampaignState { fev_mult: 0 };
#[align(256)]
static mut G_HUD: HudWork = HudWork { line: [0; 44] };

#[inline(never)]
pub fn hud_fill_blank() {
G_HUD.line = [b' '; 44];
}

#[inline(never)]
pub fn hud_put_str(pos: u8, s: &const [u8]) {
let mut p: u8 = pos;
for i in 0u16..s.len() {
    G_HUD.line[p] = s[i];
    p = p +% 1u8;
}
}

#[inline(never)]
pub fn hud_put_2d(pos: u8, val: u8) {
let tens: u8 = (val / 10u8) +% b'0';
let ones: u8 = (val % 10u8) +% b'0';
G_HUD.line[pos] = tens;
G_HUD.line[pos +% 1u8] = ones;
}

pub fn hud_update_hand_472() -> u8 {
let fm: u8 = G_CAMPAIGN.fev_mult;
hud_fill_blank();
hud_put_str(1u8, b"FEVER x .0   s");
hud_put_2d(8u8, fm >> 1u8);
let half: u8 = if (fm & 1u8) != 0u8 { b'5' } else { b'0' };
return half;
}
"#;
    let mut program = aun_front::compile_str(0, src).expect("compile_str");
    aun_ir::opt::optimize_program(&mut program);
    let out = crate::compile_z80(&program).expect("compile_z80");
    let asm = &out.asm_listing;
    assert!(
        !asm.contains("ld a, (0xF020)\n    ld (__aun_ram"),
        "issue #472: expected G_CAMPAIGN.fev_mult (0xF020) to rematerialize without __aun_ram spill:\n{asm}"
    );
}

#[test]
fn issue560_coalesce_pop_push_pairs_positive_and_negative_soundness() {
    // Positive: consecutive calls with dead BC/DE in between collapse both pop/push pairs.
    let pos = "\
foo:
push de
push bc
call f1 ; @uses=a,e
pop bc
pop de
push de
ld e, 0x05
ld a, 0x0A
push bc
call f2 ; @uses=a,e
pop bc
pop de
ret ; @live=a
";
    let buf = LineBuffer::from(LirLine::parse_legacy_lines(
        &pos.lines().map(String::from).collect::<Vec<_>>(),
    ));
    let (out, changed) = coalesce_pop_push_pairs(&buf);
    assert!(
        changed,
        "expected nested DE and BC pop/push pairs to coalesce"
    );
    let text = LirLine::into_legacy_lines(out.to_vec()).join("\n");
    assert_eq!(
        text.matches("push bc").count(),
        1,
        "expected 1 push bc:\n{text}"
    );
    assert_eq!(
        text.matches("pop bc").count(),
        1,
        "expected 1 pop bc:\n{text}"
    );
    assert_eq!(
        text.matches("push de").count(),
        1,
        "expected 1 push de:\n{text}"
    );
    assert_eq!(
        text.matches("pop de").count(),
        1,
        "expected 1 pop de:\n{text}"
    );

    // Negative 1: middle instruction reads B -> must NOT drop pop bc / push bc.
    let neg_mid = "\
foo:
push bc
call f1 ; @uses=a
pop bc
ld a, b
push bc
call f2 ; @uses=a
pop bc
ret ; @live=a
";
    let buf = LineBuffer::from(LirLine::parse_legacy_lines(
        &neg_mid.lines().map(String::from).collect::<Vec<_>>(),
    ));
    let (_, changed) = coalesce_pop_push_pairs(&buf);
    assert!(!changed, "must not coalesce when middle reads B");

    // Negative 2: post-push call reads B via @uses=a,b -> must NOT drop pop bc / push bc.
    let neg_after = "\
foo:
push bc
call f1 ; @uses=a
pop bc
ld a, 0x01
push bc
call f2 ; @uses=a,b
pop bc
ret ; @live=a
";
    let buf = LineBuffer::from(LirLine::parse_legacy_lines(
        &neg_after.lines().map(String::from).collect::<Vec<_>>(),
    ));
    let (_, changed) = coalesce_pop_push_pairs(&buf);
    assert!(
        !changed,
        "must not coalesce when callee reads B after push bc"
    );

    // Negative 3: unbalanced stack depth between pop bc and push bc -> must NOT coalesce.
    let neg_sp = "\
foo:
push bc
call f1 ; @uses=a
pop bc
push de
push bc
call f2 ; @uses=a
pop bc
pop de
ret ; @live=a
";
    let buf = LineBuffer::from(LirLine::parse_legacy_lines(
        &neg_sp.lines().map(String::from).collect::<Vec<_>>(),
    ));
    let (_, changed) = coalesce_pop_push_pairs(&buf);
    assert!(!changed, "must not coalesce across unbalanced push de");
}

#[test]
fn saved_accumulator_stays_on_the_stack_between_calls() {
    for (setup, uses, merges) in [
        ("ld b, 0x01", "b", true),
        ("ld b, 0x01", "a,b", false),
        ("rl b", "b", false),
        ("ld b, a", "b", false),
    ] {
        let asm = format!(
            "foo:\npush af\ncall f1 ; @uses=e\npop af\npush af\n{setup}\n\
             call f2 ; @uses={uses}\npop af\nor a\nret ; @live=a\n"
        );
        let buf = LineBuffer::from(LirLine::parse_legacy_lines(
            &asm.lines().map(String::from).collect::<Vec<_>>(),
        ));
        let (_, changed) = coalesce_pop_push_pairs(&buf);
        assert_eq!(changed, merges, "{asm}");
    }
}

#[test]
fn issue597_eliminates_adjacent_noop_push_pop_pairs() {
    let pos = "\
foo:
ld a, (hl)
push bc
push af
pop af
pop bc
sub 0x01
ret
";
    let buf = LineBuffer::from(LirLine::parse_legacy_lines(
        &pos.lines().map(String::from).collect::<Vec<_>>(),
    ));
    let (out, changed) = coalesce_pop_push_pairs(&buf);
    assert!(changed);
    let text = LirLine::into_legacy_lines(out.to_vec()).join("\n");
    assert!(
        !text.contains("push") && !text.contains("pop"),
        "adjacent nested push/pop pairs must be eliminated:\n{text}"
    );

    let neg_mismatch = "\
foo:
push hl
pop de
ret
";
    let buf = LineBuffer::from(LirLine::parse_legacy_lines(
        &neg_mismatch.lines().map(String::from).collect::<Vec<_>>(),
    ));
    let (_, changed) = coalesce_pop_push_pairs(&buf);
    assert!(!changed, "mismatched push hl; pop de must not be dropped");

    let neg_label = "\
foo:
push af
mid:
pop af
ret
";
    let buf = LineBuffer::from(LirLine::parse_legacy_lines(
        &neg_label.lines().map(String::from).collect::<Vec<_>>(),
    ));
    let (_, changed) = coalesce_pop_push_pairs(&buf);
    assert!(!changed, "must not drop push/pop across a label");
}

#[test]
fn issue934_forward_spilled_reg_reloads_and_drop_self_copy() {
    // Example 2 from #934: `ld a, b; ld (__aun_ram + 43), a; ...; ld a, (__aun_ram + 43); ld b, a`
    // -> `ld a, b` (dropping both the RAM reload and the self-copy `ld b, a`).
    let asm = "\
foo:
ld a, b
ld (__aun_ram + 43), a
ld a, h
add a, 0xC0
ld h, a
ld (__aun_ram + 39), hl
ld a, (__aun_ram + 43)
ld b, a
ret
";
    let mut lines = LirLine::parse_legacy_lines(&asm.lines().map(String::from).collect::<Vec<_>>());
    assert!(forward_spilled_reg_reloads(&mut lines));
    let text = LirLine::into_legacy_lines(lines).join("\n");
    assert!(
        !text.contains("ld a, (__aun_ram + 43)") && !text.contains("ld b, a"),
        "#934: reload and self-copy should fold to `ld a, b`:\n{text}"
    );
    assert!(
        text.contains("ld (__aun_ram + 39), hl\n    ld a, b\nret"),
        "#934: expected `ld a, b` in place of reload+copy:\n{text}"
    );

    // Negative: if both A and B are modified in between (`inc b; xor a`), must NOT forward.
    let neg = "\
foo:
ld a, b
ld (__aun_ram + 43), a
inc b
xor a
ld a, (__aun_ram + 43)
ret
";
    let mut lines = LirLine::parse_legacy_lines(&neg.lines().map(String::from).collect::<Vec<_>>());
    assert!(
        !forward_spilled_reg_reloads(&mut lines),
        "must not forward from clobbered register B"
    );
}

#[test]
fn rule5b_preserves_push_bc_stack_arg_for_bcd_and_annotated_calls() {
    let bcd = "\
cvi32:
    ld de, (__aun_ram + 1)
    ld hl, (__aun_ram + 3)
    ld bc, __aun_ram
    push bc
    call __aun_bcd_from_1_i32
    pop bc
    ret
";
    let got_bcd = optimize_asm(bcd);
    assert!(
        got_bcd.contains("push bc")
            && got_bcd.contains("call __aun_bcd_from_1_i32")
            && got_bcd.contains("pop bc"),
        "Rule 5b must NOT strip stack argument push/pop around __aun_bcd_from_*_i32:\n{got_bcd}"
    );

    let stack_arg = "\
caller:
    ld bc, 0x1234
    push bc
    call custom_stack_callee ; @stack_args
    pop bc
    ret
";
    let got_sa = optimize_asm(stack_arg);
    assert!(
        got_sa.contains("push bc")
            && got_sa.contains("call custom_stack_callee")
            && got_sa.contains("pop bc"),
        "Rule 5b must NOT strip push/pop around @stack_args call:\n{got_sa}"
    );
}

#[test]
fn a_pair_restored_twice_is_saved_once() {
    for (stack_args, pushes) in [("", 1), (" @stack_args", 2)] {
        let asm = format!(
            "foo:\npush bc\nld a, c\npush bc\ncall f1 ; @uses=a{stack_args}\npop bc\nld e, a\npop bc\nret ; @live=a,bc"
        );
        let buf = LineBuffer::from(LirLine::parse_legacy_lines(
            &asm.lines().map(String::from).collect::<Vec<_>>(),
        ));
        let (out, _) = coalesce_pop_push_pairs(&buf);
        let text = LirLine::into_legacy_lines(out.to_vec()).join("\n");
        assert_eq!(text.matches("push bc").count(), pushes, "{text}");
        assert_eq!(text.matches("pop bc").count(), pushes, "{text}");
    }
}

#[test]
fn countdown_helpers_blob_matches_commutative_hl_zero_and_reuses_external_helper() {
    let asm = "\
tick_a:
    ld hl, (0xEE00)
    ld a, l
    or h
    jr z, tick_a_done
    dec hl
    ld (0xEE00), hl
    ld a, l
    or h
    jr nz, tick_a_done
    ld a, 0x01
    ld (0xEE10), a
tick_a_done:
    ret ; @live=
tick_b:
    ld hl, (0xEE02)
    ld a, h
    or l
    jr z, tick_b_done
    dec hl
    ld (0xEE02), hl
    ld a, l
    or h
    jr nz, tick_b_done
    ld a, 0x02
    ld (0xEE10), a
tick_b_done:
    ret ; @live=
tick_c:
    ld hl, (0xEE04)
    ld a, l
    or h
    jr z, tick_c_done
    dec hl
    ld (0xEE04), hl
    ld a, h
    or l
    jr nz, tick_c_done
    ld a, 0x03
    ld (0xEE10), a
tick_c_done:
    ret ; @live=
";
    let mut lines = LirLine::parse_legacy_lines(&asm.lines().map(String::from).collect::<Vec<_>>());
    assert!(outline_countdown_helpers_blob(&mut lines, false, false));
    let text = LirLine::into_legacy_lines(lines).join("\n");
    assert_eq!(text.matches("call __aun_dec16_z").count(), 3, "{text}");
    assert_eq!(text.matches("__aun_dec16_z:").count(), 1, "{text}");

    // Single site in a child overlay reuses external `__aun_dec16_z` without re-emitting it.
    let single = "\
ovl_tick:
    ld hl, (0xEE65)
    ld a, h
    or l
    jr z, ovl_tick_done
    dec hl
    ld (0xEE65), hl
    ld a, h
    or l
    jr nz, ovl_tick_done
    ld a, 0x01
    ld (0xEE10), a
ovl_tick_done:
    ret ; @live=
";
    let mut ovl_lines =
        LirLine::parse_legacy_lines(&single.lines().map(String::from).collect::<Vec<_>>());
    assert!(outline_countdown_helpers_blob(&mut ovl_lines, true, false));
    let ovl_text = LirLine::into_legacy_lines(ovl_lines).join("\n");
    assert_eq!(
        ovl_text.matches("call __aun_dec16_z").count(),
        1,
        "{ovl_text}"
    );
    assert!(!ovl_text.contains("__aun_dec16_z:"), "{ovl_text}");
}
