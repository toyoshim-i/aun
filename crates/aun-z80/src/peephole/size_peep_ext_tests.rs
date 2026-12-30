use super::super::optimize_asm;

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
        !asm.contains("0xFFFF"),
        "issue #407: u32 <= 0xFFFF should lower to hi == 0 without 0xFFFF literal:\n{asm}"
    );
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
