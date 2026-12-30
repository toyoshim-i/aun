use super::run_late_peep_folds;
use crate::lir::{LirLine, format_zilog_lir};

#[test]
fn issue887_fold_inc_push_dec_ld_pop_to_forward_walk() {
    let asm = "\
Game__Play__rz_draw_vfx_entry:
    ld c, (ix + 4)
    ld a, c
    and 0x20
    jr z, Game__Play__rz_draw_vfx_entry_bb1
    ld l, (ix + 2)
    ld h, (ix + 3)
    ld a, c
    cpl
    and 0x07
    or 0x70
    ld d, a
    inc hl
    inc hl
    push hl
    dec hl
    ld b, (hl)
    dec hl
    ld c, (hl)
    pop hl
    ld (__aun_ram + 39), hl
    ld e, (ix + 1)
    ld a, (ix + 0)
    jp gfx_blit_mask_alu
Game__Play__rz_draw_vfx_entry_bb1:
    ret
";
    let lines: Vec<LirLine> = asm.lines().map(LirLine::from).collect();
    let out = run_late_peep_folds(&lines);
    let got = format_zilog_lir(&out.iter().map(|l| l.item.clone()).collect::<Vec<_>>());
    assert!(
        got.contains(
            "ld c, (hl)\n    inc hl\n    ld b, (hl)\n    inc hl\n    ld (__aun_ram + 39), hl"
        ),
        "issue #887: must fold inc hl; inc hl; push hl; dec hl; ld b,(hl); dec hl; ld c,(hl); pop hl to forward walk:\n{got}"
    );
    assert!(
        !got.contains("push hl") && !got.contains("pop hl") && !got.contains("dec hl"),
        "issue #887: must eliminate push hl / pop hl / dec hl:\n{got}"
    );
}

#[test]
fn issue891_fold_ld_r_indexed_ld_a_alu_r() {
    let asm = "\
s4_step_ambient:
    ld b, 0x04
s4_step_ambient_bb22:
    ld d, (iy + 1)
    ld a, (__aun_ram + 1186)
    sub d
    add a, 0x06
    cp 0x0D
    jr nc, s4_step_ambient_bb23
    ld d, (iy + 2)
    ld a, (__aun_ram + 1187)
    sub d
    add a, 0x05
    cp 0x0B
    jr c, s4_step_ambient_bb25
s4_step_ambient_bb23:
    ld de, 0x0003
    add iy, de
    djnz s4_step_ambient_bb22
s4_step_ambient_bb25:
    ld e, (ix + 8)
    ld a, (ix + 5)
    add a, e
    ret ; @live=a
";
    let lines: Vec<LirLine> = asm.lines().map(LirLine::from).collect();
    let out = run_late_peep_folds(&lines);
    let got = format_zilog_lir(&out.iter().map(|l| l.item.clone()).collect::<Vec<_>>());
    assert!(
        got.contains("ld a, (__aun_ram + 1186)\n    sub (iy + 1)")
            && got.contains("ld a, (__aun_ram + 1187)\n    sub (iy + 2)")
            && got.contains("ld a, (ix + 5)\n    add a, (ix + 8)"),
        "issue #891: must fold ld r,(ix/iy+d); ld a,X; <alu> r into ld a,X; <alu> (ix/iy+d):\n{got}"
    );
    assert!(
        !got.contains("ld d, (iy + 1)")
            && !got.contains("ld d, (iy + 2)")
            && !got.contains("ld e, (ix + 8)"),
        "issue #891: scratch indexed loads must be eliminated:\n{got}"
    );
}

#[test]
fn issue944_shr16_by_2_and_3_via_rra_and_xor_add_const_fold() {
    let asm = "\
shr3_to_c:
    srl h
    rr l
    srl h
    rr l
    srl h
    rr l
    ld c, l
    ret ; @live=c
shr2_signed_to_a:
    sra h
    rr l
    sra h
    rr l
    ld a, l
    ret ; @live=a
shr3_full_hl:
    srl h
    rr l
    srl h
    rr l
    srl h
    rr l
    ret ; @live=h,l
addr_page_hi:
    ld l, a
    xor a
    add a, 0xEC
    ld h, a
    ret ; @live=h,l
shr3_live_a_preserved:
    srl h
    rr l
    srl h
    rr l
    srl h
    rr l
    ret ; @live=a,h,l
";
    let lines: Vec<LirLine> = asm.lines().map(LirLine::from).collect();
    let out = run_late_peep_folds(&lines);
    let got = format_zilog_lir(&out.iter().map(|l| l.item.clone()).collect::<Vec<_>>());
    assert!(
        got.contains(
            "shr3_to_c:\n    ld a, l\n    srl h\n    rra\n    srl h\n    rra\n    srl h\n    rra\n    ld c, a"
        ),
        "issue #944: >> 3 into C must use ld a, l; 3*(srl h; rra); ld c, a:\n{got}"
    );
    assert!(
        got.contains(
            "shr2_signed_to_a:\n    ld a, l\n    sra h\n    rra\n    sra h\n    rra\n    ret"
        ),
        "issue #944: signed >> 2 into A must drop trailing ld a, l:\n{got}"
    );
    assert!(
        got.contains(
            "shr3_full_hl:\n    ld a, l\n    srl h\n    rra\n    srl h\n    rra\n    srl h\n    rra\n    ld l, a"
        ),
        "issue #944: full HL >> 3 must rotate through A and restore L:\n{got}"
    );
    assert!(
        got.contains("addr_page_hi:\n    ld l, a\n    ld h, 0xEC\n    ret"),
        "issue #944: xor a; add a, 0xEC; ld h, a must fold to ld h, 0xEC:\n{got}"
    );
    assert!(
        got.contains(
            "shr3_live_a_preserved:\n    srl h\n    rr l\n    srl h\n    rr l\n    srl h\n    rr l"
        ),
        "issue #944: must preserve srl h; rr l when A is live after:\n{got}"
    );
}

#[test]
fn issue945_page_add_avoids_de_clobber_and_folds_spill_to_ex_de_hl() {
    let asm = "\
__aun_ram = 0xE000
restore_2x5:
    ld de, 0xC000
    add hl, de
    ld (__aun_ram), hl
    ld hl, (__aun_ram + 3)
    ld de, 0xC000
    add hl, de
    push bc
    ld de, (__aun_ram)
    ld a, (hl)
    ld (de), a
    pop bc
    ret ; @live=
blit_bb8:
    ld de, 0xC000
    add hl, de
    ld a, c
    or a
    ret z ; @live=
    ld (hl), a
    ret ; @live=
";
    let lines: Vec<LirLine> = asm.lines().map(LirLine::from).collect();
    let mut priv1 = std::collections::HashMap::new();
    priv1.insert("restore_2x5".to_string(), vec![(0xE000, 0xE010)]);
    let out = super::run_late_peep_folds_with_priv(&lines, &priv1);
    let got = format_zilog_lir(&out.iter().map(|l| l.item.clone()).collect::<Vec<_>>());
    assert!(
        !got.contains("ld de, 0xC000"),
        "issue #945: expected both ld de, 0xC000; add hl, de sites lowered via ld a, h; add a, 0xC0; ld h, a:\n{got}"
    );
    assert!(
        got.contains("add a, 0xC0\n    ld h, a\n    ex de, hl\n    ld hl, (__aun_ram + 3)"),
        "issue #945: expected spill/reload folded to ex de, hl once DE is preserved:\n{got}"
    );
    assert!(
        !got.contains("ld (__aun_ram), hl") && !got.contains("ld de, (__aun_ram)"),
        "issue #945: dead __aun_ram spill and reload should be eliminated:\n{got}"
    );

    // #945 reopen: compiler-emitted strided `ldi` block (`@aun:asm_begin @uses=h,l,d,e
    // @clobbers=a,b,c,d,e,h,l` with `ld bc, 0x0050; ldi; ...`) must not block page-add
    // lowering or `fold_hl_spill_to_ex_de_hl` (even when `__aun_ram` is reused later).
    let asm_sldi = "\
__aun_ram = 0xE000
_gfx_restore_balls_2x5:
    ld de, 0xC000
    add hl, de
    ld (__aun_ram), hl
    ld hl, (__aun_ram + 3)
    ld de, 0xC000
    add hl, de
    push bc
    ld de, (__aun_ram)
; @aun:asm_begin @uses=h,l,d,e @clobbers=a,b,c,d,e,h,l
    ld bc, 0x0050
    ldi
    ldi
    add hl, bc
    ex de, hl
    add hl, bc
    ex de, hl
    ldi
    ldi
; @aun:asm_end
    pop bc
    ld hl, 0x1234
    ld (__aun_ram), hl
    ld de, (__aun_ram)
    ret ; @live=d,e
_gfx_save_draw_2x5:
    ld a, 0x90
    out (0x35), a
    ld de, 0xC000
    add hl, de
    ex de, hl
    ld hl, 0xC000
    add hl, bc
    push bc
; @aun:asm_begin @uses=h,l,d,e @clobbers=a,b,c,d,e,h,l
    ld bc, 0x0050
    ldi
    ldi
; @aun:asm_end
    pop bc
    ret ; @live=
";
    let lines_sldi: Vec<LirLine> = asm_sldi.lines().map(LirLine::from).collect();
    let mut priv2 = std::collections::HashMap::new();
    priv2.insert("_gfx_restore_balls_2x5".to_string(), vec![(0xE000, 0xE010)]);
    let out_sldi = super::run_late_peep_folds_with_priv(&lines_sldi, &priv2);
    let got_sldi = format_zilog_lir(&out_sldi.iter().map(|l| l.item.clone()).collect::<Vec<_>>());
    assert!(
        !got_sldi.contains("ld de, 0xC000"),
        "issue #945 reopen: expected all ld de, 0xC000 before strided ldi lowered:\n{got_sldi}"
    );
    assert!(
        got_sldi.contains("add a, 0xC0\n    ld h, a\n    ex de, hl\n    ld hl, (__aun_ram + 3)"),
        "issue #945 reopen: expected spill/reload folded to ex de, hl before strided ldi:\n{got_sldi}"
    );

    // #945 reopen 2: `_gfx_restore_balls_2x5` writes `__aun_ram` in the prologue, loops over
    // balls calling `gvram_off_lut`, and spills/reloads `__aun_ram` inside the loop. Because
    // `__aun_ram` is a private uchiguri slot of `_gfx_restore_balls_2x5`, `call` cannot touch it
    // and the spill/reload inside the loop folds to `ex de, hl`.
    let asm_loop = "\
__aun_ram = 0xE000
_gfx_restore_balls_2x5:
    ld (__aun_ram + 2), a
    ld (__aun_ram), de
    ld b, 0x04
_gfx_restore_balls_2x5_bb1:
    ld a, c
    or a
    jp z, __aun_bank_exit_HighWindow_HighMainRam_ei_d0
    call gvram_off_lut__ovlclone_0_4 ; @uses=a,e
    ld a, h
    add a, 0xC0
    ld h, a
    ld (__aun_ram), hl
    ld hl, (__aun_ram + 3)
    ld a, h
    add a, 0xC0
    ld h, a
    push bc
    ld de, (__aun_ram)
; @aun:asm_begin @uses=h,l,d,e @clobbers=a,b,c,d,e,h,l
    ld bc, 0x0050
    ldi
    ldi
; @aun:asm_end
    pop bc
    djnz _gfx_restore_balls_2x5_bb1
    ret ; @live=
";
    let lines_loop: Vec<LirLine> = asm_loop.lines().map(LirLine::from).collect();
    let mut priv_ranges = std::collections::HashMap::new();
    priv_ranges.insert("_gfx_restore_balls_2x5".to_string(), vec![(0xE000, 0xE010)]);
    let out_loop = super::run_late_peep_folds_with_priv(&lines_loop, &priv_ranges);
    let got_loop = format_zilog_lir(&out_loop.iter().map(|l| l.item.clone()).collect::<Vec<_>>());
    assert!(
        got_loop.contains("add a, 0xC0\n    ld h, a\n    ex de, hl\n    ld hl, (__aun_ram + 3)")
            && !got_loop.contains("ld (__aun_ram), hl")
            && !got_loop.contains("ld de, (__aun_ram)"),
        "issue #945 reopen 2: expected loop spill/reload folded to ex de, hl despite prologue write & call:\n{got_loop}"
    );
}
