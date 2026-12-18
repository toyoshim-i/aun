use crate::peephole::optimize_asm;

#[test]
fn issue306_branches_directly_on_bcd_equality_compare() {
    let asm = "\
tvram_update:
tvram_update_bcd_cmp_lp_2:
    ld a, (de)
    cp (hl)
    jr nz, tvram_update_bcd_cmp_diff_0
    dec hl
    dec de
    djnz tvram_update_bcd_cmp_lp_2
    xor a
    jr tvram_update_bcd_cmp_done_1
tvram_update_bcd_cmp_diff_0:
    ld a, 0x01
tvram_update_bcd_cmp_done_1:
    or a
    jr nz, tvram_update_bb1
    ret
tvram_update_bb1:
    ld a, 0x05
    ret
";
    let opt = optimize_asm(asm);
    assert!(
        opt.contains("jr nz, tvram_update_bb1")
            && !opt.contains("tvram_update_bcd_cmp_diff_0")
            && !opt.contains("or a"),
        "issue #306: expected direct branch on BCD mismatch without 0/1 materialization:\n{opt}"
    );
}

#[test]
fn issue307_commutable_cp_pair_imm16_and_a_targeted_ternary() {
    let asm = "\
tvram_update:
    ld a, (__aun_ram + 421)
    ld d, a
    ld a, c
    cp d
    jr z, tvram_update_bb168
    ld d, 0x00
    ld a, 0x01
    ret
tvram_update_bb168:
    ld d, 0x00
    ld c, 0x3D
    ld b, 0xC8
    ld a, 0x00
    ld e, 0x2B
    jr nc, tvram_update_bb73
    ld e, 0x20
tvram_update_bb73:
    ld a, e
    ld (__aun_ram + 382), a
    ld e, 0x00
    ret
";
    let opt = optimize_asm(asm);
    assert!(
        opt.contains("ld a, (__aun_ram + 421)\n    cp c\n    jr z, tvram_update_bb168")
            || opt.contains(
                "ld a, (__aun_ram + 421)\n        cp c\n        jr z, tvram_update_bb168"
            ),
        "issue #307(1): expected commutable cp without temporary ld d, a:\n{opt}"
    );
    assert!(
        opt.contains("ld bc, 0xC83D"),
        "issue #307(2): expected combined ld bc, 0xC83D:\n{opt}"
    );
    assert!(
        opt.contains("ld a, 0x2B") && opt.contains("ld a, 0x20") && !opt.contains("ld a, e"),
        "issue #307(3): expected A-targeted ternary select without ld a, e:\n{opt}"
    );
}

#[test]
fn issues322_323_325_z80_size_peepholes() {
    let asm = "\
tvram_update:
    ; #322: adjacent 8-bit imm stores -> ld hl, imm16; ld (addr), hl
    ld a, 0x24
    ld (0xFE68), a
    ld a, 0xE8
    ld (0xFE69), a
    ; #323: static 8-bit dec -> ld hl, m; dec (hl) preserving nz branch
    ld a, (__aun_ram + 891)
    dec a
    ld (__aun_ram + 891), a
    jp nz, tvram_update_bb208
    ; #325.1: commutable cp with ALU/branch in successor blocks
    ld a, (__aun_ram + 415)
    ld d, a
    ld a, c
    cp d
    jr z, tvram_update_bb88
    ld a, (__aun_ram + 416)
    and 0x01
    jr nz, tvram_update_bb88
    ld a, (__aun_ram + 416)
    and 0x02
    jr z, tvram_update_bb88
    ld d, 0x00
    ; #325.3: ld a, b; ld (hl), a -> ld (hl), b
    ld hl, (__aun_ram + 948)
    ld a, b
    ld (hl), a
    ; #325.4: dec a; or a -> drop or a before jr z
    ld a, (__aun_ram + 892)
    dec a
    or a
    ld b, a
    ld a, 0x01
    jr z, tvram_update_bb88
    ; #325.5: ld d, e; add a, d -> add a, e
    ld d, e
    add a, d
    ld d, 0x00
    ret
tvram_update_bb208:
    ld hl, 0x0000
    ld a, 0x00
    ret
tvram_update_bb88:
    ld hl, 0x0000
    ld d, 0x00
    ld a, 0x00
    ret
";
    let opt = optimize_asm(asm);
    assert!(
        opt.contains("ld hl, 0xE824") && opt.contains("ld (0xFE68), hl"),
        "issue #322: expected coalesced 16-bit store ld hl, 0xE824; ld (0xFE68), hl:\n{opt}"
    );
    assert!(
        opt.contains("ld hl, __aun_ram + 891") && opt.contains("dec (hl)"),
        "issue #323: expected ld hl, __aun_ram + 891; dec (hl):\n{opt}"
    );
    assert!(
        opt.contains("ld a, (__aun_ram + 415)\n    cp c\n    jr z, tvram_update_bb88")
            || opt
                .contains("ld a, (__aun_ram + 415)\n        cp c\n        jr z, tvram_update_bb88"),
        "issue #325.1: expected commutable cp c without ld d, a:\n{opt}"
    );
    assert!(
        opt.contains("bit 0, a") && opt.matches("ld a, (__aun_ram + 416)").count() == 1,
        "issue #325.2: expected bit 0, a eliminating reload of (__aun_ram + 416):\n{opt}"
    );
    assert!(
        opt.contains("ld (hl), b"),
        "issue #325.3: expected ld (hl), b:\n{opt}"
    );
    assert!(
        !opt.lines().any(|l| l.trim() == "or a"),
        "issue #325.4: expected redundant or a after dec a to be dropped:\n{opt}"
    );
    assert!(
        opt.contains("add a, e") && !opt.lines().any(|l| l.trim() == "ld d, e"),
        "issue #325.5: expected ld d, e; add a, d -> add a, e:\n{opt}"
    );
}

#[test]
fn issues340_342_fallthrough_label_commutable_cp_call_dead_hl_and_hl_sharing() {
    let asm = "\
tvram_update:
    ld a, 0x24
    ld (0xFE68), a
    ld a, 0xE8
    ld (0xFE69), a
    ld a, 0x02
    call helper_clobbers_hl
    ld a, (__aun_ram + 415)
    ld d, a
    ld a, c
    cp d
    jr z, tvram_update_bb88
tvram_update_bb87:
    ld d, 0x00
    ld a, (0xF055)
    ld b, a
    ld a, (0xF056)
    add a, b
    ld b, a
    ld a, (0xF057)
    add a, b
    ld b, a
    ld a, (0xF058)
    add a, b
    ld hl, 0x0000
    ret
tvram_update_bb88:
    ld d, 0x00
    ld a, 0x00
    ret
helper_clobbers_hl:
    ld hl, 0x1234
    ret
";
    let opt = optimize_asm(asm);
    assert!(
        opt.contains("ld hl, 0xE824") && opt.contains("ld (0xFE68), hl"),
        "issue #340.2: expected #322 coalescing across local call that overwrites HL:\n{opt}"
    );
    assert!(
        opt.contains("cp c\n    jr z, tvram_update_bb88")
            || opt.contains("cp c\n        jr z, tvram_update_bb88"),
        "issue #340.3: expected commutable cp across fallthrough label tvram_update_bb87:\n{opt}"
    );
    assert!(
        opt.contains("ld hl, 0xF055")
            && opt.contains("ld a, (hl)")
            && opt.contains("inc hl")
            && !opt.contains("ld a, (0xF056)")
            && !opt.contains("ld a, (0xF057)")
            && !opt.contains("ld a, (0xF058)"),
        "issue #342: expected HL base pointer sharing across 0xF055..0xF058:\n{opt}"
    );
}

#[test]
fn issue347_commutable_cp_fires_across_deep_branch_chain() {
    let asm = "\
tvram_update:
    ld a, (__aun_ram + 415)
    ld d, a
    ld a, c
    cp d
    jr z, tvram_update_bb88
tvram_update_bb87:
    sla c
    ld a, 0x01
    ld de, 0x1000
    ret
tvram_update_bb88:
    ld a, (__aun_ram + 392)
    or a
    jr nz, tvram_update_bb90
    jr z, tvram_update_bb91
tvram_update_bb90:
    or a
    jr nz, tvram_update_bb92
tvram_update_bb91:
    or a
    jr nz, tvram_update_bb92
tvram_update_bb92:
    or a
    jr nz, tvram_update_bb93
tvram_update_bb93:
    ld d, 0x00
    ld a, 0x00
    ret
";
    let opt = optimize_asm(asm);
    assert!(
        opt.contains("cp c\n    jr z, tvram_update_bb88")
            || opt.contains("cp c\n        jr z, tvram_update_bb88"),
        "issue #347: expected commutable cp across deep branch chain + sla:\n{opt}"
    );
}

#[test]
fn issue351_elides_duplicate_hl_const_and_folds_pm1_to_inc_dec() {
    let asm = "\
tvram_force_redraw:
    ld hl, 0x0001
    ld (__aun_ram + 400), hl
    ld hl, 0x0000
    ld (__aun_ram + 402), hl
    ld hl, 0x0000
    ld (__aun_ram + 404), hl
    ld hl, 0x0001
    ld (__aun_ram + 406), hl
    ld hl, 0x0000
    ld (__aun_ram + 408), hl
    ld hl, 0xFFFF
    ld (__aun_ram + 410), hl
    ret
";
    let opt = optimize_asm(asm);
    assert_eq!(
        opt.matches("ld hl, 0x0000").count(),
        0,
        "issue #351: duplicate/adjacent 0x0000 reloads should fold to dec hl / drop:\n{opt}"
    );
    assert!(
        opt.contains("dec hl") && opt.contains("inc hl"),
        "issue #351: expected inc hl and dec hl for ±1 deltas:\n{opt}"
    );
    assert!(
        !opt.contains("ld hl, 0xFFFF"),
        "issue #351: 0x0000 -> 0xFFFF should fold to dec hl:\n{opt}"
    );
}

#[test]
fn issues393_to_397_z80_peepholes() {
    let asm = "\
hud_test:
    ; #393: stack-saved arg folds to ld b, c
    ld a, c
    push af
    ld a, (__aun_ram + 664)
    ld e, a
    ld a, 0x04
    ld c, 0x3E
    ex (sp), hl
    ld b, h
    pop hl
    call tvram_flush ; @uses=a,e,c,b @live=
    ; #394: adjacent arr[c+3] / arr[c+4] -> inc hl
    ld a, c
    add a, 0x03
    ld l, a
    ld h, 0x00
    ld de, __aun_ram + 348
    add hl, de
    ld (hl), 0x5B
    ld a, c
    add a, 0x04
    ld l, a
    ld h, 0x00
    ld de, __aun_ram + 348
    add hl, de
    ld (hl), 0x5D
    ; #395: static-RAM dec before void call -> ld hl, m; dec (hl)
    ld a, (__aun_ram + 814)
    dec a
    ld (__aun_ram + 814), a
    call tvram_flush ; @uses= @live=
    ; #396.2: ld (ram), hl; ld ix, (ram) -> push hl; pop ix (when ram overwritten in block)
    ld hl, 0x1234
    ld (__aun_ram + 694), hl
    ld ix, (__aun_ram + 694)
    ld (__aun_ram + 694), hl
    ; #397.1: dead ld hl, (mem) before ld l, c; ld h, b
    ld hl, (__aun_ram + 648)
    ld l, c
    ld h, b
    ; #397.3: known-zero OR and dead reg move
    ld e, 0x00
    ld d, e
    ld a, h
    or d
    ld h, a
    ld a, c
    and 0xC0
    ld d, a
    or e
    ld e, a
    ret ; @live=h,l,e
";
    let opt = optimize_asm(asm);
    assert!(
        !opt.contains("ex (sp), hl") && opt.contains("ld b, c"),
        "issue #393: expected ld b, c without push/ex/pop:\n{opt}"
    );
    assert!(
        opt.contains("inc hl") && !opt.contains("add a, 0x04"),
        "issue #394: expected inc hl for adjacent arr[c+4]:\n{opt}"
    );
    assert!(
        opt.contains("dec (hl)"),
        "issue #395: expected ld hl, __aun_ram + 814; dec (hl):\n{opt}"
    );
    assert!(
        opt.contains("push hl")
            && opt.contains("pop ix")
            && !opt.contains("ld ix, (__aun_ram + 694)"),
        "issue #396: expected push hl; pop ix:\n{opt}"
    );
    assert!(
        !opt.contains("ld hl, (__aun_ram + 648)"),
        "issue #397.1: expected dead ld hl, (__aun_ram + 648) removed:\n{opt}"
    );
    assert!(
        !opt.contains("or d") && !opt.contains("ld d, a"),
        "issue #397.3: expected known-zero or d and dead ld d, a removed:\n{opt}"
    );
}

#[test]
fn issues401_and_403_ix_store_page_aligned_inc_l_and_push_pop_hl() {
    let asm = "\
hud_draw_relics_row:
    ; #401.3: ld a, b; ld (ix + 1), a -> ld (ix + 1), b
    ld a, b
    ld (ix + 1), a
    ; #403.1: page-aligned 0xF100 array
    ld a, (__aun_ram + 601)
    ld l, a
    ld h, 0xF1
    ld a, (ix + 0)
    ld (hl), a
    ld a, (__aun_ram + 601)
    inc a
    ld l, a
    ld h, 0xF1
    ld a, (ix + 1)
    ld (hl), a
    ld a, (__aun_ram + 601)
    inc a
    inc a
    ld l, a
    ld h, 0xF1
    ld a, (ix + 2)
    ld (hl), a
    ; #403.2: redundant save/restore around bc/d loads
    push hl
    ld bc, 0x0000
    ld d, 0x00
    pop hl
    ret ; @live=h,l
";
    let opt = optimize_asm(asm);
    assert!(
        opt.contains("ld (ix + 1), b"),
        "issue #401.3: expected ld (ix + 1), b:\n{opt}"
    );
    assert_eq!(
        opt.matches("inc l").count(),
        2,
        "issue #403.1: expected two `inc l` steps for page-aligned array:\n{opt}"
    );
    assert!(
        !opt.contains("push hl") && !opt.contains("pop hl"),
        "issue #403.2: expected useless push hl / pop hl removed:\n{opt}"
    );
}

#[test]
fn issue557_folds_ld_a_hl_to_ld_r_hl_when_a_dead() {
    let asm = "\
s3_draw_ret_x:
    ld a, (__aun_ram + 557)
    ld d, a
    ld a, (__aun_ram + 556)
    ld e, a
    ld a, (__aun_ram + 555)
    ld b, a
    ld a, (__aun_ram + 558)
    call draw ; @uses=a,b,d,e
    ret ; @live=a

keep_live_a:
    ld hl, __aun_ram + 557
    ld a, (hl)
    ld d, a
    add a, d
    ret ; @live=a
";
    let opt = optimize_asm(asm);
    let fn1: String = opt
        .lines()
        .skip_while(|l| l.trim() != "s3_draw_ret_x:")
        .skip(1)
        .take_while(|l| l.trim() != "keep_live_a:")
        .collect::<Vec<_>>()
        .join("\n");
    let fn2: String = opt
        .lines()
        .skip_while(|l| l.trim() != "keep_live_a:")
        .skip(1)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        fn1.contains("ld d, (hl)") && fn1.contains("ld e, (hl)") && fn1.contains("ld b, (hl)"),
        "issue #557: expected direct ld r, (hl) in s3_draw_ret_x:\n{fn1}"
    );
    assert!(
        !fn1.contains("ld a, (hl)"),
        "issue #557: expected no ld a, (hl) bounce in s3_draw_ret_x:\n{fn1}"
    );
    assert!(
        fn2.contains("ld a, (hl)") && fn2.contains("ld d, a"),
        "issue #557: must preserve ld a, (hl); ld d, a when A is live at ret:\n{fn2}"
    );
}

#[test]
fn issue576_folds_ld_r_ix_ld_a_r_when_r_dead() {
    let asm = "\
fold_dead_c:
    ld c, (ix + 4)
    ld a, c
    cp 0xC5
    ret c ; @live=a
    ld a, 0xC5
    ret ; @live=a

fold_dead_d_iy:
    ld d, (iy + 2)
    ld a, d
    add a, 0x01
    ret ; @live=a

keep_live_c:
    ld c, (ix + 4)
    ld a, c
    add a, c
    ret ; @live=a
";
    let opt = optimize_asm(asm);
    let extract = |name: &str, next: Option<&str>| -> String {
        opt.lines()
            .skip_while(|l| l.trim() != name)
            .skip(1)
            .take_while(|l| next.is_none_or(|n| l.trim() != n))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let fn1 = extract("fold_dead_c:", Some("fold_dead_d_iy:"));
    let fn2 = extract("fold_dead_d_iy:", Some("keep_live_c:"));
    let fn3 = extract("keep_live_c:", None);
    assert!(
        fn1.contains("ld a, (ix + 4)") && !fn1.contains("ld c, (ix + 4)"),
        "issue #576: expected direct ld a, (ix + 4):\n{fn1}"
    );
    assert!(
        fn2.contains("ld a, (iy + 2)") && !fn2.contains("ld d, (iy + 2)"),
        "issue #576: expected direct ld a, (iy + 2):\n{fn2}"
    );
    assert!(
        fn3.contains("ld c, (ix + 4)") && fn3.contains("ld a, c"),
        "issue #576: must keep ld c, (ix + 4); ld a, c when C is live:\n{fn3}"
    );
}

#[test]
fn issue580_reg_input_clamp_direct_store_clamp_and_dead_ld_c_a() {
    let asm = "\
f_reg_in:
    ld a, c
    cp 0x1A
    jr c, f_reg_in_bb134
    cp 0xF7
    jr c, f_reg_in_bb138
    ld c, 0xF6
    jr f_reg_in_bb138
f_reg_in_bb134:
    ld c, 0x1A
f_reg_in_bb138:
    ld a, c
    ret ; @live=a

f_ram_store:
    cp 0x06
    jr c, f_ram_store_bb21
    cp 0xBB
    jr c, f_ram_store_tail9000
    ld a, 0xBA
f_ram_store_tail9000:
    ld (__aun_ram + 778), a
    jr f_ram_store_bb25
f_ram_store_bb21:
    ld a, 0x06
    ld (__aun_ram + 778), a
f_ram_store_bb25:
    ret ; @live=

f_dead_ld_c_a:
    ld a, (0xF021)
    ld c, a
    cp 0x03
    jr c, f_dead_ld_c_a_bb7
    ld a, 0x03
f_dead_ld_c_a_bb7:
f_dead_ld_c_a_tail9000:
    ld (__aun_ram + 769), a
    ld b, 0x04
f_dead_ld_c_a_lp:
    push bc
    ld a, b
    call _ext_fn ; @uses=a
    pop bc
    djnz f_dead_ld_c_a_lp
    ret ; @live=b

f_live_ld_c_a_in_push_bc:
    ld a, (0xF021)
    ld c, a
    push bc
    ld a, 0x01
    call _ext_fn ; @uses=a,c
    pop bc
    ld a, c
    ret ; @live=a,b
";
    let opt = optimize_asm(asm);
    let extract = |name: &str, next: Option<&str>| -> String {
        opt.lines()
            .skip_while(|l| l.trim() != name)
            .skip(1)
            .take_while(|l| next.is_none_or(|n| l.trim() != n))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let fn1 = extract("f_reg_in:", Some("f_ram_store:"));
    let fn2 = extract("f_ram_store:", Some("f_dead_ld_c_a:"));
    let fn3 = extract("f_dead_ld_c_a:", Some("f_live_ld_c_a_in_push_bc:"));
    let fn4 = extract("f_live_ld_c_a_in_push_bc:", None);

    // #580.1: `ld a, c` two-sided clamp folds to A-register sequence without `ld c, imm` / trailing `ld a, c`.
    assert!(
        fn1.contains("ld a, c")
            && fn1.contains("ld a, 0x1A")
            && fn1.contains("ld a, 0xF6")
            && !fn1.contains("ld c, 0x"),
        "issue #580.1: expected compact A-register clamp from ld a, c:\n{fn1}"
    );
    assert_eq!(
        fn1.matches("ld a, c").count(),
        1,
        "issue #580.1: expected trailing ld a, c eliminated:\n{fn1}"
    );

    // #580.2: Direct-store two-sided clamp emits single `ld (__aun_ram + 778), a`.
    assert_eq!(
        fn2.matches("ld (__aun_ram + 778), a").count(),
        1,
        "issue #580.2: expected single RAM store after two-sided clamp:\n{fn2}"
    );
    assert!(
        fn2.contains("ld a, 0x06") && fn2.contains("ld a, 0xBA"),
        "issue #580.2: expected both clamp bounds in A:\n{fn2}"
    );

    // #580.3: Dead `ld c, a` before one-sided clamp eliminated even across `push bc ... pop bc` and `djnz`.
    assert!(
        !fn3.contains("ld c, a"),
        "issue #580.3: expected dead ld c, a removed:\n{fn3}"
    );

    // Negative soundness: `ld c, a` read inside/after `push bc ... pop bc` must be preserved.
    assert!(
        fn4.contains("ld c, a"),
        "issue #580.3 soundness: must preserve ld c, a when C is live:\n{fn4}"
    );
}

#[test]
fn issue600_folds_ld_hl_to_bc_de_when_hl_dead() {
    let asm = "\
f_imm_bc:
    ld hl, S5B_SING_F1
    ld b, h
    ld c, l
    call helper ; @uses=b,c
    ret ; @live=a

f_mem_bc:
    ld hl, (0xEC8C)
    ld b, h
    ld c, l
    call helper ; @uses=b,c
    ret ; @live=a

f_imm_de:
    ld hl, 0x1234
    ld d, h
    ld e, l
    call helper ; @uses=d,e
    ret ; @live=a

f_hl_live:
    ld hl, 0x1234
    ld b, h
    ld c, l
    add hl, bc
    ret ; @live=h,l
";
    let opt = optimize_asm(asm);
    let slice = |name: &str| {
        opt.split(&format!("{name}:"))
            .nth(1)
            .unwrap()
            .split("\n\n")
            .next()
            .unwrap()
            .to_string()
    };
    let f1 = slice("f_imm_bc");
    let f2 = slice("f_mem_bc");
    let f3 = slice("f_imm_de");
    let f4 = slice("f_hl_live");
    assert!(
        f1.contains("ld bc, S5B_SING_F1") && !f1.contains("ld b, h"),
        "issue #600: expected ld bc, S5B_SING_F1:\n{f1}"
    );
    assert!(
        f2.contains("ld bc, (0xEC8C)") && !f2.contains("ld b, h"),
        "issue #600: expected ld bc, (0xEC8C):\n{f2}"
    );
    assert!(
        f3.contains("ld de, 0x1234") && !f3.contains("ld d, h"),
        "issue #600: expected ld de, 0x1234:\n{f3}"
    );
    assert!(
        f4.contains("ld hl, 0x1234") && f4.contains("ld b, h"),
        "issue #600 soundness: must preserve ld hl when HL is live:\n{f4}"
    );
}

#[test]
fn issue601_preserves_a_eq_reg_across_cp_and_cond_branch() {
    let asm = "\
f_clamp_e:
    ld a, e
    cp 0x04
    jr c, f_clamp_e_bb6
    ld a, e
    cp 0xBD
    jr nc, f_clamp_e_bb8
    ld b, e
    ret ; @live=b
f_clamp_e_bb6:
    ld b, 0x04
    ret ; @live=b
f_clamp_e_bb8:
    ld b, 0xBD
    ret ; @live=b

f_chain_ix:
    ld e, (ix + 1)
    ld a, e
    cp 0x01
    jr z, f_chain_ix_bb1
    ld a, e
    cp 0x02
    jr z, f_chain_ix_bb2
    xor a
    ret ; @live=a
f_chain_ix_bb1:
    ld a, 0x0A
    ret ; @live=a
f_chain_ix_bb2:
    ld a, 0x14
    ret ; @live=a

f_neg_ex_de_hl:
    ld a, e
    ex de, hl
    ld a, e
    ret ; @live=a
";
    let opt = optimize_asm(asm);
    let slice = |name: &str| {
        opt.split(&format!("{name}:"))
            .nth(1)
            .unwrap()
            .split("\n\n")
            .next()
            .unwrap()
            .to_string()
    };
    let f1 = slice("f_clamp_e");
    let f2 = slice("f_chain_ix");
    let f3 = slice("f_neg_ex_de_hl");
    assert_eq!(
        f1.matches("ld a, e").count(),
        1,
        "issue #601: redundant second ld a, e after cp+jr c must be dropped:\n{f1}"
    );
    assert!(
        !f2.contains("ld e, (ix + 1)") && f2.contains("ld a, (ix + 1)"),
        "issue #601: dropping redundant ld a, e must allow ld e, (ix+1); ld a, e -> ld a, (ix+1):\n{f2}"
    );
    assert!(
        f3.contains("ex de, hl") && f3.matches("ld a, e").count() == 2,
        "issue #601 soundness: ex de, hl changes E so second ld a, e must stay:\n{f3}"
    );
}

#[test]
fn issue598_promotes_de_stride_loop_to_hl_with_hoisted_de() {
    let asm = "\
f_pre_cap:
    ld hl, 0xF000
    ex de, hl
    ld ix, 0xF0AA
    ld b, 0x06
f_pre_cap_bb5:
    ld h, d
    ld l, e
    ld a, (hl)
    or a
    jr z, f_pre_cap_bb6
    ld a, (ix + 0)
    or a
    jr z, f_pre_cap_bb8
f_pre_cap_bb6:
    ex de, hl
    ld de, 0x0005
    add hl, de
    ex de, hl
    inc ix
    djnz f_pre_cap_bb5
    xor a
    ret ; @live=a
f_pre_cap_bb8:
    ld a, 0x01
    ret ; @live=a

f_neg_de_live_exit:
    ld hl, 0xF000
    ex de, hl
    ld b, 0x04
f_neg_de_live_exit_bb1:
    ld h, d
    ld l, e
    ld a, (hl)
    or a
    jr z, f_neg_de_live_exit_found
    ex de, hl
    ld de, 0x0008
    add hl, de
    ex de, hl
    djnz f_neg_de_live_exit_bb1
    ld hl, 0x0000
    ret ; @live=h,l
f_neg_de_live_exit_found:
    ex de, hl
    ret ; @live=h,l
";
    let opt = optimize_asm(asm);
    let slice = |name: &str| {
        opt.split(&format!("{name}:"))
            .nth(1)
            .unwrap()
            .split("\n\n")
            .next()
            .unwrap()
            .to_string()
    };
    let f1 = slice("f_pre_cap");
    let f2 = slice("f_neg_de_live_exit");
    assert!(
        !f1.contains("ex de, hl")
            && !f1.contains("ld h, d")
            && !f1.contains("ld l, e")
            && f1.contains("ld hl, 0xF000")
            && f1.contains("ld de, 0x0005")
            && f1.contains("add hl, de"),
        "issue #598: stride loop must keep base pointer in HL and hoist ld de, 0x0005:\n{f1}"
    );
    let ld_de_pos = f1.find("ld de, 0x0005").unwrap();
    let bb5_pos = f1.find("f_pre_cap_bb5:").unwrap();
    assert!(
        ld_de_pos < bb5_pos,
        "issue #598: ld de, 0x0005 must be hoisted before loop header:\n{f1}"
    );
    assert!(
        f2.contains("ex de, hl"),
        "issue #598 soundness: DE live on exit must prevent hoisting:\n{f2}"
    );
}

#[test]
fn issue602_promotes_16bit_entry_spill_and_propagates_dead_copy_chain() {
    // Part 1A: free HL across multi-block function (`s5b_draw_spr16` shape)
    // Part 1B: single-exit multi-block push/pop when HL is clobbered
    let asm1 = "\
__aun_ram = 0xC000

s5b_draw_spr16:
    ld (__aun_ram + 556), bc
    sub 0x08
    cp 0x04
    jr c, s5b_draw_spr16_bb1
    ld b, a
    ld a, e
    cp 0xBD
    jr nc, s5b_draw_spr16_bb1
    ld c, a
    ld hl, (__aun_ram + 556)
    jp _push_xor_mask ; @uses=a,b,c,d,e,h,l
s5b_draw_spr16_bb1:
    ret ; @live=

f_single_exit_stack:
    ld (__aun_ram + 560), bc
    or a
    jr z, f_single_exit_stack_bb1
    ld hl, 0x1234
    ld a, (hl)
    jr f_single_exit_stack_bb2
f_single_exit_stack_bb1:
    ld a, 0x01
f_single_exit_stack_bb2:
    ld hl, (__aun_ram + 560)
    ret ; @live=a,h,l

f_neg_hl_live_early_ret:
    ld (__aun_ram + 564), bc
    or a
    jr z, f_neg_hl_live_early_ret_bb1
    ld hl, (__aun_ram + 564)
    ret ; @live=h,l
f_neg_hl_live_early_ret_bb1:
    ret ; @live=h,l
";
    let mut priv_ranges: std::collections::HashMap<String, Vec<(u16, u16)>> =
        std::collections::HashMap::new();
    priv_ranges.insert(
        "s5b_draw_spr16".to_string(),
        vec![(0xC000 + 556, 0xC000 + 558)],
    );
    priv_ranges.insert(
        "f_single_exit_stack".to_string(),
        vec![(0xC000 + 560, 0xC000 + 562)],
    );
    priv_ranges.insert(
        "f_neg_hl_live_early_ret".to_string(),
        vec![(0xC000 + 564, 0xC000 + 566)],
    );
    let opt1 = crate::peephole::optimize_asm_per_fn(asm1, &priv_ranges);
    let slice = |text: &str, name: &str| {
        text.split(&format!("{name}:"))
            .nth(1)
            .unwrap()
            .split("\n\n")
            .next()
            .unwrap()
            .to_string()
    };
    let f_hl = slice(&opt1, "s5b_draw_spr16");
    let f_stk = slice(&opt1, "f_single_exit_stack");
    let f_neg = slice(&opt1, "f_neg_hl_live_early_ret");
    assert!(
        !f_hl.contains("__aun_ram + 556") && f_hl.contains("ld h, b") && f_hl.contains("ld l, c"),
        "issue #602 Part 1A: free HL must replace __aun_ram BC spill with ld h, b; ld l, c:\n{f_hl}"
    );
    assert!(
        !f_stk.contains("__aun_ram + 560") && f_stk.contains("push bc") && f_stk.contains("pop hl"),
        "issue #602 Part 1B: single-exit multi-block spill must promote to push bc / pop hl:\n{f_stk}"
    );
    assert!(
        f_neg.contains("__aun_ram + 564"),
        "issue #602 soundness: early ret with live HL must block free-HL and stack promotion:\n{f_neg}"
    );

    // Part 2: 8-bit copy chain propagation (`ld d, a; ...; ld c, d` -> `ld c, a`)
    let asm2 = "\
s5b_xor_portal_mask:
    ld d, a
    ld a, e
    ld (__aun_ram + 746), a
    ld c, d
    ld b, 0x08
    ld a, c
    add a, b
    ret ; @live=a

f_neg_r1_live:
    ld d, a
    ld a, e
    ld (0xD000), a
    ld c, d
    jp _ext_fn ; @uses=a,c,d

f_neg_r2_clobbered:
    ld d, a
    ld a, c
    ld (0xD000), a
    ld c, d
    jp _ext_fn ; @uses=a,c
";
    let opt2 = optimize_asm(asm2);
    let p_ok = slice(&opt2, "s5b_xor_portal_mask");
    let p_neg1 = slice(&opt2, "f_neg_r1_live");
    let p_neg2 = slice(&opt2, "f_neg_r2_clobbered");
    assert!(
        p_ok.contains("ld c, a") && !p_ok.contains("ld d, a") && !p_ok.contains("ld c, d"),
        "issue #602 Part 2: dead copy chain ld d, a; ...; ld c, d must fold to ld c, a:\n{p_ok}"
    );
    assert!(
        p_neg1.contains("ld d, a") && p_neg1.contains("ld c, d"),
        "issue #602 Part 2 soundness: live D must prevent copy-chain rewrite:\n{p_neg1}"
    );
    assert!(
        p_neg2.contains("ld d, a") && p_neg2.contains("ld c, d"),
        "issue #602 Part 2 soundness: intermediate use of C must prevent copy-chain rewrite:\n{p_neg2}"
    );
}

#[test]
fn issue603_eliminates_redundant_global_reloads_and_hoists_branch_arm_loads() {
    let asm = "\
__aun_ram = 0xC000

s5b_sync_portals:
    ld a, (0xEF69)
    ld (__aun_ram + 770), a
    ld a, (0xEFAA)
    or a
    jr z, s5b_sync_portals_bb19
    ld a, (0xEF69)
    ld d, a
    ld a, (0xEFAB)
    cp d
    ret ; @live=a
s5b_sync_portals_bb19:
    xor a
    ret ; @live=a

s5b_sync_wing_side:
    or a
    jr nz, s5b_sync_wing_side_bb1
    ld a, (0xEFA0)
    jr s5b_sync_wing_side_bb2
s5b_sync_wing_side_bb1:
    ld a, (0xEFA0)
    rlca
    rlca
    rlca
    rlca
s5b_sync_wing_side_bb2:
    and 0x0F
    cp d
    ret z ; @live=
    ld a, (0xEFA0)
    or e
    ld (0xEFA0), a
    ret ; @live=

f_neg_alias_write:
    ld a, (0xEF69)
    ld (hl), b
    ld a, (0xEF69)
    ld d, a
    ld a, d
    ret ; @live=a

f_neg_volatile:
    ; @aun:volatile_begin
    ld a, (0xE000)
    ; @aun:volatile_end
    ld b, 0x01
    ; @aun:volatile_begin
    ld a, (0xE000)
    ; @aun:volatile_end
    add a, b
    ret ; @live=a
";
    let opt = optimize_asm(asm);
    let slice = |name: &str| {
        opt.split(&format!("{name}:"))
            .nth(1)
            .unwrap()
            .split("\n\n")
            .next()
            .unwrap()
            .to_string()
    };
    let f_portals = slice("s5b_sync_portals");
    let f_wing = slice("s5b_sync_wing_side");
    let f_alias = slice("f_neg_alias_write");
    let f_vol = slice("f_neg_volatile");
    assert_eq!(
        f_portals.matches("ld a, (0xEF69)").count(),
        1,
        "issue #603: s5b_sync_portals must eliminate duplicate ld a, (0xEF69):\n{f_portals}"
    );
    assert!(
        f_portals.contains("ld d, a"),
        "issue #603: s5b_sync_portals must hoist ld d, a after first load:\n{f_portals}"
    );
    assert_eq!(
        f_wing.matches("ld a, (0xEFA0)").count(),
        1,
        "issue #603: s5b_sync_wing_side must hoist arm loads and cache 3rd reload into 1 load:\n{f_wing}"
    );
    assert_eq!(
        f_alias.matches("ld a, (0xEF69)").count(),
        2,
        "issue #603 soundness: indirect (hl) write may alias 0xEF69 so reload must stay:\n{f_alias}"
    );
    assert_eq!(
        f_vol.matches("ld a, (0xE000)").count() + f_vol.matches("ld a, (hl)").count(),
        2,
        "issue #603 soundness: volatile reads must never be deduplicated:\n{f_vol}"
    );
}

#[test]
fn issue605_cse_djnz_reverse_iv() {
    let asm = "\
f_rev_iv:
    ld b, 0x02
f_rev_iv_bb1:
    ld a, 0x02
    sub b
    add a, 0x97
    ld l, a
    ld h, 0xEC
    ld a, (hl)
    or a
    jr z, f_rev_iv_bb2
    ld a, 0x02
    sub b
    ld (0xD000), a
f_rev_iv_bb2:
    djnz f_rev_iv_bb1
    ret ; @live=

f_rev_iv_call:
    push ix
    or a
    jr z, f_rev_iv_call_bb1
    ld ix, __aun_ram
    ld b, 0x04
f_rev_iv_call_bb5:
    ld a, (ix + 0)
    or a
    jr z, f_rev_iv_call_bb9
    ld a, 0x04
    sub b
    add a, 0x18
    ld l, a
    ld h, 0xC0
    ld a, (hl)
    or a
    jr z, f_rev_iv_call_bb9
    ld a, 0x04
    sub b
    ld e, (ix + 2)
    ld c, a
    ld a, (ix + 1)
    call draw_orb ; @uses=a,c,e
f_rev_iv_call_bb9:
    ld de, 0x0003
    add ix, de
    djnz f_rev_iv_call_bb5
    ld a, (__aun_ram + 28)
    pop ix
    ret ; @live=a,b
f_rev_iv_call_bb1:
    xor a
    pop ix
    ret ; @live=a,b

f_neg_b_changed:
    ld a, 0x02
    sub b
    ld (0xD000), a
    dec b
    ld a, 0x02
    sub b
    ld (0xD001), a
    ret ; @live=

f_neg_flags_live:
    ld a, 0x02
    sub b
    ld (0xD000), a
    ld a, 0x02
    sub b
    jr z, f_neg_flags_live_bb1
    ld a, 0x01
    ret ; @live=a
f_neg_flags_live_bb1:
    xor a
    ret ; @live=a
";
    let opt = optimize_asm(asm);
    let slice = |name: &str| {
        opt.split(&format!("{name}:"))
            .nth(1)
            .unwrap()
            .split("\n\n")
            .next()
            .unwrap()
            .to_string()
    };
    let f1 = slice("f_rev_iv");
    let f1c = slice("f_rev_iv_call");
    let f2 = slice("f_neg_b_changed");
    let f3 = slice("f_neg_flags_live");
    assert_eq!(
        f1.matches("sub b").count(),
        1,
        "issue #605: duplicate ld a, 0x02; sub b must be CSE'd to a single sub b:\n{f1}"
    );
    assert_eq!(
        f1c.matches("sub b").count(),
        1,
        "issue #605: duplicate ld a, 0x04; sub b before call must be CSE'd:\n{f1c}"
    );
    assert_eq!(
        f2.matches("sub b").count(),
        2,
        "issue #605 soundness: dec b invalidates cached N - b:\n{f2}"
    );
    assert_eq!(
        f3.matches("sub b").count(),
        2,
        "issue #605 soundness: live flags after second sub b must block CSE:\n{f3}"
    );
}

#[test]
fn issue608_emits_res_set_on_ix_iy_hl_across_add_ix_djnz_loop() {
    let asm = "\
s5b_tele_sweep:
    push ix
    ld ix, 0xEFC4
    ld de, 0x0006
    ld b, 0x0A
s5b_tele_sweep_bb2:
    ld a, (ix + 0)
    or a
    jr z, s5b_tele_sweep_bb6
    bit 3, (ix + 4)
    jr z, s5b_tele_sweep_bb6
    ld a, (ix + 4)
    and 0xF7
    ld (ix + 4), a
s5b_tele_sweep_bb6:
    add ix, de
    djnz s5b_tele_sweep_bb2
    pop ix
    ret ; @live=

f_set_iy_and_hl:
    ld a, (iy + 2)
    or 0x10
    ld (iy + 2), a
    ld a, (hl)
    and 0xFE
    ld (hl), a
    ret ; @live=

f_neg_a_live:
    ld a, (ix + 4)
    and 0xF7
    ld (ix + 4), a
    ret ; @live=a

f_cached_test_and_res:
    ld c, (ix + 4)
    ld a, c
    and 0x08
    jr z, f_cached_test_and_res_bb6
    ld a, c
    and 0xF7
    ld (ix + 4), a
f_cached_test_and_res_bb6:
    add ix, de
    ret ; @live=

f_neg_cached_r_live_at_target:
    ld c, (ix + 4)
    ld a, c
    and 0x08
    jr z, f_neg_cached_r_live_at_target_bb6
    ld a, c
    and 0xF7
    ld (ix + 4), a
f_neg_cached_r_live_at_target_bb6:
    ld a, c
    ret ; @live=a
";
    let opt = optimize_asm(asm);
    let slice = |name: &str| {
        opt.split(&format!("{name}:"))
            .nth(1)
            .unwrap()
            .split("\n\n")
            .next()
            .unwrap()
            .to_string()
    };
    let f1 = slice("s5b_tele_sweep");
    let f2 = slice("f_set_iy_and_hl");
    let f3 = slice("f_neg_a_live");
    let f4 = slice("f_cached_test_and_res");
    let f5 = slice("f_neg_cached_r_live_at_target");
    assert!(
        f1.contains("res 3, (ix + 4)") && !f1.contains("and 0xF7"),
        "issue #608: res 3, (ix + 4) must fold across add ix, de + djnz:\n{f1}"
    );
    assert!(
        f2.contains("set 4, (iy + 2)") && f2.contains("res 0, (hl)"),
        "issue #608: set/res must fold on (iy + d) and (hl):\n{f2}"
    );
    assert!(
        f3.contains("and 0xF7") && !f3.contains("res 3"),
        "issue #608 soundness: live A at ret must block res 3, (ix + 4):\n{f3}"
    );
    assert!(
        f4.contains("bit 3, (ix + 4)") && f4.contains("res 3, (ix + 4)") && !f4.contains("ld c,"),
        "issue #608: cached-reg bit test + RMW must fold to bit + res:\n{f4}"
    );
    assert!(
        f5.contains("ld c, (ix + 4)") && !f5.contains("res 3"),
        "issue #608 soundness: live cached reg at branch target must block Rule 3f-c:\n{f5}"
    );
}

#[test]
fn issue607_biases_hl_in_single_field_ix_loop_and_keeps_acc_in_a() {
    let asm = "\
s5b_tele_any_drawn:
    push ix
    ld c, 0x00
    ld ix, 0xEFC4
    ld b, 0x0A
    ld de, 0x0006
s5b_tele_any_drawn_bb2:
    ld a, c
    or (ix + 5)
    ld c, a
    add ix, de
    djnz s5b_tele_any_drawn_bb2
    add a, 0xFF
    ld a, 0x00
    rla
    pop ix
    ret ; @live=a

f_neg_two_fields:
    push ix
    ld c, 0x00
    ld ix, 0xEFC4
    ld b, 0x0A
    ld de, 0x0006
f_neg_two_fields_bb2:
    ld a, c
    or (ix + 4)
    or (ix + 5)
    ld c, a
    add ix, de
    djnz f_neg_two_fields_bb2
    pop ix
    ret ; @live=a

f_neg_hl_used:
    push ix
    ld ix, 0xEFC4
    ld b, 0x0A
    ld de, 0x0006
f_neg_hl_used_bb2:
    ld a, (ix + 5)
    or (hl)
    add ix, de
    djnz f_neg_hl_used_bb2
    pop ix
    ret ; @live=a

f_neg_c_live_exit:
    push ix
    ld c, 0x00
    ld ix, 0xEFC4
    ld b, 0x0A
    ld de, 0x0006
f_neg_c_live_exit_bb2:
    ld a, c
    or (ix + 5)
    ld c, a
    add ix, de
    djnz f_neg_c_live_exit_bb2
    ld a, c
    add a, c
    pop ix
    ret ; @live=a
";
    let opt = optimize_asm(asm);
    let slice = |name: &str| {
        opt.split(&format!("{name}:"))
            .nth(1)
            .unwrap()
            .split("\n\n")
            .next()
            .unwrap()
            .to_string()
    };
    let f1 = slice("s5b_tele_any_drawn");
    let f2 = slice("f_neg_two_fields");
    let f3 = slice("f_neg_hl_used");
    let f4 = slice("f_neg_c_live_exit");
    assert!(
        !f1.contains("ix")
            && f1.contains("ld hl, 0xEFC9")
            && f1.contains("or (hl)")
            && f1.contains("add hl, de")
            && f1.contains("xor a")
            && !f1.contains("ld a, c")
            && !f1.contains("ld c, a"),
        "issue #607: expected biased HL + A-register acc without IX:\n{f1}"
    );
    assert!(
        f2.contains("or (ix + 4)") && f2.contains("or (ix + 5)"),
        "issue #607 soundness: multi-field IX loop must keep IX:\n{f2}"
    );
    assert!(
        f3.contains("ld a, (ix + 5)"),
        "issue #607 soundness: loop using HL must keep IX:\n{f3}"
    );
    assert!(
        !f4.contains("ix") && f4.contains("ld c, a"),
        "issue #607 soundness: live C after loop must keep ld c, a (while still biasing HL):\n{f4}"
    );
}

#[test]
fn issue730_callee_entry_dead_regs_scales_linearly_on_large_blob() {
    // Build 50-function and 200-function (4x) streams with internal `__bb*` labels,
    // branches, and calls. With O(1) `aun_ir::lir_opt::IndexedView`, scaling must stay
    // near-linear (ratio << 16x; previously O(N^3) was ~64x).
    let build = |n_fns: usize| {
        let mut raw = Vec::with_capacity(n_fns * 44);
        for i in 0..n_fns {
            raw.push(format!("fn_{i}:"));
            for b in 0..10usize {
                raw.push(format!("fn_{i}__bb{b}:"));
                raw.push("    ld a, 0x01".to_string());
                raw.push(format!("    jr z, fn_{i}__bb{}", (b + 1) % 10));
                raw.push("    ld b, 0x02".to_string());
            }
            if i + 1 < n_fns {
                raw.push(format!("    call fn_{}", i + 1));
            }
            raw.push("    ret ; @live=a".to_string());
        }
        crate::lir::LirLine::parse_legacy_lines(&raw)
    };
    let lir_1x = build(50);
    let lir_4x = build(200);

    let t1 = std::time::Instant::now();
    let _dead_1x = super::compute_callee_entry_dead_regs(&lir_1x);
    let d1 = t1.elapsed();

    let t4 = std::time::Instant::now();
    let dead = super::compute_callee_entry_dead_regs(&lir_4x);
    let d4 = t4.elapsed();

    // Called functions (`fn_1..fn_199`) clobber `a` on entry, while uncalled `fn_0` and
    // internal `__bb*` labels are skipped.
    assert!(!dead.contains_key("fn_0"));
    assert!(!dead.contains_key("fn_1__bb0"));
    assert!(
        dead.get("fn_1")
            .is_some_and(|&m| (m & super::dead_reg_mask_bit("a")) != 0)
    );
    let ratio = d4.as_secs_f64() / d1.as_secs_f64().max(0.02);
    assert!(
        ratio < 12.0,
        "issue #730: compute_callee_entry_dead_regs 4x scaling ratio too high: 50fns={:.3}s, 200fns={:.3}s (ratio={:.2}x)",
        d1.as_secs_f64(),
        d4.as_secs_f64(),
        ratio
    );
}
