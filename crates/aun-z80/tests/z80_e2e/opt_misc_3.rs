use super::*;

#[test]
fn z80_e2e_issue624_clamp16_in_scan_loop_cold_region() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        struct Proj {
            kind: u8,
            sx: u8,
            vx: i8,
            pad: u8,
        }

        static mut PROJS: [Proj; 8] @ 0xC100;
        static mut OUT_EX: [u8; 8] @ 0xC200;
        static mut OUT_CNT: u8 @ 0xC210;

        #[inline(never)]
        fn push_res(ex: u8) {
            let idx: u8 = OUT_CNT;
            OUT_EX[idx] = ex;
            OUT_CNT = idx +% 1u8;
        }

        #[inline(never)]
        fn scan_projs() {
            for pi in 0u8..8u8 {
                let p: &Proj = &PROJS[pi];
                if p.kind == 2u8 {
                    let ex: u8 = ((p.sx as i16) +% ((p.vx as i16) << 5i16)) as| u8 in 24..=248;
                    push_res(ex);
                }
            }
        }

        pub fn main() {
            OUT_CNT = 0u8;
            // 0: skipped (kind != 2)
            PROJS[0].kind = 0u8;
            PROJS[0].sx = 100u8;
            PROJS[0].vx = 0i8;
            // 1: negative -> clamp to 24 (10 + (-3 << 5) = -86)
            PROJS[1].kind = 2u8;
            PROJS[1].sx = 10u8;
            PROJS[1].vx = -3i8;
            // 2: below lo -> clamp to 24 (20 + 0 = 20)
            PROJS[2].kind = 2u8;
            PROJS[2].sx = 20u8;
            PROJS[2].vx = 0i8;
            // 3: exact lo -> 24
            PROJS[3].kind = 2u8;
            PROJS[3].sx = 24u8;
            PROJS[3].vx = 0i8;
            // 4: in range -> 100 + (2 << 5) = 164
            PROJS[4].kind = 2u8;
            PROJS[4].sx = 100u8;
            PROJS[4].vx = 2i8;
            // 5: exact hi -> 248
            PROJS[5].kind = 2u8;
            PROJS[5].sx = 248u8;
            PROJS[5].vx = 0i8;
            // 6: above hi (<=255) -> clamp to 248 (250)
            PROJS[6].kind = 2u8;
            PROJS[6].sx = 250u8;
            PROJS[6].vx = 0i8;
            // 7: > 255 -> clamp to 248 (200 + (4 << 5) = 328)
            PROJS[7].kind = 2u8;
            PROJS[7].sx = 200u8;
            PROJS[7].vx = 4i8;

            scan_projs();
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #624");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #624");
    let asm = &out.asm_listing;
    let fn_start = asm.find("scan_projs:").expect("scan_projs");
    let rest = &asm[fn_start..];
    let fn_end = rest[1..].find("\n\n").map_or(rest.len(), |i| i + 1);
    let body = &rest[..fn_end];
    assert!(
        !body.contains("__aun_cmp_s16"),
        "issue #624: expected H==0 + 8-bit cp fast-path without __aun_cmp_s16 in scan_projs:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xC210], 7, "expected 7 matching projections");
    assert_eq!(&cpu.ram[0xC200..0xC207], &[24, 24, 24, 164, 248, 248, 248]);
}

#[test]
fn z80_e2e_issue626_zero_init_unsigned_loop_guard() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        static mut PIL_CNT: u8 @ 0xC100;
        static mut PIL_X: [u8; 4] @ 0xC104;
        static mut OUT_SUM: u8 @ 0xC110;
        static mut OUT_RES: [u8; 5] @ 0xC120;

        #[inline(never)]
        fn accum_pil(sx: u8) {
            OUT_SUM = OUT_SUM +% sx;
            if sx == 255u8 {
                PIL_CNT = 0u8;
            }
        }

        #[inline(never)]
        fn render_pils() {
            let pcnt: u8 = PIL_CNT;
            for c in 0u8..pcnt {
                let sx: u8 = PIL_X[c as! u8 in 0..=3] +% 16u8;
                accum_pil(sx);
            }
            OUT_SUM = OUT_SUM +% 1u8;
        }

        pub fn main() {
            PIL_X[0] = 10u8;
            PIL_X[1] = 20u8;
            PIL_X[2] = 30u8;
            PIL_X[3] = 40u8;
            for k in 0u8..5u8 {
                PIL_CNT = k;
                OUT_SUM = 0u8;
                render_pils();
                OUT_RES[k] = OUT_SUM;
            }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #626");
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #626");
    let asm = &out.asm_listing;
    let fn_start = asm.find("render_pils:").expect("render_pils");
    let rest = &asm[fn_start..];
    let fn_end = rest[1..].find("\n\n").map_or(rest.len(), |i| i + 1);
    let body = &rest[..fn_end];
    assert!(
        body.contains("or a")
            && !body.contains("ld c, 0x00\n    ld a, c\n    cp b")
            && !body.contains("ld b, 0x00\n    ld a, b\n    cp c"),
        "issue #626: expected zero-init loop guard simplified to `or a; jr z`:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(
        &cpu.ram[0xC120..0xC125],
        &[1, 27, 27 + 36, 27 + 36 + 46, 27 + 36 + 46 + 56]
    );
}

#[test]
fn z80_e2e_issue625_consecutive_bits_field_writes_no_dead_ix_store() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        #[bits]
        struct TeleMeta {
            color: u8 in 0..=7,
            seen: bool,
            phase: u8 in 0..=15,
        }

        struct TeleSlot {
            x: u8,
            y: u8,
            vx: u8,
            vy: u8,
            meta: TeleMeta,
        }

        static mut SLOT: TeleSlot @ 0xC100;
        static mut OUT_OLD_PH: u8 @ 0xC110;
        static mut OUT_META: u8 @ 0xC111;

        #[inline(never)]
        fn tele_step(sl: &mut TeleSlot, dx: u8) {
            sl.x = sl.x +% dx;
            let ph: u8 = sl.meta.phase;
            sl.meta.seen = true;
            sl.meta.phase = (ph +% 1u8) & 15u8;
            OUT_OLD_PH = ph;
        }

        pub fn main() {
            SLOT.x = 10u8;
            SLOT.y = 20u8;
            SLOT.vx = 1u8;
            SLOT.vy = 2u8;
            SLOT.meta.color = 5u8;
            SLOT.meta.seen = false;
            SLOT.meta.phase = 6u8;
            tele_step(&mut SLOT, 3u8);
            OUT_META = (SLOT.meta.color) | (if SLOT.meta.seen { 8u8 } else { 0u8 }) | (SLOT.meta.phase << 4u8);
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #625");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #625");
    let asm = &out.asm_listing;
    let fn_start = asm.find("tele_step:").expect("tele_step");
    let rest = &asm[fn_start..];
    let fn_end = rest[1..].find("\n\n").map_or(rest.len(), |i| i + 1);
    let body = &rest[..fn_end];
    let store_count = body.matches("ld (ix + 4), ").count();
    assert!(
        store_count <= 1,
        "issue #625: expected at most one writeback to (ix + 4) on consecutive #[bits] writes, got {store_count}:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xC100], 13);
    assert_eq!(cpu.ram[0xC110], 6);
    assert_eq!(cpu.ram[0xC111], 5 | 8 | (7 << 4));
}

#[test]
fn z80_e2e_issue621_u8_table_lookup_reorders_ld_de_and_outlines() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        const T0: [u8; 7] = [3, 5, 7, 11, 13, 17, 19];
        const T1: [u8; 7] = [2, 4, 6, 8, 10, 12, 14];
        const T2: [u8; 7] = [1, 3, 5, 7, 9, 11, 13];
        const T3: [u8; 7] = [10, 20, 30, 40, 50, 60, 70];
        const T4: [u8; 7] = [9, 8, 7, 6, 5, 4, 3];

        static mut IDX: [u8; 5] @ 0xC100;
        static mut OUT: [u8; 5] @ 0xC110;

        #[inline(never)]
        fn lookup_all() {
            OUT[0] = T0[IDX[0] as! u8 in 0..=6];
            OUT[1] = T1[IDX[1] as! u8 in 0..=6];
            OUT[2] = T2[IDX[2] as! u8 in 0..=6];
            OUT[3] = T3[IDX[3] as! u8 in 0..=6];
            OUT[4] = T4[IDX[4] as! u8 in 0..=6];
        }

        pub fn main() {
            IDX[0] = 2u8;
            IDX[1] = 3u8;
            IDX[2] = 4u8;
            IDX[3] = 5u8;
            IDX[4] = 6u8;
            lookup_all();
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #621");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #621");
    let asm = &out.asm_listing;
    assert!(
        !asm.contains("ld l, a\n    ld h, 0x00\n    ld de,"),
        "issue #621: ld de, SYM must precede ld l, a; ld h, 0x00:\n{asm}"
    );
    assert!(
        asm.contains("__aun_out_"),
        "issue #621: expected 5-byte u8 table lookup suffix to outline across 5 distinct tables in size mode:\n{asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(&cpu.ram[0xC110..0xC115], &[7, 8, 9, 60, 3]);
}

#[test]
fn z80_e2e_issue620_no_hl_ram_pair_bounce_on_16bit_arg_and_lerp() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        static mut OUT_LO: u8 @ 0xC100;
        static mut OUT_HI: u8 @ 0xC101;
        static mut ARG_A: u8 @ 0xC102;
        static mut ARG_E: u8 @ 0xC103;
        static mut ARG_X: u8 @ 0xC104;

        #[inline(never)]
        fn draw_spr16(a: u8, e: u8, addr: u16, x: u8) {
            OUT_LO = (addr as u8) +% a;
            OUT_HI = ((addr >> 8u16) as u8) +% e +% x;
        }

        #[inline(never)]
        fn caller_helper(base: u16, off: u16) {
            let ptr: u16 = base +% off;
            let a: u8 = ARG_A;
            let e: u8 = ARG_E;
            let x: u8 = ARG_X;
            draw_spr16(a, e, ptr, x);
        }

        pub fn main() {
            ARG_A = 3u8;
            ARG_E = 5u8;
            ARG_X = 7u8;
            caller_helper(0x1230u16, 0x0104u16);
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #620");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #620");
    let asm = &out.asm_listing;
    let fn_start = asm.find("caller_helper:").expect("caller_helper");
    let rest = &asm[fn_start..];
    let fn_end = rest[1..].find("\n\n").map_or(rest.len(), |i| i + 1);
    let body = &rest[..fn_end];
    assert!(
        !body.contains("ld bc, (__aun_ram") && !body.contains("ld de, (__aun_ram"),
        "issue #620: expected no 16-bit __aun_ram spill bounce in caller_helper:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xC100], 0x34u8.wrapping_add(3));
    assert_eq!(cpu.ram[0xC101], 0x13u8.wrapping_add(5).wrapping_add(7));
}

#[test]
fn z80_e2e_issue622_defer_a_call_arg_avoids_push_pop_af() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        struct Slot {
            x0: u8,
            y0: u8,
            x1: u8,
            y1: u8,
            meta: u8,
        }

        static mut SLOT: Slot @ 0xC100;
        static mut SLOT2: Slot @ 0xC120;
        static mut OUT: [u8; 3] @ 0xC110;

        #[inline(never)]
        fn draw_line(col: u8, x0: u8, y0: u8, x1: u8, y1: u8) {
            OUT[0] = col;
            OUT[1] = x0 +% x1;
            OUT[2] = y0 +% y1;
        }

        #[inline(never)]
        fn tele_xor_dash(sl: &mut Slot, ax: u8, ay: u8, bx: u8, by: u8) {
            let col: u8 = sl.meta & 7u8;
            draw_line(col, ax, ay, bx, by);
        }

        pub fn main() {
            SLOT2.meta = 0x11u8;
            tele_xor_dash(&mut SLOT2, 1u8, 2u8, 3u8, 4u8);
            SLOT.meta = 0x55u8;
            tele_xor_dash(&mut SLOT, 10u8, 20u8, 30u8, 40u8);
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #622");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #622");
    let asm = &out.asm_listing;
    let fn_start = asm.find("tele_xor_dash:").expect("tele_xor_dash");
    let rest = &asm[fn_start..];
    let fn_end = rest[1..].find("\n\n").map_or(rest.len(), |i| i + 1);
    let body = &rest[..fn_end];
    assert!(
        !body.contains("push af\n    ld a, (__aun_ram"),
        "issue #622: expected no push af around __aun_ram arg loads in tele_xor_dash:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(&cpu.ram[0xC110..0xC113], &[5, 40, 60]);
}

#[test]
fn z80_e2e_issue623_walks_consecutive_ram_arg_loads_via_hl() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        static mut OUT: [u8; 4] @ 0xC100;
        static mut SEED: [u8; 4] @ 0xC110;

        #[inline(never)]
        fn clobber_all() {
            OUT[3] = OUT[3] +% 1u8;
            if OUT[3] == 99u8 {
                SEED[0] = 0u8;
                SEED[1] = 0u8;
                SEED[2] = 0u8;
                SEED[3] = 0u8;
            }
        }

        extern "asm" {
            fn take_bcde(b: u8 in b, c: u8 in c, d: u8 in d, e: u8 in e) clobbers(a, f, b, c, d, e, h, l);
        }

        #[inline(never)]
        fn dispatch_four(p0: u8, p1: u8, p2: u8, p3: u8, p4: u8, p5: u8) {
            let x0: u8 = p0 +% 1u8;
            let x1: u8 = p1 +% 2u8;
            let x2: u8 = p2 +% 3u8;
            let x3: u8 = p3 +% 4u8;
            take_bcde(x0, x1, x2, x3);
            if OUT[0] != 0u8 {
                clobber_all();
                take_bcde(x0, x1, x2, x3);
                take_bcde(p4, p5, x0, x1);
            }
            OUT[0] = p4 +% p5 +% x2 +% x3;
        }

        pub fn main() {
            SEED[0] = 10u8;
            SEED[1] = 20u8;
            SEED[2] = 30u8;
            SEED[3] = 40u8;
            dispatch_four(SEED[0], SEED[1], SEED[2], SEED[3], 5u8, 6u8);
        }
    "#;
    let ext_asm = r#"
take_bcde:
    ld a, b
    ld (0xC100), a
    ld a, c
    ld (0xC101), a
    ld a, d
    ld (0xC102), a
    ld a, e
    add a, 1
    ld (0xC103), a
    ret
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #623");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[ext_asm], CompileOptions::release())
        .expect("z80 #623");
    let asm = &out.asm_listing;
    let fn_start = asm.find("dispatch_four:").expect("dispatch_four");
    let rest = &asm[fn_start..];
    let fn_end = rest[1..].find("\n\n").map_or(rest.len(), |i| i + 1);
    let body = &rest[..fn_end];
    assert!(
        body.contains("ld b, (hl)") || body.contains("ld c, (hl)") || body.contains("ld d, (hl)"),
        "issue #623: expected HL walk (ld r, (hl)) for 4 nearby __aun_ram arg loads:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(&cpu.ram[0xC100..0xC104], &[88, 6, 11, 23]);
}

#[test]
fn z80_e2e_issue619_remat_unmodified_static_across_no_cb_extern_and_ix_fields() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        struct BossState {
            hp: u8,
            atk_mode: u8,
            timer: u8,
        }

        struct Proj {
            kind: u8,
            pad0: u8,
            pad1: u8,
            pad2: u8,
            sx: u8,
            sy: u8,
        }

        static mut BOSS: BossState;
        static mut OUT: [u8; 4] @ 0xC100;

        #[no_callback]
        extern "asm" {
            fn put_spr(x: u8 in a, y: u8 in e) clobbers(a, f, b, c, d, e, h, l);
        }

        #[inline(never)]
        fn render_boss_anim() {
            let am: u8 = BOSS.atk_mode;
            put_spr(1u8, am);
            if am == 2u8 {
                put_spr(2u8, BOSS.timer);
            } else {
                put_spr(3u8, am);
            }
            OUT[3] = am;
        }

        #[inline(never)]
        fn render_proj(p: &mut Proj) {
            let sx: u8 = p.sx;
            let sy: u8 = p.sy;
            if p.kind == 1u8 {
                OUT[0] = sx;
                OUT[1] = sy;
            } else {
                OUT[0] = sy;
                OUT[1] = sx;
            }
            OUT[2] = sx +% sy;
        }

        static mut PROJ: Proj @ 0xC120;

        pub fn main() {
            BOSS.hp = 10u8;
            BOSS.atk_mode = 3u8;
            BOSS.timer = 7u8;
            render_boss_anim();
            PROJ.kind = 1u8;
            PROJ.sx = 12u8;
            PROJ.sy = 34u8;
            render_proj(&mut PROJ);
        }
    "#;
    let ext_asm = r#"
put_spr:
    ld (0xC130), a
    ld a, e
    ld (0xC131), a
    ret
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #619");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[ext_asm], CompileOptions::release())
        .expect("z80 #619");
    let asm = &out.asm_listing;
    let fn_start = asm.find("render_boss_anim:").expect("render_boss_anim");
    let rest = &asm[fn_start..];
    let fn_end = rest[1..].find("\n\n").map_or(rest.len(), |i| i + 1);
    let body = &rest[..fn_end];
    // `am` should be rematerialized directly from `BOSS.atk_mode`, not stored to a separate spill slot!
    assert!(
        !body.contains("ld (__aun_ram +"),
        "issue #619: expected unmodified private static BOSS.atk_mode rematerialized without __aun_ram spill:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xC100], 12);
    assert_eq!(cpu.ram[0xC101], 34);
    assert_eq!(cpu.ram[0xC102], 46);
    assert_eq!(cpu.ram[0xC103], 3);
    assert_eq!(cpu.ram[0xC130], 3);
    assert_eq!(cpu.ram[0xC131], 3);
}

#[test]
fn z80_e2e_issue627_internal_abi_uses_free_b_d_with_ix_and_runtime_args() {
    let src = r#"
        target test : z80 {
            space Rom @ 0x0000..0x3FFF;
            space Ram @ 0xC000..0xDFFF;
            stack Sp  @ 0xDF00..0xDFFF;
        }

        const SPR: [u8; 4] = [10u8, 20u8, 30u8, 40u8];
        const SPR2: [u8; 4] = [10u8, 20u8, 30u8, 40u8];
        static mut SEC: [u8; 8] @ 0xC100;
        static mut OUT: [u8; 8] @ 0xC120;
        static mut ARGS: [u8; 6] @ 0xC130;

        // Example 1: (u8, u8, ptr, u8) -> A, E, BC, D (runtime color, zero __aun_ram arg spill!)
        #[inline(never)]
        fn draw_spr16(sx: u8, sy: u8, ptr: &const [u8; 4], color: u8) {
            OUT[0] = sx +% sy +% ptr[1] +% color;
        }

        // Example 2: (&mut u8, u8, u8, u8, u8) -> IX, E, C, B, D (zero __aun_ram arg spills!)
        #[inline(never)]
        fn tele_push_sec(sec: &mut u8, x0: u8, y0: u8, x1: u8, color: u8) {
            let idx: u8 = *sec;
            *sec = idx +% 1u8;
            OUT[1] = idx +% x0 +% y0;
            OUT[2] = x1 +% color;
        }

        // Example 3: (u8, u8, u8, u8, u8, u8) -> A, E, C, B, D + 1 spilled arg
        #[inline(never)]
        fn tele_step(slot: u8, x0: u8, y0: u8, x1: u8, y1: u8, color: u8) {
            OUT[3] = slot +% x0 +% y0;
            OUT[4] = x1 +% y1 +% color;
        }

        #[inline(never)]
        fn driver() {
            draw_spr16(ARGS[0], ARGS[1], &SPR2, ARGS[2]);
            draw_spr16(ARGS[0], ARGS[1], &SPR, ARGS[2]);
            tele_push_sec(&mut SEC[0], ARGS[0], ARGS[1], ARGS[2], ARGS[3]);
            tele_step(ARGS[0], ARGS[1], ARGS[2], ARGS[3], ARGS[4], ARGS[5]);
        }

        pub fn main() {
            SEC[0] = 2u8;
            ARGS[0] = 3u8;
            ARGS[1] = 5u8;
            ARGS[2] = 7u8;
            ARGS[3] = 11u8;
            ARGS[4] = 13u8;
            ARGS[5] = 17u8;
            driver();
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #627");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #627");
    let asm = &out.asm_listing;
    let fn_start = asm.find("driver:").expect("driver");
    let rest = &asm[fn_start..];
    let fn_end = rest[1..].find("\n\n").map_or(rest.len(), |i| i + 1);
    let body = &rest[..fn_end];
    // Neither `draw_spr16` nor `tele_push_sec` should spill any argument to `__aun_ram`!
    // Only `tele_step`'s 6th argument (`color`) should write a single `__aun_ram` slot.
    let ram_arg_stores = body.matches("ld (__aun_ram").count();
    assert!(
        ram_arg_stores <= 1,
        "issue #627: expected at most 1 __aun_ram arg store across all 3 calls (only 6th arg of tele_step), got {ram_arg_stores}:\n{body}"
    );
    assert!(
        !body.contains("ex (sp), hl"),
        "issue #627: expected direct loading into B/D without stack staging:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xC100], 3);
    assert_eq!(cpu.ram[0xC120], 3 + 5 + 20 + 7);
    assert_eq!(cpu.ram[0xC121], 2 + 3 + 5);
    assert_eq!(cpu.ram[0xC122], 7 + 11);
    assert_eq!(cpu.ram[0xC123], 3 + 5 + 7);
    assert_eq!(cpu.ram[0xC124], 11 + 13 + 17);
}

#[test]
fn z80_e2e_issue627_callee_keeps_untouched_d_and_tail_call_reg_args() {
    let src = r#"
        target test_t : z80 {
            space Rom : code @ 0x0000..0x7FFF;
            space Ram : ram  @ 0xC000..0xDFFF;
            stack Stack      @ 0xDF00..0xDFFF;
        }

        const SPR: [u8; 4] = [10u8, 20u8, 30u8, 40u8];
        const SPR2: [u8; 4] = [10u8, 20u8, 30u8, 40u8];
        static mut SEC: [u8; 2] @ 0xC100;
        static mut ARGS: [u8; 8] @ 0xC110;
        static mut OUT: [u8; 8] @ 0xC120;

        #[inline(never)]
        fn push_xor_mask(color: u8, col: u8, row: u8, ptr: &const [u8; 4]) {
            OUT[0] = color;
            OUT[1] = col;
            OUT[2] = row;
            OUT[3] = ptr[1];
        }

        // Mirrors `s5b_draw_spr16`: `color` arrives in `D` and is untouched until the tail call!
        #[inline(never)]
        fn draw_spr16(sx: u8, sy: u8, ptr: &const [u8; 4], color: u8) {
            if sx >= 200u8 || sy >= 200u8 {
                return;
            }
            let col: u8 = sx >> 3u8;
            let row: u8 = sy +% 4u8;
            push_xor_mask(color, col, row, ptr);
        }

        #[inline(never)]
        fn tele_step(slot: u8, x0: u8, y0: u8, x1: u8, y1: u8, color: u8) {
            OUT[4] = slot;
            OUT[5] = x0 +% y0;
            OUT[6] = x1 +% y1;
            OUT[7] = color;
        }

        // Mirrors `s5b_tele_push_sec`: early-return guard `if *sec >= 10 { return; }` + tail call
        // with incoming `(E, C, B, D)` already matching `tele_step`!
        #[inline(never)]
        fn tele_push_sec(sec: &mut u8, x0: u8, y0: u8, x1: u8, color: u8) {
            let s: u8 = *sec;
            if s >= 10u8 {
                return;
            }
            *sec = s +% 1u8;
            tele_step(s, x0, y0, x1, 0xA6u8, color);
        }

        #[inline(never)]
        fn driver() {
            draw_spr16(ARGS[0], ARGS[1], &SPR2, ARGS[2]);
            draw_spr16(ARGS[0], ARGS[1], &SPR, ARGS[2]);
            tele_push_sec(&mut SEC[0], ARGS[0], ARGS[1], ARGS[2], ARGS[3]);
            // Early-return path: SEC[1] == 10 must not overwrite OUT[4..8].
            tele_push_sec(&mut SEC[1], 99u8, 99u8, 99u8, 99u8);
        }

        pub fn main() {
            SEC[0] = 3u8;
            SEC[1] = 10u8;
            ARGS[0] = 24u8;
            ARGS[1] = 10u8;
            ARGS[2] = 7u8;
            ARGS[3] = 5u8;
            driver();
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #627 callee");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 #627 callee");
    let asm = &out.asm_listing;
    let slice_fn = |name: &str, next: &str| -> String {
        let needle = format!("{name}:\n");
        let start = asm
            .find(&needle)
            .unwrap_or_else(|| panic!("missing {name}"));
        let rest = &asm[start..];
        let end = rest
            .find(&format!("\n{next}:\n"))
            .or_else(|| rest[1..].find("\n\n").map(|i| i + 1))
            .unwrap_or(rest.len());
        rest[..end].to_string()
    };

    // 1. `draw_spr16`: `color` in `D` must NOT be spilled to `__aun_ram` at entry!
    let spr_body = slice_fn("draw_spr16", "tele_push_sec");
    let spr_u8_spills = spr_body
        .lines()
        .filter(|l| l.contains("ld (__aun_ram") && l.trim_end().ends_with(", a"))
        .count();
    assert_eq!(
        spr_u8_spills, 0,
        "issue #627: draw_spr16 must not spill D (u8) to __aun_ram:\n{spr_body}"
    );
    let d_clobbered_before_tail = spr_body
        .lines()
        .take_while(|l| l.trim() != "ld a, d")
        .any(|l| {
            let t = l.trim();
            t.starts_with("ld d,") || t.starts_with("ld de,") || t.starts_with("pop de")
        });
    assert!(
        spr_body.contains("ld a, d")
            && spr_body.contains("jp push_xor_mask")
            && !d_clobbered_before_tail,
        "issue #627: draw_spr16 should keep color in D untouched until tail call:\n{spr_body}"
    );

    // 2. `tele_push_sec`: ZERO spills before `ret nc`, NO stack gymnastics `ex (sp), hl`,
    // and only the single 6th-arg store for `tele_step`!
    let push_body = slice_fn("tele_push_sec", "tele_step");
    let ret_pos = push_body
        .find("ret nc")
        .unwrap_or_else(|| panic!("expected early-return `ret nc` in tele_push_sec:\n{push_body}"));
    let before_ret = &push_body[..ret_pos];
    assert!(
        !before_ret.contains("__aun_ram"),
        "issue #627: tele_push_sec must not spill reg args before early-return guard:\n{push_body}"
    );
    assert!(
        !push_body.contains("ex (sp), hl"),
        "issue #627: tele_push_sec must not use stack gymnastics for tail-call reg args:\n{push_body}"
    );
    let push_ram_stores = push_body.matches("ld (__aun_ram").count();
    assert!(
        push_ram_stores <= 1,
        "issue #627: tele_push_sec should only store tele_step's 6th arg to __aun_ram, got {push_ram_stores}:\n{push_body}"
    );

    // Runtime verification on Z80 emulator!
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xC100], 4); // SEC[0] incremented 3 -> 4
    assert_eq!(cpu.ram[0xC101], 10); // SEC[1] unchanged (early return)
    assert_eq!(cpu.ram[0xC120], 7); // color
    assert_eq!(cpu.ram[0xC121], 3); // 24 >> 3
    assert_eq!(cpu.ram[0xC122], 14); // 10 + 4
    assert_eq!(cpu.ram[0xC123], 20); // SPR[1]
    assert_eq!(cpu.ram[0xC124], 3); // old_s = 3
    assert_eq!(cpu.ram[0xC125], 24 + 10); // x0 + y0
    assert_eq!(cpu.ram[0xC126], 7u8.wrapping_add(0xA6)); // x1 + 0xA6
    assert_eq!(cpu.ram[0xC127], 5); // color
}

#[test]
fn z80_e2e_issue637_no_ram_to_ram_spill_shuffle_across_branch() {
    let src = r#"
target repro : z80 {
    space Rom : code @ 0x0000..0x7FFF;
    space Ram : ram  @ 0xC000..0xFFFF;
}

struct FlipperAngleEntry {
    cos_a: i16,
    sin_a: i16,
}

static mut WIDE_LV: u8 @ 0xC080;
static mut FLIP_L_IDX: u8 @ 0xC081;
static mut FLIP_R_IDX: u8 @ 0xC082;
static mut OUT_R0: u16 @ 0xC090;
static mut OUT_R1: u16 @ 0xC092;
static mut OUT_R2: u16 @ 0xC094;
static mut OUT_R3: u16 @ 0xC096;

static FLIPPER_L_LUT: [FlipperAngleEntry; 4] = [
    FlipperAngleEntry { cos_a: 256i16, sin_a: 0i16 },
    FlipperAngleEntry { cos_a: 240i16, sin_a: 88i16 },
    FlipperAngleEntry { cos_a: 200i16, sin_a: 160i16 },
    FlipperAngleEntry { cos_a: 128i16, sin_a: 222i16 },
];

static FLIPPER_R_LUT: [FlipperAngleEntry; 4] = [
    FlipperAngleEntry { cos_a: -256i16, sin_a: 0i16 },
    FlipperAngleEntry { cos_a: -240i16, sin_a: 88i16 },
    FlipperAngleEntry { cos_a: -200i16, sin_a: 160i16 },
    FlipperAngleEntry { cos_a: -128i16, sin_a: 222i16 },
];

#[inline(never)]
fn fmul_q88(a: i16, b: i16) -> i16 {
    ((a +% b) >> 1i16)
}

#[inline(never)]
fn oct_dist(dx: i16, dy: i16) -> u16 {
    let ax: i16 = if dx < 0i16 { 0i16 -% dx } else { dx };
    let ay: i16 = if dy < 0i16 { 0i16 -% dy } else { dy };
    (ax +% ay) as u16
}

#[inline(never)]
fn check_proj_flipper(px: u8, py: u16) -> u16 {
    if (py -% 328u16) >= 73u16 {
        return 0xFFFFu16;
    }
    let wlv: u8 = WIDE_LV as| u8 in 0..=2;
    let flen: u8 = (wlv *% 6u8) +% 34u8;
    let bound: u8 = flen +% 26u8;
    let dy: i16 = (py as i16) -% 365i16;

    for side in 0u8..2u8 {
        let dx_chk: u8 = if side == 0u8 { px -% 55u8 } else { 185u8 -% px };
        if dx_chk > bound {
            continue;
        }
        let piv_x: i16 = if side == 0u8 { 66i16 } else { 174i16 };
        let e: &FlipperAngleEntry = if side == 0u8 {
            &FLIPPER_L_LUT[(FLIP_L_IDX & 3u8) as! u8 in 0..=3]
        } else {
            &FLIPPER_R_LUT[(FLIP_R_IDX & 3u8) as! u8 in 0..=3]
        };
        let cos_a: i16 = e.cos_a;
        let sin_a: i16 = e.sin_a;
        let dx: i16 = (px as i16) -% piv_x;
        let proj: i16 = fmul_q88(dx, cos_a) +% fmul_q88(dy, sin_a);
        let shifted: u16 = (proj +% 13i16) as u16;
        if shifted > (bound as u16) {
            continue;
        }
        let t_raw: u8 = proj as| u8 in 0..=255;
        let t: u8 = if t_raw > flen { flen } else { t_raw };
        let dist: u16 = oct_dist(
            dx -% fmul_q88(t as i16, cos_a),
            dy -% fmul_q88(t as i16, sin_a),
        );
        if dist >= 13u16 {
            continue;
        }
        let max_t: u8 = flen -% 2u8;
        let ret_t: u8 = if t < 4u8 {
            4u8
        } else if t > max_t {
            max_t
        } else {
            t
        };
        return ((side as u16) << 8u16) | (ret_t as u16);
    }
    0xFFFFu16
}

pub fn main() {
    WIDE_LV = 1u8;
    FLIP_L_IDX = 1u8;
    FLIP_R_IDX = 2u8;
    OUT_R0 = check_proj_flipper(70u8, 300u16); // out of y range -> 0xFFFF
    OUT_R1 = check_proj_flipper(70u8, 365u16); // near left flipper
    OUT_R2 = check_proj_flipper(170u8, 365u16); // near right flipper
    WIDE_LV = 0u8;
    FLIP_L_IDX = 0u8;
    FLIP_R_IDX = 0u8;
    OUT_R3 = check_proj_flipper(120u8, 365u16); // middle miss
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #637");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #637");

    let start = out
        .asm_listing
        .find("check_proj_flipper:")
        .expect("check_proj_flipper label");
    let rest = &out.asm_listing[start..];
    let end = rest.find("\nmain:").unwrap_or(rest.len());
    let body = &rest[..end];

    // Issue #637: no back-to-back RAM-to-RAM 16-bit spill-slot copies
    // (`ld hl, (__aun_ram + X)` immediately followed by `ld (__aun_ram + Y), hl`).
    let lines: Vec<&str> = body.lines().map(str::trim).collect();
    let ram_to_ram_copies: Vec<(&str, &str)> = lines
        .windows(2)
        .filter(|w| {
            w[0].starts_with("ld hl, (__aun_ram")
                && w[1].starts_with("ld (__aun_ram")
                && w[1].ends_with(", hl")
        })
        .map(|w| (w[0], w[1]))
        .collect();
    assert!(
        ram_to_ram_copies.is_empty(),
        "issue #637: check_proj_flipper must not emit RAM-to-RAM spill-slot copies, found {ram_to_ram_copies:?}:\n{body}"
    );

    // Runtime verification against Rust reference model.
    let fmul_q88 = |a: i16, b: i16| -> i16 { a.wrapping_add(b) >> 1 };
    let oct_dist = |dx: i16, dy: i16| -> u16 {
        let ax = if dx < 0 { 0i16.wrapping_sub(dx) } else { dx };
        let ay = if dy < 0 { 0i16.wrapping_sub(dy) } else { dy };
        ax.wrapping_add(ay) as u16
    };
    let l_lut: [(i16, i16); 4] = [(256, 0), (240, 88), (200, 160), (128, 222)];
    let r_lut: [(i16, i16); 4] = [(-256, 0), (-240, 88), (-200, 160), (-128, 222)];
    let ref_check = |px: u8, py: u16, wide_lv: u8, l_idx: u8, r_idx: u8| -> u16 {
        if py.wrapping_sub(328) >= 73 {
            return 0xFFFF;
        }
        let wlv = wide_lv.min(2);
        let flen = wlv.wrapping_mul(6).wrapping_add(34);
        let bound = flen.wrapping_add(26);
        let dy = (py as i16).wrapping_sub(365);
        for side in 0u8..2u8 {
            let dx_chk = if side == 0 {
                px.wrapping_sub(55)
            } else {
                185u8.wrapping_sub(px)
            };
            if dx_chk > bound {
                continue;
            }
            let piv_x = if side == 0 { 66i16 } else { 174i16 };
            let (cos_a, sin_a) = if side == 0 {
                l_lut[(l_idx & 3) as usize]
            } else {
                r_lut[(r_idx & 3) as usize]
            };
            let dx = (px as i16).wrapping_sub(piv_x);
            let proj = fmul_q88(dx, cos_a).wrapping_add(fmul_q88(dy, sin_a));
            let shifted = proj.wrapping_add(13) as u16;
            if shifted > bound as u16 {
                continue;
            }
            let t_raw = proj.clamp(0, 255) as u8;
            let t = t_raw.min(flen);
            let dist = oct_dist(
                dx.wrapping_sub(fmul_q88(t as i16, cos_a)),
                dy.wrapping_sub(fmul_q88(t as i16, sin_a)),
            );
            if dist >= 13 {
                continue;
            }
            let max_t = flen.wrapping_sub(2);
            let ret_t = if t < 4 {
                4
            } else if t > max_t {
                max_t
            } else {
                t
            };
            return ((side as u16) << 8) | (ret_t as u16);
        }
        0xFFFF
    };

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    let read_u16 = |addr: usize| u16::from_le_bytes([cpu.ram[addr], cpu.ram[addr + 1]]);
    assert_eq!(read_u16(0xC090), ref_check(70, 300, 1, 1, 2));
    assert_eq!(read_u16(0xC092), ref_check(70, 365, 1, 1, 2));
    assert_eq!(read_u16(0xC094), ref_check(170, 365, 1, 1, 2));
    assert_eq!(read_u16(0xC096), ref_check(120, 365, 0, 0, 0));
}

#[test]
fn z80_e2e_issue638_sequential_16bit_struct_loads_walk_hl_via_ld_de() {
    let src = r#"
target repro : z80 {
    space Rom : code @ 0x0000..0x7FFF;
    space Ram : ram  @ 0xC000..0xFFFF;
}

struct Pair {
    cos_a: i16,
    sin_a: i16,
}

static LUT_L: [Pair; 4] = [
    Pair { cos_a: 256i16, sin_a: 0i16 },
    Pair { cos_a: 240i16, sin_a: 88i16 },
    Pair { cos_a: 200i16, sin_a: 160i16 },
    Pair { cos_a: 128i16, sin_a: 222i16 },
];

static LUT_R: [Pair; 4] = [
    Pair { cos_a: -256i16, sin_a: 0i16 },
    Pair { cos_a: -240i16, sin_a: 88i16 },
    Pair { cos_a: -200i16, sin_a: 160i16 },
    Pair { cos_a: -128i16, sin_a: 222i16 },
];

static mut OUT_PAIR: i16 @ 0xC090;
static mut OUT_PARAM: i16 @ 0xC092;

#[inline(never)]
fn mix(x: i16, y: i16) -> i16 {
    (x +% y) >> 1i16
}

#[inline(never)]
fn pair_select_and_mix(side: u8, idx: u8, px: u8, dy: i16) -> i16 {
    let piv_x: i16 = if side == 0u8 { 66i16 } else { 174i16 };
    let e: &Pair = if side == 0u8 {
        &LUT_L[(idx & 3u8) as! u8 in 0..=3]
    } else {
        &LUT_R[(idx & 3u8) as! u8 in 0..=3]
    };
    let cos_a: i16 = e.cos_a;
    let sin_a: i16 = e.sin_a;
    let dx: i16 = (px as i16) -% piv_x;
    mix(dx, cos_a) +% mix(dy, sin_a) +% mix(dy, cos_a)
}

#[inline(never)]
fn pair_index_mix(idx: u8, x: i16) -> i16 {
    let e: &Pair = &LUT_L[(idx & 3u8) as! u8 in 0..=3];
    let a: i16 = e.cos_a;
    let b: i16 = e.sin_a;
    let d: i16 = x -% 10i16;
    mix(d, a) +% mix(d, b) +% mix(x, a)
}

pub fn main() {
    OUT_PAIR = pair_select_and_mix(0u8, 1u8, 80u8, 20i16)
        +% pair_select_and_mix(1u8, 2u8, 160u8, -10i16);
    OUT_PARAM = pair_index_mix(1u8, 50i16) +% pair_index_mix(3u8, -20i16);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #638");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #638");

    let slice_fn = |name: &str, next: &str| -> String {
        let start = out
            .asm_listing
            .find(&format!("{name}:"))
            .unwrap_or_else(|| panic!("missing {name}:"));
        let rest = &out.asm_listing[start..];
        let end = rest.find(&format!("\n{next}:")).unwrap_or(rest.len());
        rest[..end].to_string()
    };

    // 1. `pair_select_and_mix`: either walks +0 -> +2 via `ld (__aun_ram...), de` + single `inc hl`
    //    or holds base pointer `e` directly in IX (`(ix + 0)..(ix + 3)`), without spilling or
    //    reloading the base pointer `e` between the two loads.
    let pair_body = slice_fn("pair_select_and_mix", "pair_index_mix");
    let pair_walks_hl = pair_body
        .contains("ld e, (hl)\n    inc hl\n    ld d, (hl)\n    ld (__aun_ram")
        && pair_body.contains(", de\n    inc hl\n    ld e, (hl)\n    inc hl\n    ld d, (hl)");
    let pair_direct_ix = pair_body.contains("(ix + 0)")
        && pair_body.contains("(ix + 1)")
        && pair_body.contains("(ix + 2)")
        && pair_body.contains("(ix + 3)");
    assert!(
        pair_walks_hl || pair_direct_ix,
        "issue #638: pair_select_and_mix must walk +0 -> +2 via ld (addr), de + inc hl or direct IX indexing:\n{pair_body}"
    );
    assert!(
        !pair_body.contains("inc hl\n    inc hl"),
        "issue #638: pair_select_and_mix must not reload base pointer and step by +2:\n{pair_body}"
    );

    // 2. `pair_index_mix`: indexed `&LUT_L[idx]` pointer walks +0 -> +2 via `ld (addr), de`
    //    + single `inc hl` or direct IX indexing with zero spill or reload of `e`.
    let idx_body = slice_fn("pair_index_mix", "main");
    let idx_walks_hl = idx_body
        .contains("ld e, (hl)\n    inc hl\n    ld d, (hl)\n    ld (__aun_ram")
        && idx_body.contains(", de\n    inc hl\n    ld e, (hl)\n    inc hl\n    ld d, (hl)");
    let idx_direct_ix = idx_body.contains("(ix + 0)")
        && idx_body.contains("(ix + 1)")
        && idx_body.contains("(ix + 2)")
        && idx_body.contains("(ix + 3)");
    assert!(
        idx_walks_hl || idx_direct_ix,
        "issue #638: pair_index_mix must walk +0 -> +2 via ld (addr), de + inc hl or direct IX indexing:\n{idx_body}"
    );
    assert!(
        !idx_body.contains("inc hl\n    inc hl"),
        "issue #638: pair_index_mix must not reload base pointer and step by +2:\n{idx_body}"
    );

    // Runtime verification on Z80 emulator.
    let mix = |x: i16, y: i16| -> i16 { x.wrapping_add(y) >> 1 };
    let exp_pair = (mix(80 - 66, 240)
        .wrapping_add(mix(20, 88))
        .wrapping_add(mix(20, 240)))
    .wrapping_add(
        mix(160 - 174, -200)
            .wrapping_add(mix(-10, 160))
            .wrapping_add(mix(-10, -200)),
    );
    let exp_idx = (mix(40, 240)
        .wrapping_add(mix(40, 88))
        .wrapping_add(mix(50, 240)))
    .wrapping_add(
        mix(-30, 128)
            .wrapping_add(mix(-30, 222))
            .wrapping_add(mix(-20, 128)),
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    let read_i16 = |addr: usize| i16::from_le_bytes([cpu.ram[addr], cpu.ram[addr + 1]]);
    assert_eq!(read_i16(0xC090), exp_pair);
    assert_eq!(read_i16(0xC092), exp_idx);
}

#[test]
fn z80_e2e_issue641_extern_and_naked_in_ix_preserves_caller_live_ix() {
    let src = r#"
target repro : z80 {
    space Rom : code @ 0x0000..0x7FFF;
    space Ram : ram  @ 0xC000..0xFFFF;
}

struct Ball {
    active: u8,
    x: i16,
    vx: i16,
}

struct Stasis {
    mode: u8,
    tmr: u8,
    extra: u8,
}

static mut BALLS: [Ball; 3] @ 0xC100;
static mut ST: [Stasis; 3] @ 0xC120;
static mut OUT_SUM: u8 @ 0xC140;

#[naked]
fn clamp_ix(b: &mut Ball in IX) clobbers(A, B, C, D, E, H, L, F) {
    unsafe {
        asm!(
            "ld (ix + 3), 0x2A",
            "ret"
        );
    }
}

#[naked]
fn add_ball_x_ix(b: &mut Ball in IX, delta: u8 in A) clobbers(A, B, C, D, E, H, L, F) {
    unsafe {
        asm!(
            "add a, (ix + 1)",
            "ld (ix + 1), a",
            "ret"
        );
    }
}

#[naked]
fn clobber_ix_body(st: &mut Stasis in IX) clobbers(A, IX, F) {
    unsafe {
        asm!(
            "ld a, (ix + 2)",
            "inc a",
            "ld (ix + 2), a",
            "ld ix, 0xDEAD",
            "ret"
        );
    }
}

#[inline(never)]
fn mid_calls_clamp(idx: u8) {
    let b: &mut Ball = &mut BALLS[(idx & 3u8) as! u8 in 0..=2];
    clamp_ix(b);
}

#[inline(never)]
pub fn run_stasis_step() {
    for i in 0u8..3u8 {
        let b: &mut Ball = &mut BALLS[i];
        let st: &mut Stasis = &mut ST[i];
        if st.mode == 2u8 {
            clamp_ix(b);
            // Must still write to ST[i], NOT BALLS[i]!
            st.mode = 1u8;
            st.tmr = 5u8;
        } else if st.mode == 3u8 {
            // Passes both a different `in IX` pointer AND a value read from `(ix + 1)`.
            add_ball_x_ix(b, st.tmr);
            st.mode = 4u8;
            st.tmr = 9u8;
        } else if st.mode == 5u8 {
            // Non-IX helper calling an `in IX` naked fn must preserve caller's IX.
            mid_calls_clamp(i);
            st.mode = 6u8;
            st.tmr = 7u8;
        }
        if st.extra == 1u8 {
            // Even when `st` is already in IX, `clobbers(..., IX)` must save/restore IX.
            clobber_ix_body(st);
            st.extra = st.extra +% 10u8;
        }
    }
}

pub fn main() {
    BALLS[0] = Ball { active: 0xAAu8, x: 10i16, vx: 0i16 };
    BALLS[1] = Ball { active: 0xBBu8, x: 20i16, vx: 0i16 };
    BALLS[2] = Ball { active: 0xCCu8, x: 30i16, vx: 0i16 };
    ST[0] = Stasis { mode: 2u8, tmr: 11u8, extra: 1u8 };
    ST[1] = Stasis { mode: 3u8, tmr: 7u8, extra: 0u8 };
    ST[2] = Stasis { mode: 5u8, tmr: 0u8, extra: 1u8 };
    run_stasis_step();
    OUT_SUM = ST[0].mode +% ST[1].mode +% ST[2].mode;
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #641");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #641");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);

    // Ball layout: 5 bytes each (active@+0, x@+1..+2, vx@+3..+4) at 0xC100.
    // Ball 0: active untouched (0xAA), vx low byte set to 0x2A by clamp_ix.
    assert_eq!(
        cpu.ram[0xC100], 0xAA,
        "BALLS[0].active corrupted by IX clobber:\n{}",
        out.asm_listing
    );
    assert_eq!(cpu.ram[0xC103], 0x2A, "BALLS[0].vx not clamped by clamp_ix");
    // Ball 1: active untouched (0xBB), x low byte 20 + 7 = 27.
    assert_eq!(cpu.ram[0xC105], 0xBB, "BALLS[1].active corrupted");
    assert_eq!(
        cpu.ram[0xC106], 27,
        "BALLS[1].x should be 20 + ST[1].tmr(7) = 27"
    );
    // Ball 2: active untouched (0xCC), vx low byte set to 0x2A via mid_calls_clamp.
    assert_eq!(cpu.ram[0xC10A], 0xCC, "BALLS[2].active corrupted");
    assert_eq!(
        cpu.ram[0xC10D], 0x2A,
        "BALLS[2].vx not clamped via mid_calls_clamp"
    );

    // Stasis layout: 3 bytes each (mode@+0, tmr@+1, extra@+2) at 0xC120.
    assert_eq!(cpu.ram[0xC120], 1, "ST[0].mode should be 1");
    assert_eq!(cpu.ram[0xC121], 5, "ST[0].tmr should be 5");
    assert_eq!(cpu.ram[0xC122], 12, "ST[0].extra should be (1+1)+10 = 12");
    assert_eq!(cpu.ram[0xC123], 4, "ST[1].mode should be 4");
    assert_eq!(cpu.ram[0xC124], 9, "ST[1].tmr should be 9");
    assert_eq!(cpu.ram[0xC125], 0, "ST[1].extra should remain 0");
    assert_eq!(cpu.ram[0xC126], 6, "ST[2].mode should be 6");
    assert_eq!(cpu.ram[0xC127], 7, "ST[2].tmr should be 7");
    assert_eq!(cpu.ram[0xC128], 12, "ST[2].extra should be (1+1)+10 = 12");
    assert_eq!(cpu.ram[0xC140], 1 + 4 + 6, "OUT_SUM mismatch");
}

#[test]
fn z80_e2e_issue640_peephole_mem_inc_dec_to_hl() {
    let src = r#"
target repro : z80 {
    space Rom : code @ 0x0000..0x7FFF;
    space Ram : ram  @ 0xC000..0xFFFF;
}

static mut BUF: [u8; 4] @ 0xC100;
static mut G_CNT: u8 @ 0xC110;
static mut G_DOWN: u8 @ 0xC111;

#[inline(never)]
pub fn bump_indirect(idx: u8) {
    let p: &mut u8 = &mut BUF[(idx & 3u8) as! u8 in 0..=3];
    *p = *p +% 1u8;
}

#[inline(never)]
pub fn bump_direct_pair() {
    G_CNT = G_CNT +% 1u8;
    G_DOWN = G_DOWN -% 1u8;
}

pub fn main() {
    BUF[0] = 10u8;
    BUF[1] = 20u8;
    G_CNT = 5u8;
    G_DOWN = 9u8;
    bump_indirect(0u8);
    bump_indirect(1u8);
    bump_direct_pair();
    bump_direct_pair();
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #640");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #640");

    let slice_fn = |name: &str, next: &str| -> String {
        let start = out
            .asm_listing
            .find(&format!("{name}:"))
            .unwrap_or_else(|| panic!("missing {name}:"));
        let rest = &out.asm_listing[start..];
        let end = rest.find(&format!("\n{next}:")).unwrap_or(rest.len());
        rest[..end].to_string()
    };

    let ind_body = slice_fn("bump_indirect", "bump_direct_pair");
    assert!(
        ind_body.contains("inc (hl)") && !ind_body.contains("inc a"),
        "issue #640: bump_indirect must emit `inc (hl)` instead of `ld a, (hl); inc a; ld (hl), a`:\n{ind_body}"
    );

    let dir_body = slice_fn("bump_direct_pair", "main");
    assert!(
        dir_body.contains("inc (hl)")
            && dir_body.contains("dec (hl)")
            && !dir_body.contains("inc a")
            && !dir_body.contains("dec a"),
        "issue #640: bump_direct_pair must emit `inc (hl)` / `dec (hl)` (and share HL across adjacent statics):\n{dir_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xC100], 11);
    assert_eq!(cpu.ram[0xC101], 21);
    assert_eq!(cpu.ram[0xC110], 7);
    assert_eq!(cpu.ram[0xC111], 7);
}

#[test]
fn z80_e2e_issue639_mut_struct_param_promoted_to_ix_across_extern_in_ix_call() {
    let src = r#"
target repro : z80 {
    space Rom : code @ 0x0000..0x7FFF;
    space Ram : ram  @ 0xC000..0xFFFF;
}

struct Ball {
    active: u8,
    vx: i16,
    vy: i16,
    x: i16,
    y: i16,
    flag: u8,
}

static mut BALL: Ball @ 0xC100;
static mut OUT_R0: u8 @ 0xC120;
static mut OUT_R1: u8 @ 0xC121;

#[naked]
fn clamp_ball_speed(b: &mut Ball in IX) clobbers(A, B, C, D, E, H, L, F) {
    unsafe {
        asm!(
            "ld (ix + 0), 0x55",
            "ret"
        );
    }
}

#[inline(never)]
pub fn stasis_graze(b: &mut Ball, mode: u8) -> u8 {
    if mode == 3u8 {
        clamp_ball_speed(b);
        return b.flag;
    }
    clamp_ball_speed(b);
    let vx: i16 = b.vx +% 4i16;
    let vy: i16 = b.vy -% 2i16;
    b.vx = vx;
    b.vy = vy;
    (vx +% vy) as u8
}

pub fn main() {
    BALL = Ball {
        active: 1u8,
        vx: 10i16,
        vy: 20i16,
        x: 0i16,
        y: 0i16,
        flag: 0x77u8,
    };
    OUT_R0 = stasis_graze(&mut BALL, 1u8);
    OUT_R1 = stasis_graze(&mut BALL, 3u8);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #639");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #639");

    let start = out
        .asm_listing
        .find("stasis_graze:")
        .expect("stasis_graze label");
    let rest = &out.asm_listing[start..];
    let end = rest.find("\nmain:").unwrap_or(rest.len());
    let body = &rest[..end];

    // Issue #639: `b` promoted once to IX at entry (`push hl; pop ix`), zero `__aun_ram`
    // spill/reload of `b`, and all field accesses use `(ix + offset)` directly!
    assert_eq!(
        body.matches("push hl\n    pop ix").count(),
        1,
        "issue #639: stasis_graze must promote `b` to IX once at entry:\n{body}"
    );
    assert!(
        !body.contains("ld (__aun_ram") && !body.contains("ld hl, (__aun_ram"),
        "issue #639: stasis_graze must not spill or reload `b` via __aun_ram:\n{body}"
    );
    assert!(
        body.contains("(ix + 1)")
            && body.contains("(ix + 2)")
            && body.contains("(ix + 3)")
            && body.contains("(ix + 4)")
            && body.contains("(ix + 9)"),
        "issue #639: stasis_graze must lower b.vx, b.vy, and b.flag to (ix + offset):\n{body}"
    );

    // Runtime verification on Z80 emulator.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xC100], 0x55, "clamp_ball_speed did not run");
    assert_eq!(
        i16::from_le_bytes([cpu.ram[0xC101], cpu.ram[0xC102]]),
        14,
        "BALL.vx should be 10 + 4 = 14"
    );
    assert_eq!(
        i16::from_le_bytes([cpu.ram[0xC103], cpu.ram[0xC104]]),
        18,
        "BALL.vy should be 20 - 2 = 18"
    );
    assert_eq!(cpu.ram[0xC120], 32, "OUT_R0 should be (14 + 18) as u8");
    assert_eq!(cpu.ram[0xC121], 0x77, "OUT_R1 should be BALL.flag");
}

#[test]
fn z80_e2e_issue642_direct_loads_and_stores_for_extern_asm_statics() {
    let ext_s = "\
    .area _DATA
    .globl _ext_x
    .globl _ext_b
    .globl _ext_pair
_ext_x::
    .ds 2
_ext_b::
    .ds 1
_ext_pair::
    .ds 4
";
    let src = r#"
struct Pair {
    lo: i16,
    hi: i16,
}

#[no_callback]
extern "asm" {
    static mut _ext_x: i16;
    static mut _ext_b: u8;
    static mut _ext_pair: Pair;
}

#[inline(never)]
pub fn read_ext16() -> i16 {
    _ext_x +% 1i16
}

#[inline(never)]
pub fn write_ext16(v: i16) {
    _ext_x = v;
}

#[inline(never)]
pub fn read_ext8() -> u8 {
    _ext_b +% 3u8
}

#[inline(never)]
pub fn write_ext8(v: u8) {
    _ext_b = v;
}

#[inline(never)]
pub fn read_ext_pair_hi() -> i16 {
    _ext_pair.hi
}

pub fn main() -> i16 {
    write_ext16(1000i16);
    write_ext8(40u8);
    _ext_pair.lo = 10i16;
    _ext_pair.hi = 250i16;
    read_ext16() +% (read_ext8() as i16) +% read_ext_pair_hi()
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #642");
    let (sdas, _, _) = aun_z80::compile_z80_sdasz80("issue642", &prog, CompileOptions::release())
        .expect("sdasz80 #642");
    assert!(
        sdas.contains("ld hl, (_ext_x)") && !sdas.contains("ld hl, #_ext_x"),
        "issue #642: sdasz80 must use direct `ld hl, (_ext_x)`:\n{sdas}"
    );
    assert!(
        sdas.contains("ld (_ext_x), hl"),
        "issue #642: sdasz80 must use direct `ld (_ext_x), hl`:\n{sdas}"
    );
    assert!(
        sdas.contains("ld a, (_ext_b)") && sdas.contains("ld (_ext_b), a"),
        "issue #642: sdasz80 must use direct 8-bit `ld a, (_ext_b)` / `ld (_ext_b), a`:\n{sdas}"
    );
    assert!(
        sdas.contains("ld hl, (_ext_pair + 2)"),
        "issue #642: sdasz80 must use direct offset load `ld hl, (_ext_pair + 2)`:\n{sdas}"
    );

    // Binary link + Z80 VM execution verification.
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[ext_s],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("bin link #642");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.hl() as i16, 1001 + 43 + 250);
}

/// Issue #643: affine array indexing `EDGES[(base +% i) as! u8 in 0..=5]` in a counted loop
/// must hoist `base * stride + EDGES` to the loop preheader and promote the stepped pointer to
/// `IX` / `IY` (`add ix/iy, de` with `#0x000C`), without breaking conditional wrapping cases.
#[test]
fn z80_e2e_issue643_affine_index_arr_base_plus_i_pointer_osr() {
    let src = r#"
struct Edge {
    ax: i16,
    ay: i16,
    abx: i16,
    aby: i16,
    kx: i16,
    ky: i16,
}

struct State {
    x: i16,
    y: i16,
    acc: i16,
}

const EDGES: [Edge; 6] = [
    Edge { ax: 1, ay: 2, abx: 3, aby: 4, kx: 5, ky: 6 },
    Edge { ax: 10, ay: 20, abx: 30, aby: 40, kx: 50, ky: 60 },
    Edge { ax: 2, ay: 4, abx: 6, aby: 8, kx: 10, ky: 12 },
    Edge { ax: 3, ay: 6, abx: 9, aby: 12, kx: 15, ky: 18 },
    Edge { ax: 4, ay: 8, abx: 12, aby: 16, kx: 20, ky: 24 },
    Edge { ax: 5, ay: 10, abx: 15, aby: 20, kx: 25, ky: 30 },
];

#[inline(never)]
fn sum_affine(base: u8, x: i16) -> i16 {
    let mut sum: i16 = 0i16;
    for i in 0u8..3u8 {
        let e: &Edge = &EDGES[(base +% i) as! u8 in 0..=5];
        sum = sum +% (x -% e.ax) +% e.ay +% e.abx +% e.aby +% e.kx +% e.ky;
    }
    sum
}

#[inline(never)]
fn sum_affine_with_state(st: &mut State, base: u8) -> i16 {
    let mut sum: i16 = st.acc;
    for i in 0u8..3u8 {
        let e: &Edge = &EDGES[(base +% i) as! u8 in 0..=5];
        sum = sum +% (st.x -% e.ax) +% (st.y -% e.ay) +% e.abx +% e.aby +% e.kx +% e.ky;
    }
    st.acc = sum;
    sum
}

#[inline(never)]
fn wrap_skip_zero(base: u8) -> i16 {
    let mut sum: i16 = 0i16;
    for i in 0u8..3u8 {
        if i != 0u8 {
            let e: &Edge = &EDGES[(base +% i) as! u8 in 0..=5];
            sum = sum +% e.ax;
        }
    }
    sum
}

pub fn main() -> i16 {
    let a = sum_affine(0u8, 100i16);
    let b = sum_affine(3u8, 50i16);
    let mut st = State { x: 20i16, y: 10i16, acc: 0i16 };
    let c = sum_affine_with_state(&mut st, 1u8);
    let d = wrap_skip_zero(255u8);
    a +% b +% c +% d
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #643");
    let (asm, _, _) = aun_z80::compile_z80_sdasz80("issue643", &prog, CompileOptions::release())
        .expect("sdasz80 #643");
    let fn_asm = |name: &str| -> String {
        let marker = format!("{name}:\n");
        let start = asm
            .find(&marker)
            .unwrap_or_else(|| panic!("missing function `{name}` in asm:\n{asm}"));
        let rest = &asm[start..];
        let end = rest.find("\n\n").unwrap_or(rest.len());
        rest[..end].to_string()
    };
    let sum_affine_asm = fn_asm("sum_affine");
    assert!(
        sum_affine_asm.contains("ld de, #0x000C")
            && (sum_affine_asm.contains("add ix, de") || sum_affine_asm.contains("add iy, de"))
            && sum_affine_asm.contains("djnz"),
        "issue #643: sum_affine must step pointer by +12 in IX/IY with djnz:\n{sum_affine_asm}"
    );
    let sum_state_asm = fn_asm("sum_affine_with_state");
    assert!(
        sum_state_asm.contains("ld de, #0x000C")
            && sum_state_asm.contains("add iy, de")
            && sum_state_asm.contains("djnz"),
        "issue #643: sum_affine_with_state must keep st in IX and step e in IY by +12:\n{sum_state_asm}"
    );

    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("bin #643");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    // Edge sums:
    // e0: ax=1, ay=2, abx=3, aby=4, kx=5, ky=6
    // e1: ax=10, ay=20, abx=30, aby=40, kx=50, ky=60
    // e2: ax=2, ay=4, abx=6, aby=8, kx=10, ky=12
    // e3: ax=3, ay=6, abx=9, aby=12, kx=15, ky=18
    // e4: ax=4, ay=8, abx=12, aby=16, kx=20, ky=24
    // e5: ax=5, ay=10, abx=15, aby=20, kx=25, ky=30
    // a = sum_{0..3} (100 - ax + ay + abx + aby + kx + ky)
    //   = (99+20) + (90+200) + (98+40) = 119 + 290 + 138 = 547
    // b = sum_{3..6} (50 - ax + ay + abx + aby + kx + ky)
    //   = (47+60) + (46+80) + (45+100) = 107 + 126 + 145 = 378
    // c = sum_{1..4} (20 - ax + 10 - ay + abx + aby + kx + ky)
    //   = (10-10+180) + (18+6+36) + (17+4+54) = 180 + 60 + 75 = 315
    // d = wrap_skip_zero(255) = e0.ax + e1.ax = 1 + 10 = 11
    assert_eq!(cpu.hl() as i16, 547 + 378 + 315 + 11);
}

/// Issue #644: contiguous `IY -> IX` struct field copies (`>= 6` bytes in speed mode) must
/// coalesce into `push iy; pop hl; push ix; pop de; [inc/add]; [push bc]; ld bc, N; ldir; [pop bc]`,
/// including right before a `ptr_in_ix` call like `_sync_ball_px(b)`.
#[test]
fn z80_e2e_issue644_coalesce_iy_to_ix_struct_field_copies_into_ldir() {
    let src = r#"
struct CarryBall {
    x: i16,
    y: i16,
    vx: i16,
    vy: i16,
}

struct Ball {
    active: bool,
    x: i16,
    y: i16,
    vx: i16,
    vy: i16,
    in_shooter: bool,
}

struct State {
    balls: [Ball; 3],
}

struct BigSrc {
    pad0: i16,
    pad1: i16,
    pad2: i16,
    tag: u8,
    a: i16,
    b: i16,
    tail: u8,
}

struct BigDst {
    pad0: i16,
    pad1: i16,
    pad2: i16,
    pad3: i16,
    tag: u8,
    a: i16,
    b: i16,
    tail: u8,
}

const CARRY_BALLS: [CarryBall; 3] = [
    CarryBall { x: 100, y: 200, vx: 3, vy: -4 },
    CarryBall { x: 110, y: 210, vx: -5, vy: 6 },
    CarryBall { x: 120, y: 220, vx: 7, vy: -8 },
];

static mut G_STATE: State = State {
    balls: [
        Ball { active: false, x: 0, y: 0, vx: 0, vy: 0, in_shooter: true },
        Ball { active: false, x: 0, y: 0, vx: 0, vy: 0, in_shooter: true },
        Ball { active: false, x: 0, y: 0, vx: 0, vy: 0, in_shooter: true },
    ],
};

#[inline(never)]
fn sync_ball_px(b: &mut Ball) {
    b.x = b.x +% 1i16;
}

#[inline(never)]
pub fn restore_carry(nballs: u8) {
    for bi in 0u8..nballs {
        let c: &CarryBall = &CARRY_BALLS[bi as! u8 in 0..=2];
        let b: &mut Ball = &mut G_STATE.balls[bi as! u8 in 0..=2];
        b.active = true;
        b.x = c.x;
        b.y = c.y;
        b.vx = c.vx;
        b.vy = c.vy;
        b.in_shooter = false;
        sync_ball_px(b);
    }
}

#[inline(never)]
fn copy_offset_fields(dst: &mut BigDst, src: &BigSrc) {
    dst.tag = src.tag;
    dst.a = src.a;
    dst.b = src.b;
    dst.tail = src.tail;
}

pub fn main() -> i16 {
    restore_carry(3u8);
    let src = BigSrc { pad0: 0, pad1: 0, pad2: 0, tag: 7u8, a: 300, b: -50, tail: 9u8 };
    let mut dst = BigDst { pad0: 1, pad1: 2, pad2: 3, pad3: 4, tag: 0u8, a: 0, b: 0, tail: 0u8 };
    copy_offset_fields(&mut dst, &src);
    let balls_sum = G_STATE.balls[0].x
        +% G_STATE.balls[0].y
        +% G_STATE.balls[0].vx
        +% G_STATE.balls[0].vy
        +% G_STATE.balls[1].x
        +% G_STATE.balls[1].y
        +% G_STATE.balls[1].vx
        +% G_STATE.balls[1].vy
        +% G_STATE.balls[2].x
        +% G_STATE.balls[2].y
        +% G_STATE.balls[2].vx
        +% G_STATE.balls[2].vy;
    let big_sum = (dst.tag as i16) +% dst.a +% dst.b +% (dst.tail as i16);
    balls_sum +% big_sum
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #644");
    let (asm, _, _) = aun_z80::compile_z80_sdasz80("issue644", &prog, CompileOptions::release())
        .expect("sdasz80 #644");
    let restore_start = asm.find("restore_carry:\n").expect("restore_carry label");
    let restore_rest = &asm[restore_start..];
    let restore_end = restore_rest.find("\n\n").unwrap_or(restore_rest.len());
    let restore_asm = &restore_rest[..restore_end];
    assert!(
        restore_asm.contains("push iy")
            && restore_asm.contains("pop hl")
            && restore_asm.contains("push ix")
            && restore_asm.contains("pop de")
            && restore_asm.contains("inc de")
            && restore_asm.contains("ld bc, #0x0008")
            && restore_asm.contains("ldir")
            && !restore_asm.contains("ld l, 0(iy)")
            && !restore_asm.contains("ld 1(ix), l"),
        "issue #644: restore_carry must coalesce 8-byte IY->IX field copies into ldir:\n{restore_asm}"
    );

    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("bin #644");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    // balls_sum = (101 + 200 + 3 - 4) + (111 + 210 - 5 + 6) + (121 + 220 + 7 - 8)
    //           = 300 + 322 + 340 = 962
    // big_sum   = 7 + 300 - 50 + 9 = 266
    assert_eq!(cpu.hl() as i16, 962 + 266);
}

#[test]
fn z80_e2e_issue648_no_6byte_outliner_stubs_in_s5a_dec3() {
    let src = r#"
static mut TIMERS: [u8; 6] = [3, 0, 5, 1, 2, 0];

#[inline(never)]
fn dec3(t: &mut [u8; 3]) {
    t[0] = t[0] -| 1u8;
    t[1] = t[1] -| 1u8;
    t[2] = t[2] -| 1u8;
}

#[inline(never)]
fn dec3_b(t: &mut [u8; 3]) {
    t[0] = t[0] -| 1u8;
    t[1] = t[1] -| 1u8;
    t[2] = t[2] -| 1u8;
}

pub fn main() -> u8 {
    let mut a: [u8; 3] = [3u8, 0u8, 5u8];
    let mut b: [u8; 3] = [1u8, 2u8, 0u8];
    dec3(&mut a);
    dec3_b(&mut b);
    TIMERS[0] = a[0];
    TIMERS[1] = a[1];
    TIMERS[2] = a[2];
    TIMERS[3] = b[0];
    TIMERS[4] = b[1];
    TIMERS[5] = b[2];
    TIMERS[0] +% TIMERS[1] +% TIMERS[2] +% TIMERS[3] +% TIMERS[4] +% TIMERS[5]
}
"#;
    for opt_goal in [aun_ir::OptGoal::Speed, aun_ir::OptGoal::Size] {
        let mut prog = aun_front::compile_str(0, src).expect("front #648");
        prog.opt_goal = opt_goal;
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0xC000,
                ..CompileOptions::release()
            },
        )
        .expect("bin #648");
        let dec3_start = out
            .asm_listing
            .find("dec3:\n")
            .expect("dec3 label in listing");
        let dec3_rest = &out.asm_listing[dec3_start..];
        let dec3_end = dec3_rest.find("\n\n").unwrap_or(dec3_rest.len());
        let dec3_asm = &dec3_rest[..dec3_end];
        assert!(
            !dec3_asm.contains("__aun_out_"),
            "issue #648: dec3 must not call 6-byte outlined stub (opt_goal={opt_goal:?}):\n{dec3_asm}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
        // [3,0,5,1,2,0] -> [2,0,4,0,1,0] -> sum = 7
        assert_eq!(cpu.a, 7, "opt_goal={opt_goal:?}");
    }
}

#[test]
fn z80_e2e_issue649_merge_same_bool_branches_and_sink_push_pop_ix() {
    let src = r#"
struct S5aPersAnt {
    drawn: u8,
    x0: u8,
    y0: u8,
    x1: u8,
    y1: u8,
    clr: u8,
}

struct S5aElas {
    x: u8,
    y: u8,
    tx: u8,
    ty: u8,
    clr: u8,
}

struct S5aState {
    antl_pers: S5aPersAnt,
    ant_pers: S5aPersAnt,
    elas: [S5aElas; 2],
}

static mut S5A_STATE: S5aState = S5aState {
    antl_pers: S5aPersAnt { drawn: 0, x0: 0, y0: 0, x1: 0, y1: 0, clr: 0 },
    ant_pers: S5aPersAnt { drawn: 0, x0: 0, y0: 0, x1: 0, y1: 0, clr: 0 },
    elas: [
        S5aElas { x: 10, y: 20, tx: 30, ty: 40, clr: 1 },
        S5aElas { x: 11, y: 21, tx: 31, ty: 41, clr: 2 },
    ],
};

#[inline(never)]
fn s5a_erase_ant1(a: &mut S5aPersAnt) {
    a.drawn = 0;
    a.x0 = 0;
    a.y0 = 0;
    a.x1 = 0;
    a.y1 = 0;
    a.clr = 0;
}

#[inline(never)]
fn s5a_draw_ant1(a: &mut S5aPersAnt, x0: u8, y0: u8, x1: u8, y1: u8, clr: u8) {
    a.drawn = 1;
    a.x0 = x0;
    a.y0 = y0;
    a.x1 = x1;
    a.y1 = y1;
    a.clr = clr;
}

pub fn s5a_sync_ant_side(is_left: bool) {
    let a: &mut S5aPersAnt = if is_left { &mut S5A_STATE.antl_pers } else { &mut S5A_STATE.ant_pers };
    let e: &S5aElas = if is_left { &S5A_STATE.elas[1] } else { &S5A_STATE.elas[0] };
    let px: u8 = if is_left { 153u8 } else { 200u8 };
    let py: u8 = if is_left { 42u8 } else { 51u8 };
    let tx: u8 = e.tx;
    let ny0: u8 = py;
    let ny1: u8 = e.ty;
    let clr: u8 = e.clr;
    if a.drawn != 0u8 && a.x0 == px && a.y0 == ny0 && a.x1 == tx && a.y1 == ny1 && a.clr == clr {
        return;
    }
    s5a_erase_ant1(a);
    s5a_draw_ant1(a, px, ny0, tx, ny1, clr);
}

pub fn main() -> u8 {
    S5A_STATE.elas[0].tx = 30;
    S5A_STATE.elas[0].ty = 40;
    S5A_STATE.elas[0].clr = 1;
    S5A_STATE.elas[1].tx = 31;
    S5A_STATE.elas[1].ty = 41;
    S5A_STATE.elas[1].clr = 2;
    s5a_sync_ant_side(true);
    s5a_sync_ant_side(true);
    s5a_sync_ant_side(false);
    s5a_sync_ant_side(false);
    S5A_STATE.antl_pers.x0 +% S5A_STATE.ant_pers.x0 +% S5A_STATE.antl_pers.clr +% S5A_STATE.ant_pers.clr
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #649");
    let (asm, _, _) = aun_z80::compile_z80_sdasz80("issue649", &prog, CompileOptions::release())
        .expect("sdasz80 #649");

    // 1. All 4 consecutive `if is_left` selections (`a`, `e`, `px`, `py`) in `s5a_sync_ant_side`
    //    must merge into a single `or a; jr nz` branch before the join block.
    let fn_start = asm
        .find("s5a_sync_ant_side:\n")
        .expect("s5a_sync_ant_side label");
    let fn_rest = &asm[fn_start..];
    let fn_end = fn_rest.find("\n\n").unwrap_or(fn_rest.len());
    let fn_asm = &fn_rest[..fn_end];
    let join_pos = fn_asm
        .find("s5a_sync_ant_side_bb12:")
        .or_else(|| fn_asm.find("s5a_sync_ant_side_bb3:"))
        .unwrap_or_else(|| panic!("missing s5a_sync_ant_side join label:\n{fn_asm}"));
    let select_region = &fn_asm[..join_pos];
    let or_a_count =
        select_region.matches("\tor a\n").count() + select_region.matches("        or a\n").count();
    assert_eq!(
        or_a_count, 1,
        "issue #649: expected all 4 `if is_left` selects to share 1 `or a` branch:\n{select_region}"
    );

    // 2. Specialized `s5a_sync_ant_side__spec_0` does not touch IX on its fast early-return path,
    //    so `push ix` must be sunk into the cold block after the `ret z` early return.
    let spec_start = asm
        .find("s5a_sync_ant_side__spec_0:\n")
        .expect("s5a_sync_ant_side__spec_0 label");
    let spec_rest = &asm[spec_start..];
    let spec_end = spec_rest.find("\n\n").unwrap_or(spec_rest.len());
    let spec_asm = &spec_rest[..spec_end];
    let fast_ret_pos = spec_asm
        .find("ret z")
        .expect("expected shrink-wrapped fast `ret z` in spec_0");
    let push_ix_pos = spec_asm
        .find("push ix")
        .expect("expected sunk `push ix` in cold path of spec_0");
    assert!(
        push_ix_pos > fast_ret_pos,
        "issue #649: `push ix` must be sunk past fast-path `ret z`:\n{spec_asm}"
    );

    // 3. Execute on the Z80 VM verifying both slow-path draws, fast-path early returns,
    //    and IX preservation across the call.
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("bin #649");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.ix = 0x5A3C;
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    // 153 +% 200 +% 2 +% 1 = 356 & 0xFF = 100
    assert_eq!(cpu.a, 100u8);
    assert_eq!(cpu.ix, 0x5A3C, "caller IX must be preserved");
}

#[test]
fn z80_e2e_issue650_no_push_iy_pop_ix_after_inlining_struct_helper_in_loop() {
    let src = r#"
struct Ball {
    active: bool,
    pad1: [u8; 6],
    vy: i16,
    y_px: u16,
    pad2: u8,
    in_shooter: bool,
    pad3: [u8; 19],
    flags: u8,
    pad4: [u8; 3],
}

struct GState {
    balls: [Ball; 3],
    beam_on: bool,
}

static mut G_STATE: GState = GState {
    balls: [
        Ball { active: false, pad1: [0; 6], vy: 0, y_px: 0, pad2: 0, in_shooter: false, pad3: [0; 19], flags: 0, pad4: [0; 3] },
        Ball { active: false, pad1: [0; 6], vy: 0, y_px: 0, pad2: 0, in_shooter: false, pad3: [0; 19], flags: 0, pad4: [0; 3] },
        Ball { active: false, pad1: [0; 6], vy: 0, y_px: 0, pad2: 0, in_shooter: false, pad3: [0; 19], flags: 0, pad4: [0; 3] },
    ],
    beam_on: false,
};

fn s5a_is_play_ball(b: &Ball) -> bool {
    b.active && !b.in_shooter && (b.flags & 0x80u8) == 0u8
}

#[inline(never)]
fn trigger_beam(v: bool) {
    G_STATE.beam_on = v;
}

pub fn s5a_step_navel_beam() {
    let mut has_rising: bool = false;
    for bi in 0u8..3u8 {
        let b: &Ball = &G_STATE.balls[bi];
        if s5a_is_play_ball(b) && b.vy < -269i16 && b.y_px > 195u16 && b.y_px < 365u16 {
            has_rising = true;
        }
    }
    trigger_beam(has_rising);
}

pub fn main() -> u8 {
    G_STATE.balls[0].active = true;
    G_STATE.balls[0].in_shooter = true;
    G_STATE.balls[0].vy = -300i16;
    G_STATE.balls[0].y_px = 250u16;
    G_STATE.balls[1].active = true;
    G_STATE.balls[1].in_shooter = false;
    G_STATE.balls[1].flags = 0u8;
    G_STATE.balls[1].vy = -300i16;
    G_STATE.balls[1].y_px = 250u16;
    G_STATE.balls[2].active = false;
    s5a_step_navel_beam();
    let r1: u8 = if G_STATE.beam_on { 1u8 } else { 0u8 };
    G_STATE.balls[1].flags = 0x80u8;
    s5a_step_navel_beam();
    let r2: u8 = if G_STATE.beam_on { 2u8 } else { 0u8 };
    r1 +% r2
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #650");
    let (asm, _, _) = aun_z80::compile_z80_sdasz80("issue650", &prog, CompileOptions::release())
        .expect("sdasz80 #650");
    let fn_start = asm
        .find("s5a_step_navel_beam:\n")
        .expect("s5a_step_navel_beam label");
    let fn_rest = &asm[fn_start..];
    let fn_end = fn_rest.find("\n\n").unwrap_or(fn_rest.len());
    let fn_asm = &fn_rest[..fn_end];
    assert!(
        !fn_asm.contains("push iy") && !fn_asm.contains("pop iy"),
        "issue #650: inlined struct helper must coalesce with loop pointer into one index register without push iy/pop ix:\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("ld a, 0(ix)") && fn_asm.contains("ld l, 7(ix)"),
        "issue #650: both helper and caller field loads must share (ix + d):\n{fn_asm}"
    );

    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("bin #650");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    // First call finds ball[1] rising -> 1; second call has flags=0x80 -> 0; total = 1.
    assert_eq!(cpu.a, 1u8);
}

#[test]
fn z80_e2e_issue651_uchiguri_isolates_main_frame_across_naked_machine_dispatch() {
    let src = r#"
static mut G_TICK: u8 = 0;
static mut G_SINK: u16 = 0;
static mut G_ARR: [u16; 4] = [0xEF01, 0xEF02, 0xEF03, 0xEF04];

#[inline(never)]
fn s3_bits(p: &mut [u16; 4], x: u8, y: u8, z: u8) -> u16 {
    // Force Uchiguri local/scratch spills across an inner call so `s3_bits` writes
    // into its own Uchiguri RAM frame (analogous to `ld (__aun_ram + 799), hl` with 0xEFxx).
    let a: u16 = p[0] +% (x as u16);
    let b: u16 = p[1] +% (y as u16);
    let c: u16 = p[2] +% (z as u16);
    let d: u16 = p[3] +% a +% b;
    s3_leaf(a, b, c, d)
}

#[inline(never)]
fn s3_leaf(a: u16, b: u16, c: u16, d: u16) -> u16 {
    G_SINK = a +% b +% c +% d;
    G_SINK
}

#[dispatch(patchable)]
machine Game {
    state Stage1;
    state Stage3;
    transitions { Stage1 -> Stage3; }
    initial Stage1;
}

impl Game {
    on Stage1 {
        fn step_ball_fast() {
            G_SINK = 1;
        }
        fn render_reticles() {
            G_SINK = G_SINK +% 1;
        }
    }
    on Stage3 {
        fn step_ball_fast() {
            G_SINK = s3_bits(&mut G_ARR, 3u8, 5u8, 7u8);
        }
        fn render_reticles() {
            let v: u16 = s3_bits(&mut G_ARR, 11u8, 13u8, 17u8);
            G_SINK = v;
        }
    }
}

static mut G_GAME: Game = Game::Stage1;

#[naked]
fn physics_step_frame() {
    asm!(
        "call {Game::step_ball_fast}",
        "jp {Game::render_reticles}",
    );
}

pub fn main() -> u8 {
    G_ARR[0] = 0xEF01;
    G_ARR[1] = 0xEF02;
    G_ARR[2] = 0xEF03;
    G_ARR[3] = 0xEF04;
    G_TICK = 0x2A;
    G_GAME.transit(Stage3);
    // Keep an address-taken local array + live scalars in `main()` across `physics_step_frame()`
    // so `main()` allocates an Uchiguri RAM frame; `s3_bits` must NOT overlap or clobber it!
    let frame_start_tick: u8 = G_TICK;
    let mut keep_arr: [u8; 4] = [
        frame_start_tick +% 1u8,
        frame_start_tick +% 2u8,
        frame_start_tick +% 3u8,
        frame_start_tick +% 4u8,
    ];
    let idx: u8 = (frame_start_tick & 3u8);
    keep_arr[idx] = keep_arr[idx];
    physics_step_frame();
    let sum: u8 = frame_start_tick +% keep_arr[0] +% keep_arr[1] +% keep_arr[2] +% keep_arr[3];
    sum
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #651");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("bin #651");

    // Verify `main`'s Uchiguri RAM frame is strictly above (disjoint from) `s3_bits` and
    // `Game::Stage3::step_ball_fast` / `Game::Stage3::render_reticles`.
    let main_frame = out
        .fn_frames
        .iter()
        .find(|f| f.name == "main")
        .expect("main frame");
    let main_lo = main_frame.locals_base;
    let main_hi = main_frame.scratch_base + main_frame.scratch_size;
    assert!(
        main_hi > main_lo,
        "issue #651 test must spill live locals in main(): {main_frame:?}"
    );
    let mut checked_s3_bits = false;
    for callee_name in [
        "s3_bits",
        "s3_leaf",
        "Game::Stage3::step_ball_fast",
        "Game::Stage3::render_reticles",
    ] {
        if let Some(cf) = out.fn_frames.iter().find(|f| f.name == callee_name) {
            let c_lo = cf.locals_base;
            let c_hi = cf.scratch_base + cf.scratch_size;
            if callee_name == "s3_bits" {
                assert!(
                    c_hi > c_lo,
                    "issue #651 test must allocate Uchiguri frame for s3_bits: {cf:?}"
                );
                checked_s3_bits = true;
            }
            if c_hi > c_lo {
                assert!(
                    main_lo >= c_hi,
                    "issue #651: main Uchiguri frame [0x{main_lo:04X}..0x{main_hi:04X}) must not overlap `{callee_name}` frame [0x{c_lo:04X}..0x{c_hi:04X})"
                );
            }
        }
    }
    assert!(checked_s3_bits, "expected s3_bits frame in RamLayout");

    // Execute on Z80 VM and confirm live locals in `main()` survive `physics_step_frame()`!
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    // Run via startup (`__aun_start` / `code_origin`) so SMC dispatch vectors initialize.
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    // Expected: 0x2A + 0x2B + 0x2C + 0x2D + 0x2E = 5 * 42 + 10 = 220 (0xDC)
    assert_eq!(
        cpu.a, 220u8,
        "issue #651: main()'s live locals were clobbered across #[naked] machine dispatch!"
    );
}
