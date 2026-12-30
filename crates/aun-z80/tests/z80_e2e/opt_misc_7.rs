use super::*;

#[test]
fn issue862_1d_ldir_reuses_post_hl_de_and_drops_redundant_zero_guard() {
    let src = r#"
        static mut SRC_BUF: [u8; 32];
        static mut DST_BUF: [u8; 32];
        const CODES: [u8; 3] = [3u8, 2u8, 0u8];

        #[inline(never)]
        fn decode_runs(src0: u16, dst0: u16, codes: &const [u8]) -> u16 {
            let mut src: u16 = src0;
            let mut dst: u16 = dst0;
            let mut k: u8 = 0u8;
            while (k as u16) < (codes.len() as u16) {
                let cnt: u8 = codes[k as u16] & 0x0Fu8;
                if cnt == 0u8 {
                    break;
                }
                for i in 0u8..cnt {
                    unsafe {
                        mem_write_u8(dst +% (i as u16), mem_read_u8(src +% (i as u16)));
                    }
                }
                src = src +% (cnt as u16);
                dst = dst +% (cnt as u16);
                k = k +% 1u8;
            }
            dst
        }

        pub fn main() -> u8 {
            for i in 0u8..8u8 {
                SRC_BUF[i as u16] = i +% 10u8;
            }
            let _end: u16 = decode_runs(&SRC_BUF[0] as u16, &DST_BUF[0] as u16, &CODES);
            if DST_BUF[0] == 10u8 && DST_BUF[4] == 14u8 && DST_BUF[5] == 0u8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #862");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #862");
    let dec_asm = out
        .asm_listing
        .split("\ndecode_runs:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        dec_asm.contains("\n    ldir\n"),
        "issue #862: decode_runs must lower to ldir:\n{dec_asm}"
    );
    // After `ldir`, `src += cnt` and `dst += cnt` must reuse post-`ldir` HL/DE without `add hl, de`.
    let after_ldir = dec_asm.split("\n    ldir\n").nth(1).unwrap_or("");
    assert!(
        !after_ldir.contains("add hl, de"),
        "issue #862: post-ldir ptr advances must reuse HL/DE instead of recomputing `add hl, de`:\n{dec_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1, "issue #862: Z80 VM execution must return 1");
}

#[test]
fn issue863_volatile_loop_prefers_hl_hoists_ix_stride_and_drops_zero_guard() {
    let src = r#"
        volatile static mut ALU_CTRL: u8 @ 0xCFFF;
        volatile static mut GVRAM_ALU: [u8; 4096] @ 0xD000;

        #[inline(never)]
        fn draw_gauge_bar(base: u16, h: u8, max_w: u8, raw_fill: u8, raw_trail: u8, color: u8) {
            let mut fill_w: u8 = raw_fill;
            if fill_w > max_w {
                fill_w = max_w;
            }
            let mut trail_w: u8 = raw_trail;
            if trail_w > max_w {
                trail_w = max_w;
            }
            if fill_w != 0u8 {
                let mut row_off: u16 = base;
                for _y in 0u8..h {
                    ALU_CTRL = color;
                    let mut off: u16 = row_off;
                    for _i in 0u8..fill_w {
                        GVRAM_ALU[off] = 0xFFu8;
                        off = off +% 1u16;
                    }
                    row_off = row_off +% 80u16;
                }
            }
            if trail_w != 0u8 {
                let mut row_off2: u16 = base +% (fill_w as u16);
                for _y2 in 0u8..h {
                    let mut off2: u16 = row_off2;
                    for _j in 0u8..trail_w {
                        GVRAM_ALU[off2] = 0xAAu8;
                        off2 = off2 +% 1u16;
                    }
                    row_off2 = row_off2 +% 80u16;
                }
            }
        }

        #[inline(never)]
        fn draw_kanji_rows(base: u16, rows: u8) {
            let mut off: u16 = base;
            for _r in 0u8..rows {
                GVRAM_ALU[off] = 0xFFu8;
                GVRAM_ALU[off +% 1u16] = 0xFFu8;
                off = off +% 80u16;
            }
        }

        #[inline(never)]
        fn draw_gauge_shared_off(base: u16, fill_w: u8, trail_w: u8) {
            let mut off: u16 = base;
            if fill_w != 0u8 {
                for _i in 0u8..fill_w {
                    GVRAM_ALU[off] = 0xFFu8;
                    off = off +% 1u16;
                }
            }
            if trail_w != 0u8 {
                for _j in 0u8..trail_w {
                    GVRAM_ALU[off] = 0xAAu8;
                    off = off +% 1u16;
                }
            }
        }

        pub fn main() -> u8 {
            draw_gauge_bar(0u16, 2u8, 8u8, 4u8, 2u8, 7u8);
            draw_kanji_rows(160u16, 3u8);
            draw_gauge_shared_off(400u16, 3u8, 2u8);
            let mut ok: u8 = 1u8;
            if GVRAM_ALU[0] != 0xFFu8 || GVRAM_ALU[3] != 0xFFu8 || GVRAM_ALU[80] != 0xFFu8 {
                ok = 0u8;
            }
            if GVRAM_ALU[4] != 0xAAu8 || GVRAM_ALU[5] != 0xAAu8 || GVRAM_ALU[84] != 0xAAu8 {
                ok = 0u8;
            }
            if GVRAM_ALU[160] != 0xFFu8 || GVRAM_ALU[161] != 0xFFu8 {
                ok = 0u8;
            }
            if GVRAM_ALU[320u16] != 0xFFu8 || GVRAM_ALU[321u16] != 0xFFu8 {
                ok = 0u8;
            }
            if GVRAM_ALU[400u16] != 0xFFu8
                || GVRAM_ALU[402u16] != 0xFFu8
                || GVRAM_ALU[403u16] != 0xAAu8
                || GVRAM_ALU[404u16] != 0xAAu8
            {
                ok = 0u8;
            }
            ok
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #863");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #863");
    let gauge_asm = out
        .asm_listing
        .split("\ndraw_gauge_bar:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let kanji_asm = out
        .asm_listing
        .split("\ndraw_kanji_rows:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let shared_asm = out
        .asm_listing
        .split("\ndraw_gauge_shared_off:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !gauge_asm.contains("ld (ix + 0)"),
        "issue #863: draw_gauge_bar must prefer HL over IX:\n{gauge_asm}"
    );
    let after_ctrl = gauge_asm
        .split("0xCFFF")
        .nth(1)
        .unwrap_or("")
        .split("djnz")
        .next()
        .unwrap_or("");
    assert!(
        !after_ctrl.contains("or a\n    jr z,"),
        "issue #863: draw_gauge_bar must drop redundant inner zero-guard:\n{gauge_asm}"
    );
    assert!(
        !shared_asm.contains("ld (ix + 0)"),
        "issue #863: draw_gauge_shared_off must prefer HL over IX:\n{shared_asm}"
    );
    // Check kanji_asm has `ld de, 0x0050` hoisted before the loop label (not inside the loop).
    let kanji_loop_part = kanji_asm.split("add ix, de").next().unwrap_or("");
    let last_label_pos = kanji_loop_part.rfind(":\n").unwrap_or(0);
    let inside_loop = &kanji_loop_part[last_label_pos..];
    assert!(
        !inside_loop.contains("ld de, 0x0050") && !inside_loop.contains("ld de, 80"),
        "issue #863: draw_kanji_rows must hoist constant IX stride out of loop:\n{kanji_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1, "issue #863: Z80 VM execution must return 1");
}

#[test]
fn issue871_rz_balls_no_hl_clobber_and_page_add_lowering() {
    let src = r#"
        struct Rnd {
            num_saves: u8,
            save_col: [u8; 4],
            save_y: [u8; 4],
        }
        static mut G_RND: Rnd;

        #[inline(never)]
        fn rz_balls_overlap_rect(col: u8, y: u8, w: u8, h: u8) -> bool {
            let n: u8 = G_RND.num_saves;
            if n == 0u8 {
                return false;
            }
            let col_end: u8 = col +% w;
            let y_end: u8 = y +% h;
            for i in 0u8..n {
                let sc: u8 = G_RND.save_col[i as u16];
                if sc < col_end && col < sc +% 2u8 {
                    let sy: u8 = G_RND.save_y[i as u16];
                    if sy < y_end && y < sy +% 5u8 {
                        return true;
                    }
                }
            }
            false
        }

        #[inline(never)]
        fn add_vram_base(off: u16) -> u16 {
            0xC000u16 +% off
        }

        pub fn main() -> u8 {
            G_RND.num_saves = 2u8;
            G_RND.save_col[0] = 10u8;
            G_RND.save_y[0] = 20u8;
            G_RND.save_col[1] = 30u8;
            G_RND.save_y[1] = 40u8;
            let hit: bool = rz_balls_overlap_rect(29u8, 38u8, 4u8, 4u8);
            let miss: bool = rz_balls_overlap_rect(50u8, 50u8, 4u8, 4u8);
            let addr: u16 = add_vram_base(0x0123u16);
            if hit && !miss && addr == 0xC123u16 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #871");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #871");
    let rz_asm = out
        .asm_listing
        .split("\nrz_balls_overlap_rect:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let add_asm = out
        .asm_listing
        .split("\nadd_vram_base:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !rz_asm.contains("ld a, b\n    cp d"),
        "issue #871: rz_balls_overlap_rect must fold ld b, (ix+k); ld a, (m); ld d, a; ld a, b; cp d:\n{rz_asm}"
    );
    assert!(
        rz_asm.contains("\n    cp h\n") || rz_asm.contains("\n    cp c\n"),
        "issue #871: rz_balls_overlap_rect must keep col_end in a register without HL clobber:\n{rz_asm}"
    );
    assert!(
        !add_asm.contains("ld de, 0xC000") && !add_asm.contains("ld hl, 0xC000"),
        "issue #871: add_vram_base must lower +0xC000 to high-byte add:\n{add_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1, "issue #871: Z80 VM execution must return 1");
}

#[test]
fn issue867_post_inc_pointer_read_no_de_detour() {
    let src = r#"
        static mut S_SP_PTR: u16;
        static mut S_SP_REM: u8;
        const DATA: [u8; 4] = [0x11u8, 0x22u8, 0x33u8, 0x44u8];

        #[inline(never)]
        fn sp_getb() -> u8 {
            let rem: u8 = S_SP_REM;
            if rem == 0u8 {
                return 0u8;
            }
            let p: u16 = S_SP_PTR;
            let b: u8 = unsafe { mem_read_u8(p) };
            S_SP_PTR = p +% 1u16;
            S_SP_REM = rem -% 1u8;
            b
        }

        pub fn main() -> u8 {
            S_SP_PTR = &DATA[0] as u16;
            S_SP_REM = 3u8;
            let a: u8 = sp_getb();
            let b: u8 = sp_getb();
            let c: u8 = sp_getb();
            let d: u8 = sp_getb();
            if a == 0x11u8 && b == 0x22u8 && c == 0x33u8 && d == 0u8 && S_SP_REM == 0u8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #867");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #867");
    let sp_asm = out
        .asm_listing
        .split("\nsp_getb:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !sp_asm.contains("ex de, hl") && !sp_asm.contains("dec hl"),
        "issue #867: sp_getb must not emit inc hl / ld d,h; ld e,l / dec hl / ex de,hl detour:\n{sp_asm}"
    );
    assert!(
        sp_asm.contains("ld a, (hl)\n    inc hl"),
        "issue #867: sp_getb must emit `ld a, (hl); inc hl` directly:\n{sp_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #867: Z80 VM execution must return 1");
}

#[test]
fn issue868_sldi_hoists_ld_bc_and_reloads_ld_c() {
    let src = r#"
        volatile static mut VRAM: [u8; 512] @ 0xD000;
        const TILE: [u8; 10] = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8];

        #[inline(never)]
        fn blit_2x_rows(src0: u16, dst0: u16, rows: u8) {
            let mut src: u16 = src0;
            let mut dst: u16 = dst0;
            for _r in 0u8..rows {
                unsafe {
                    mem_write_u8(dst, mem_read_u8(src));
                    mem_write_u8(dst +% 1u16, mem_read_u8(src +% 1u16));
                }
                src = src +% 2u16;
                dst = dst +% 80u16;
            }
        }

        pub fn main() -> u8 {
            blit_2x_rows(&TILE[0] as u16, 0xD000u16, 4u8);
            if VRAM[0] == 1u8
                && VRAM[1] == 2u8
                && VRAM[80] == 3u8
                && VRAM[81] == 4u8
                && VRAM[240] == 7u8
                && VRAM[241] == 8u8
            {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #868");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #868");
    let blit_asm = out
        .asm_listing
        .split("\nblit_2x_rows:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        blit_asm.contains("ld bc, 0x0050\n__aun_sldi_") && blit_asm.contains("\n    ld c, 0x50\n"),
        "issue #868: __aun_sldi_* must hoist ld bc, 0x0050 before loop and reload ld c, 0x50 inside:\n{blit_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #868: Z80 VM execution must return 1");
}

#[test]
fn issue869_post_ldir_reuses_hl_de_with_stack_pushed_dst() {
    let src = r#"
        static mut SRC_BUF: [u8; 32];
        static mut DST_BUF: [u8; 32];
        const RUNS: [u8; 4] = [1u8, 3u8, 2u8, 2u8]; // (skip, len) pairs

        #[inline(never)]
        fn blit_runs(src0: u16, dst0: u16, count: u8) -> u16 {
            let mut src: u16 = src0;
            let mut dst: u16 = dst0;
            let mut k: u8 = 0u8;
            while k < count {
                let skip: u8 = RUNS[(k << 1u8) as u16];
                let len: u8 = RUNS[((k << 1u8) +% 1u8) as u16];
                if len != 0u8 {
                    let cur_dst: u16 = dst +% (skip as u16);
                    for i in 0u8..len {
                        unsafe {
                            mem_write_u8(cur_dst +% (i as u16), mem_read_u8(src +% (i as u16)));
                        }
                    }
                    dst = cur_dst +% (len as u16);
                    src = src +% (len as u16);
                }
                k = k +% 1u8;
            }
            dst
        }

        pub fn main() -> u8 {
            for i in 0u8..8u8 {
                SRC_BUF[i as u16] = i +% 0x20u8;
            }
            let _end: u16 = blit_runs(&SRC_BUF[0] as u16, &DST_BUF[0] as u16, 2u8);
            if DST_BUF[0] == 0u8
                && DST_BUF[1] == 0x20u8
                && DST_BUF[3] == 0x22u8
                && DST_BUF[4] == 0u8
                && DST_BUF[6] == 0x23u8
                && DST_BUF[7] == 0x24u8
            {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #869");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #869");
    let blit_asm = out
        .asm_listing
        .split("\nblit_runs:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        blit_asm.contains("\n    ldir\n"),
        "issue #869: blit_runs must lower to ldir:\n{blit_asm}"
    );
    let after_ldir = blit_asm.split("\n    ldir\n").nth(1).unwrap_or("");
    assert!(
        !after_ldir.contains("add hl, de") && !after_ldir.contains("pop hl"),
        "issue #869: post-ldir must reuse HL/DE without pop hl / add hl, de:\n{blit_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1, "issue #869: Z80 VM execution must return 1");
}

#[test]
fn issue870_gauge_bar_disjoint_hl_ix_and_kanji_stride_djnz() {
    let src = r#"
        volatile static mut GVRAM_ALU: [u8; 4096] @ 0xD000;
        static mut SIDE_COUNT: u8;

        #[inline(never)]
        fn bump_side() {
            SIDE_COUNT = SIDE_COUNT +% 1u8;
        }

        // Case 1: 2D gauge bar where fill + trail share an IX cursor per row, and HL is
        // reloaded after IX dies at the end of each row (`row_off += 80`).
        #[inline(never)]
        fn draw_gauge_2d(base: u16, h: u8, fill_w: u8, trail_w: u8) {
            let mut row_off: u16 = base;
            for _y in 0u8..h {
                let mut p: u16 = row_off;
                if fill_w != 0u8 {
                    for _i in 0u8..fill_w {
                        GVRAM_ALU[p] = 0xFFu8;
                        p = p +% 1u16;
                    }
                }
                if trail_w != 0u8 {
                    for _j in 0u8..trail_w {
                        GVRAM_ALU[p] = 0xAAu8;
                        p = p +% 1u16;
                    }
                }
                row_off = row_off +% 80u16;
            }
        }

        // Case 2: kanji 2-byte strided volatile loop followed by a call (must still hoist
        // `ld de, 0x0050` out of the loop and use `djnz` instead of `dec b; jr nz`).
        #[inline(never)]
        fn draw_kanji_and_call(base: u16, rows: u8) {
            let mut off: u16 = base;
            for _r in 0u8..rows {
                GVRAM_ALU[off] = 0xFFu8;
                GVRAM_ALU[off +% 1u16] = 0xFFu8;
                off = off +% 80u16;
            }
            bump_side();
        }

        pub fn main() -> u8 {
            SIDE_COUNT = 0u8;
            draw_gauge_2d(0u16, 2u8, 3u8, 2u8);
            draw_kanji_and_call(240u16, 3u8);
            if GVRAM_ALU[0] == 0xFFu8
                && GVRAM_ALU[2] == 0xFFu8
                && GVRAM_ALU[3] == 0xAAu8
                && GVRAM_ALU[80] == 0xFFu8
                && GVRAM_ALU[84] == 0xAAu8
                && GVRAM_ALU[240] == 0xFFu8
                && GVRAM_ALU[401u16] == 0xFFu8
                && SIDE_COUNT == 1u8
            {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #870");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #870");
    let gauge_asm = out
        .asm_listing
        .split("\ndraw_gauge_2d:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let kanji_asm = out
        .asm_listing
        .split("\ndraw_kanji_and_call:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !gauge_asm.contains("ld (ix + 0)"),
        "issue #870: draw_gauge_2d must demote volatile IX loops to HL:\n{gauge_asm}"
    );
    let kanji_loop_part = kanji_asm.split("add ix, de").next().unwrap_or("");
    let last_label_pos = kanji_loop_part.rfind(":\n").unwrap_or(0);
    let inside_loop = &kanji_loop_part[last_label_pos..];
    assert!(
        !inside_loop.contains("ld de, 0x0050"),
        "issue #870: draw_kanji_and_call must hoist ld de, 0x0050 even when followed by a call:\n{kanji_asm}"
    );
    assert!(
        kanji_asm.contains("\n    djnz "),
        "issue #870: draw_kanji_and_call must use djnz instead of dec b; jr nz:\n{kanji_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1, "issue #870: Z80 VM execution must return 1");
}

#[test]
fn issue872_strided_xor8_loop_promotes_hl_ix_and_hoists_stride() {
    let src = r#"
        static mut VRAM_BUF: [u8; 640];
        const MASK: [u8; 8] = [0x01u8, 0x02u8, 0x04u8, 0x08u8, 0x10u8, 0x20u8, 0x40u8, 0x80u8];

        #[inline(never)]
        fn xor8_all(g_in: u16, p_in: u16) -> u16 {
            let mut g: u16 = g_in;
            let mut p: u16 = p_in;
            unsafe {
                for _k in 0u8..8u8 {
                    mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p));
                    p = p +% 1u16;
                    g = g +% 80u16;
                }
            }
            p
        }

        pub fn main() -> u8 {
            VRAM_BUF[0] = 0xF0u8;
            VRAM_BUF[80] = 0xF0u8;
            VRAM_BUF[560u16] = 0x0Fu8;
            let end_p: u16 = xor8_all(&VRAM_BUF[0] as u16, &MASK[0] as u16);
            if end_p == (&MASK[0] as u16) +% 8u16
                && VRAM_BUF[0] == 0xF1u8
                && VRAM_BUF[80] == 0xF2u8
                && VRAM_BUF[560u16] == 0x8Fu8
            {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #872");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #872");
    let xor_asm = out
        .asm_listing
        .split("\nxor8_all:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        xor_asm.contains("xor (hl)\n    ld (hl), a\n    add hl, de")
            || (xor_asm.contains("ld de, 0x0050")
                && xor_asm.contains("exx")
                && xor_asm.contains("ld (hl), a\n    add hl, de")),
        "issue #872: xor8_all must promote RMW g to HL, hoist DE=80, and keep p in IX or shadow DE':\n{xor_asm}"
    );
    assert!(
        !xor_asm.contains("ld (__aun_ram"),
        "issue #872: xor8_all must have zero RAM spills in the loop:\n{xor_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1, "issue #872: Z80 VM execution must return 1");
}

#[test]
fn issue876_hot_caller_avoids_bank_exit_ei_call_sharing() {
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBE00..0xBFFF;
            bank_group HighWindow @ 0xC000..0xFFFF {
                bank HighMainRam @ 0xC000..0xFFFF;
                bank VramAlu @ 0xC000..0xFFFF requires di;
                default HighMainRam;
                switch(to) {
                    HighMainRam => { io_out(0x35, 0x00); io_out(0x5F, 0x00); io_out(0x5E, 0x00); }
                    VramAlu     => { io_out(0x35, 0x80); io_out(0x34, 0xFF); }
                }
            }
        }

        #[space(VramAlu)]
        static mut GVRAM: [u8; 64] @ 0xC000;

        #[hot]
        #[inline(never)]
        fn hot_touch1(i: u8) {
            with bank(VramAlu) { GVRAM[i as u16] = 0x11u8; }
        }

        #[hot]
        #[inline(never)]
        fn hot_touch2(i: u8) {
            with bank(VramAlu) { GVRAM[i as u16] = 0x22u8; }
        }

        #[inline(never)]
        fn di_touch1(i: u8) {
            critical { with bank(VramAlu) { GVRAM[i as u16] = 0x33u8; } }
        }

        #[inline(never)]
        fn di_touch2(i: u8) {
            critical { with bank(VramAlu) { GVRAM[i as u16] = 0x44u8; } }
        }

        pub fn main() -> u8 {
            hot_touch1(0u8);
            hot_touch2(1u8);
            di_touch1(2u8);
            di_touch2(3u8);
            1u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #876");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #876");
    let ei_helper = out
        .asm_listing
        .split("\n__aun_bank_exit_HighWindow_HighMainRam_ei")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !ei_helper.is_empty() && !ei_helper.contains("call __aun_bank_exit_"),
        "issue #876: bank_exit_ei helper called from #[hot] must not pay +27 T call sharing:\n{ei_helper}"
    );
}

#[test]
fn issue879_hot_overrides_size_goal_locally() {
    let src = r#"
        static mut SRC: [u8; 16];
        static mut DST_HOT: [u8; 16];
        static mut DST_COLD: [u8; 16];

        #[hot]
        #[inline(never)]
        fn copy8_hot(src: u16, dst: u16) {
            unsafe {
                for i in 0u8..12u8 {
                    mem_write_u8(dst +% (i as u16), mem_read_u8(src +% (i as u16)));
                }
            }
        }

        #[inline(never)]
        fn copy8_size(src: u16, dst: u16) {
            unsafe {
                for i in 0u8..12u8 {
                    mem_write_u8(dst +% (i as u16), mem_read_u8(src +% (i as u16)));
                }
            }
        }

        pub fn main() -> u8 {
            for i in 0u8..12u8 {
                SRC[i as u16] = i +% 0x40u8;
            }
            copy8_hot(&SRC[0] as u16, &DST_HOT[0] as u16);
            copy8_size(&SRC[0] as u16, &DST_COLD[0] as u16);
            if DST_HOT[0] == 0x40u8
                && DST_HOT[11] == 0x4Bu8
                && DST_COLD[0] == 0x40u8
                && DST_COLD[11] == 0x4Bu8
            {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #879");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #879");
    let hot_asm = out
        .asm_listing
        .split("\ncopy8_hot:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let size_asm = out
        .asm_listing
        .split("\ncopy8_size:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        hot_asm.lines().filter(|l| l.trim() == "ldi").count() >= 12
            && !hot_asm.contains("\n    ldir\n"),
        "issue #879: #[hot] copy8_hot must unroll to 12x ldi even under OptGoal::Size:\n{hot_asm}"
    );
    assert!(
        size_asm.contains("\n    ldir\n"),
        "issue #879: non-hot copy8_size must remain compact ldir under OptGoal::Size:\n{size_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #879: Z80 VM execution must return 1");
}

#[test]
fn issue874_hoists_hl_stride_and_folds_shift_mask_shift() {
    let src = r#"
        static mut GRID: [u8; 40];
        static mut MASK_ROW: [u8; 8];

        #[inline(never)]
        fn or_strided_hl(n: u8) -> u8 {
            let mut acc: u8 = 0u8;
            let mut p: u16 = &GRID[0] as u16;
            for i in 0u8..n {
                acc = acc | MASK_ROW[i as u16] | unsafe { mem_read_u8(p) };
                p = p +% 5u16;
            }
            acc
        }

        #[inline(never)]
        fn bit3_to_bit4(x: u8) -> u8 {
            ((x >> 3u8) & 1u8) << 4u8
        }

        pub fn main() -> u8 {
            GRID[0] = 0x01u8;
            GRID[5] = 0x02u8;
            GRID[10] = 0x04u8;
            MASK_ROW[0] = 0x10u8;
            MASK_ROW[1] = 0x20u8;
            MASK_ROW[2] = 0x00u8;
            let s: u8 = or_strided_hl(3u8);
            let b0: u8 = bit3_to_bit4(0x00u8);
            let b1: u8 = bit3_to_bit4(0x08u8);
            let b2: u8 = bit3_to_bit4(0xF7u8);
            if s == 0x37u8 && b0 == 0x00u8 && b1 == 0x10u8 && b2 == 0x00u8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #874");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #874");
    let or_asm = out
        .asm_listing
        .split("\nor_strided_hl:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let sh_asm = out
        .asm_listing
        .split("\nbit3_to_bit4:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let loop_part = or_asm.split("add hl, de").next().unwrap_or("");
    let last_lbl = loop_part.rfind(":\n").unwrap_or(0);
    let inside = &loop_part[last_lbl..];
    assert!(
        !inside.contains("ld de, 0x0005"),
        "issue #874: or_strided_hl must hoist ld de, 0x0005 out of add hl, de loop:\n{or_asm}"
    );
    assert!(
        !sh_asm.contains("rrca") && sh_asm.contains("add a, a") && sh_asm.contains("and 0x10"),
        "issue #874: bit3_to_bit4 must simplify (((x >> 3) & 1) << 4) to `add a, a; and 0x10`:\n{sh_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #874: Z80 VM execution must return 1");
}

#[test]
fn issue873_unroll_ldi8_slide_and_2d_ldir_8bit_stride() {
    let src = r#"
        static mut SRC: [u8; 256] = [0u8; 256];
        static mut DST: [u8; 256] = [0u8; 256];
        static mut SCR: [u8; 320] = [0u8; 320];

        #[inline(never)]
        #[hot]
        fn copy_256() {
            for i in 0u16..256u16 {
                DST[i] = SRC[i];
            }
        }

        #[inline(never)]
        fn copy_bytes_unroll(n: u8) {
            #[unroll(100%)]
            for i in 0u8..n {
                DST[i as u16] = SRC[i as u16];
            }
        }

        #[inline(never)]
        fn copy_rect_bounded(d_in: u16, s_in: u16, w: u8, h: u8) {
            if w == 0u8 || w > 80u8 || h == 0u8 {
                return;
            }
            let mut d = d_in;
            let mut s = s_in;
            let ss: u16 = w as u16;
            unsafe {
                for _y in 0u8..h {
                    for x in 0u8..w {
                        mem_write_u8(d +% (x as u16), mem_read_u8(s +% (x as u16)));
                    }
                    d = d +% 80u16;
                    s = s +% ss;
                }
            }
        }

        pub fn main() -> u8 {
            for i in 0u16..256u16 {
                SRC[i] = (i as u8) ^ 0x5Au8;
                DST[i] = 0u8;
            }
            copy_256();
            if DST[0] != 0x5Au8 || DST[255] != (255u8 ^ 0x5Au8) {
                return 0u8;
            }
            for i in 0u16..256u16 {
                DST[i] = 0u8;
            }
            copy_bytes_unroll(19u8);
            if DST[0] != 0x5Au8 || DST[18] != (18u8 ^ 0x5Au8) || DST[19] != 0u8 {
                return 0u8;
            }
            copy_rect_bounded(addr_of(SCR), addr_of(SRC), 5u8, 3u8);
            if SCR[0] != 0x5Au8 || SCR[80] != (5u8 ^ 0x5Au8) || SCR[164] != (14u8 ^ 0x5Au8) {
                return 0u8;
            }
            1u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #873");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #873");
    let c256_asm = out
        .asm_listing
        .split("\ncopy_256:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let cbytes_asm = out
        .asm_listing
        .split("\ncopy_bytes_unroll:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let crect_asm = out
        .asm_listing
        .split("\ncopy_rect_bounded:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        c256_asm.contains("jp pe,") && !c256_asm.contains("ldir"),
        "issue #873: copy_256 under #[hot] must emit 8x ldi + jp pe loop:\n{c256_asm}"
    );
    assert!(
        cbytes_asm.contains("jp (iy)")
            && cbytes_asm.contains("jp pe,")
            && !cbytes_asm.contains("ldir"),
        "issue #873: copy_bytes_unroll with #[unroll(100%)] must emit jp (iy) 8x ldi slide:\n{cbytes_asm}"
    );
    assert!(
        crect_asm.contains("ld c, a") && crect_asm.contains("add hl, bc"),
        "issue #873: copy_rect_bounded with w <= 80 must keep 80-w in A (`ld c, a; add hl, bc`):\n{crect_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 200_000);
    assert_eq!(cpu.a, 1, "issue #873: Z80 VM execution must return 1");
}

#[test]
fn issue875_caps_overlap_rect_keeps_scan_ptr_in_hl() {
    let src = r#"
        static mut CAP_VIS: [u8; 6] = [0u8; 6];
        static mut CAP_COL_Y: [u8; 12] = [0u8; 12];

        #[inline(never)]
        fn caps_overlap_rect(col: u8, y: u8, w: u8, h: u8) -> bool {
            let col_end: u8 = col +% w;
            let y_end: u8 = y +% h;
            for i in 0u8..6u8 {
                if CAP_VIS[i] == 0u8 {
                    continue;
                }
                let cc: u8 = CAP_COL_Y[i << 1u8];
                let cy: u8 = CAP_COL_Y[(i << 1u8) +% 1u8];
                if cc < col_end && col < cc +% 3u8 && cy < y_end && y < cy +% 9u8 {
                    return true;
                }
            }
            false
        }

        pub fn main() -> u8 {
            CAP_VIS[2] = 1u8;
            CAP_COL_Y[4] = 10u8;
            CAP_COL_Y[5] = 20u8;
            let hit = caps_overlap_rect(11u8, 22u8, 4u8, 4u8);
            let miss = caps_overlap_rect(30u8, 22u8, 4u8, 4u8);
            if hit && !miss { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #875");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #875");
    let fn_asm = out
        .asm_listing
        .split("\ncaps_overlap_rect:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let loop_hdr = fn_asm.split("caps_overlap_rect_bb").nth(1).unwrap_or("");
    assert!(
        loop_hdr.starts_with("2:\n    ld a, (hl)")
            || loop_hdr.contains(":\n    ld a, (hl)\n    or a\n    jr z,")
            || loop_hdr.contains(":\n    ld a, (de)\n    or a\n    jr z,"),
        "issue #875: caps_overlap_rect must keep CAP_VIS scan pointer in HL/DE on fast path:\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("inc hl\n    djnz ") || fn_asm.contains("inc de\n    djnz "),
        "issue #875: caps_overlap_rect latch must be `inc hl/de; djnz` with zero RAM reload/store:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #875: Z80 VM execution must return 1");
}

#[test]
fn issue878_unrolled_sp_xor8_uses_ld_a_bc_and_bit_k_r() {
    let src = r#"
        static mut VRAM: [u8; 640] = [0u8; 640];
        static mut PAT: [u8; 8] = [0x11u8, 0x22u8, 0x33u8, 0x44u8, 0x55u8, 0x66u8, 0x77u8, 0x88u8];

        #[inline(never)]
        #[hot]
        fn sp_xor8_fast(g_in: u16, p_in: u16, fm_in: u8) -> u16 {
            let mut g: u16 = g_in;
            let mut p: u16 = p_in;
            let mut fm: u8 = fm_in;
            unsafe {
                #[unroll(100%)]
                for _k in 0u8..8u8 {
                    if (fm & 0x80u8) != 0u8 {
                        mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p));
                        p = p +% 1u16;
                    }
                    fm = fm << 1u8;
                    g = g +% 80u16;
                }
            }
            p
        }

        pub fn main() -> u8 {
            VRAM[0] = 0xFFu8;
            VRAM[160] = 0xF0u8;
            VRAM[560u16] = 0x0Fu8;
            // bits 7, 5, 0 set -> rows 0, 2, 7 (3 bytes consumed from PAT)
            let p_end = sp_xor8_fast(addr_of(VRAM), addr_of(PAT), 0xA1u8);
            let ok_p = p_end == (addr_of(PAT) +% 3u16);
            let ok_v = VRAM[0] == (0xFFu8 ^ 0x11u8)
                && VRAM[80] == 0u8
                && VRAM[160] == (0xF0u8 ^ 0x22u8)
                && VRAM[560u16] == (0x0Fu8 ^ 0x33u8);
            if ok_p && ok_v { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #878");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #878");
    let fn_asm = out
        .asm_listing
        .split("\nsp_xor8_fast:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        fn_asm
            .matches("ld a, (bc)\n    xor (hl)\n    ld (hl), a")
            .count()
            == 8
            || fn_asm
                .matches("ld a, (de)\n    xor (hl)\n    ld (hl), a")
                .count()
                == 8,
        "issue #878/#882: all 8 unrolled bits of sp_xor8_fast must fold into `ld a, (bc)/(de); xor (hl); ld (hl), a`:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("ld hl, (__aun_ram"),
        "issue #882: unrolled sp_xor8_fast must step g in HL via hoisted `ld de, 0x0050; add hl, de` with zero RAM reloads of g:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("push hl\n    ld a, (hl)\n    ld h, b"),
        "issue #878: sp_xor8_fast must not emit push/pop hl around (bc) read:\n{fn_asm}"
    );
    let bit_cnt = fn_asm.matches("    bit ").count();
    let static_masks = [
        "and 0x40", "and 0x20", "and 0x10", "and 0x08", "and 0x04", "and 0x02", "and 0x01",
    ]
    .iter()
    .filter(|&&m| fn_asm.contains(m))
    .count();
    assert!(
        !fn_asm.contains("add a, a") && (bit_cnt >= 6 || static_masks >= 6),
        "issue #878: unrolled sp_xor8_fast must fold shifted fm tests to static masks / `bit k, r` with zero `add a, a` shifts:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #878: Z80 VM execution must return 1");
}

#[test]
fn issue872_two_strided_xor_loops_in_one_fn_both_promote() {
    let src = r#"
        static mut VRAM: [u8; 640] = [0u8; 640];
        static mut PAT: [u8; 16] = [
            0x11u8, 0x22u8, 0x33u8, 0x44u8, 0x55u8, 0x66u8, 0x77u8, 0x88u8,
            0x99u8, 0xAAu8, 0xBBu8, 0xCCu8, 0xDDu8, 0xEEu8, 0xF1u8, 0x0Fu8,
        ];

        #[inline(never)]
        fn sp_xor8_dual(g_in: u16, p_in: u16, fm_in: u8) -> u16 {
            let mut g: u16 = g_in;
            let mut p: u16 = p_in;
            unsafe {
                if fm_in == 0xFFu8 {
                    for _k in 0u8..8u8 {
                        mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p));
                        p = p +% 1u16;
                        g = g +% 80u16;
                    }
                } else {
                    let mut fm: u8 = fm_in;
                    for _k in 0u8..8u8 {
                        if (fm & 0x80u8) != 0u8 {
                            mem_write_u8(g, mem_read_u8(g) ^ mem_read_u8(p));
                            p = p +% 1u16;
                        }
                        fm = fm << 1u8;
                        g = g +% 80u16;
                    }
                }
            }
            p
        }

        pub fn main() -> u8 {
            VRAM[0] = 0xFFu8;
            VRAM[560u16] = 0xF0u8;
            let p1 = sp_xor8_dual(addr_of(VRAM), addr_of(PAT), 0xFFu8);
            let ok1 = p1 == (addr_of(PAT) +% 8u16)
                && VRAM[0] == (0xFFu8 ^ 0x11u8)
                && VRAM[560u16] == (0xF0u8 ^ 0x88u8);
            let p2 = sp_xor8_dual(addr_of(VRAM), p1, 0x81u8);
            let ok2 = p2 == (addr_of(PAT) +% 10u16)
                && VRAM[0] == (0xFFu8 ^ 0x11u8 ^ 0x99u8)
                && VRAM[560u16] == (0xF0u8 ^ 0x88u8 ^ 0xAAu8);
            if ok1 && ok2 { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #872 dual");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #872 dual");
    let fn_asm = out
        .asm_listing
        .split("\nsp_xor8_dual:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let add_hl_de_cnt = fn_asm.matches("add hl, de").count();
    assert!(
        add_hl_de_cnt >= 2 && !fn_asm.contains("add ix, de"),
        "issue #872: both loops in sp_xor8_dual must promote to HL+DE stride with zero `add ix, de` (add hl, de count={add_hl_de_cnt}):\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #872 dual: Z80 VM execution must return 1");
}

#[test]
fn issue875_cold_arm_clobbers_hl_and_conditional_early_exit() {
    // Reproduces the `caps_overlap_rect` shape where the cold arm clobbers `HL`
    // (computing `RZ_CAP_COL_Y + 2*(6-b)`) AND exits via a conditional `jr c, bb_ret`.
    let src = r#"
        static mut CAP_VIS: [u8; 6] = [0u8; 6];
        static mut CAP_COL_Y: [u8; 12] = [0u8; 12];
        static mut AUX: [u8; 6] = [0u8; 6];

        #[inline(never)]
        fn caps_overlap_clobber_hl(col: u8, y: u8, w: u8, h: u8) -> bool {
            let col_end: u8 = col +% w;
            let y_end: u8 = y +% h;
            for i in 0u8..6u8 {
                if CAP_VIS[i] == 0u8 {
                    continue;
                }
                let idx: u8 = (i << 1u8) +% AUX[i];
                let cc: u8 = CAP_COL_Y[idx];
                let cy: u8 = CAP_COL_Y[idx +% 1u8];
                if cc < col_end && col < cc +% 3u8 && cy < y_end && y < cy +% 9u8 {
                    return true;
                }
            }
            false
        }

        pub fn main() -> u8 {
            CAP_VIS[3] = 1u8;
            CAP_COL_Y[6] = 10u8;
            CAP_COL_Y[7] = 20u8;
            let hit = caps_overlap_clobber_hl(11u8, 22u8, 4u8, 4u8);
            let miss = caps_overlap_clobber_hl(30u8, 22u8, 4u8, 4u8);
            if hit && !miss { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #875 cold");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #875 cold");
    let fn_asm = out
        .asm_listing
        .split("\ncaps_overlap_clobber_hl:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        fn_asm.contains(":\n    ld a, (hl)\n    or a\n    jr z,")
            || fn_asm.contains(":\n    ld a, (de)\n    or a\n    jr z,"),
        "issue #875: fast path must test `ld a, (hl/de); or a; jr z` with zero RAM reload:\n{fn_asm}"
    );
    let in_loop = fn_asm
        .split("caps_overlap_clobber_hl_bb2:")
        .nth(1)
        .or_else(|| fn_asm.split("caps_overlap_clobber_hl_bb1:").nth(1))
        .unwrap_or("")
        .split("djnz ")
        .next()
        .unwrap_or("");
    assert!(
        (in_loop.contains("inc hl") || in_loop.contains("inc de"))
            && !in_loop.contains("ld hl, (__aun_ram")
            && !in_loop.contains("ld de, (__aun_ram")
            && !in_loop.contains("), hl")
            && !in_loop.contains("), de"),
        "issue #875: loop must keep scan pointer in HL/DE with zero RAM reload/store:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #875 cold: Z80 VM execution must return 1");
}

#[test]
fn issue880_ldi8_jp_iy_exempt_in_stack_depth_analysis() {
    let src = r#"
        static mut SRC: [u8; 64] = [0u8; 64];
        static mut DST: [u8; 64] = [0u8; 64];

        #[inline(never)]
        #[hot]
        fn copy_bytes_hot(n: u8) {
            for i in 0u8..n {
                DST[i as u16] = SRC[i as u16];
            }
        }

        pub fn main() -> u8 {
            SRC[0] = 0x42u8;
            copy_bytes_hot(19u8);
            if DST[0] == 0x42u8 { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #880");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #880");
    assert!(
        out.asm_listing.contains("jp (iy)") && out.asm_listing.contains("__aun_ldi8_"),
        "issue #880: copy_bytes_hot must emit __aun_ldi8_* jp (iy) slide:\n{}",
        out.asm_listing
    );
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "issue #880: __aun_ldi8_* jp (iy) must not break static stack-bound verification: {:?}",
        out.stack_analysis
    );
}

#[test]
fn issue881_hot_and_unroll_preserve_ldi8_and_djnz_loops() {
    let src = r#"
        static mut SRC: [u8; 256] = [0u8; 256];
        static mut DST: [u8; 256] = [0u8; 256];
        volatile static mut GVRAM: [u8; 64] @ 0xC000;

        #[inline(never)]
        fn copy_256_unroll90() {
            #[unroll(90%)]
            for i in 0u16..256u16 {
                DST[i] = SRC[i];
            }
        }

        #[inline(never)]
        #[hot]
        fn fill_gauge_hot(full: u8) {
            for x in 0u8..full {
                GVRAM[x as u16] = 0xFFu8;
            }
        }

        pub fn main() -> u8 {
            for i in 0u16..256u16 {
                SRC[i] = i as u8;
            }
            copy_256_unroll90();
            fill_gauge_hot(8u8);
            if DST[0] == 0u8 && DST[255] == 255u8 && GVRAM[7] == 0xFFu8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #881");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #881");
    let copy_asm = out
        .asm_listing
        .split("\ncopy_256_unroll90:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let fill_asm = out
        .asm_listing
        .split("\nfill_gauge_hot:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        copy_asm.contains("jp pe,") && !copy_asm.contains("push hl"),
        "issue #881: #[unroll(90%)] on 256B copy must emit 8x ldi + jp pe, not 4x scalar unroll:\n{copy_asm}"
    );
    assert!(
        fill_asm.matches("ld (hl), 0xFF").count() == 1 && !fill_asm.contains("ld (ix + 1)"),
        "issue #881: #[hot] runtime volatile fill must keep single-step loop, not 2x scalar unroll:\n{fill_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 200_000);
    assert_eq!(cpu.a, 1, "issue #881: Z80 VM execution must return 1");
}

#[test]
fn issue884_unrolled_strided_ldi_ld_c_and_c000_fold() {
    let src = r#"
        static mut BUF: [u8; 16] = [0u8; 16];
        volatile static mut GVRAM: [u8; 512] @ 0xC000;

        #[inline(never)]
        #[hot]
        fn restore_2x5(gv_off: u16) {
            let mut s: u16 = addr_of(BUF);
            let mut d: u16 = 0xC000u16 +% gv_off;
            unsafe {
                for _r in 0u8..5u8 {
                    mem_write_u8(d, mem_read_u8(s));
                    mem_write_u8(d +% 1u16, mem_read_u8(s +% 1u16));
                    s = s +% 2u16;
                    d = d +% 80u16;
                }
            }
        }

        pub fn main() -> u8 {
            for i in 0u8..10u8 {
                BUF[i as u16] = i +% 0x10u8;
            }
            restore_2x5(4u16);
            if GVRAM[4] == 0x10u8 && GVRAM[5] == 0x11u8 && GVRAM[324u16] == 0x18u8 && GVRAM[325u16] == 0x19u8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #884");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #884");
    let fn_asm = out
        .asm_listing
        .split("\nrestore_2x5:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert_eq!(
        fn_asm.matches("ld bc, 0x0050").count(),
        1,
        "issue #884: unrolled 5-row strided ldi must emit `ld bc, 0x0050` once and `ld c, 0x50` on subsequent rows:\n{fn_asm}"
    );
    assert!(
        fn_asm.matches("ld c, 0x50").count() >= 3,
        "issue #884: subsequent rows must reload only `ld c, 0x50`:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("ld de, 0xC000") && fn_asm.contains("add a, 0xC0"),
        "issue #884: +0xC000 before strided ldi must fold to `ld a, h; add a, 0xC0; ld h, a`:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #884: Z80 VM execution must return 1");
}

#[test]
fn issue886_sla_hl_and_inc_hl_for_adjacent_ram_shift_dec() {
    let src = r#"
        static mut OUT: [u8; 8] = [0u8; 8];
        static mut M: u8 = 0u8;
        static mut CNT: u8 = 0u8;

        #[inline(never)]
        fn helper(idx: u8, val: u8) {
            OUT[idx as u16] = val;
        }

        #[inline(never)]
        fn shift_and_count(mask_in: u8) {
            M = mask_in;
            CNT = 8u8;
            while CNT != 0u8 {
                if (M & 0x80u8) != 0u8 {
                    helper(8u8 -% CNT, CNT);
                }
                M = M << 1u8;
                CNT = CNT -% 1u8;
            }
        }

        pub fn main() -> u8 {
            shift_and_count(0xA1u8);
            if OUT[0] == 8u8 && OUT[1] == 0u8 && OUT[2] == 6u8 && OUT[7] == 1u8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #886");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #886");
    let fn_asm = out
        .asm_listing
        .split("\nshift_and_count:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        fn_asm.contains("sla (hl)\n    inc hl\n    dec (hl)")
            || fn_asm.contains("sla (hl)\n    dec hl\n    dec (hl)"),
        "issue #886: shift_and_count must fold adjacent RAM shift+dec to `sla (hl); inc/dec hl; dec (hl)`:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #886: Z80 VM execution must return 1");
}

#[test]
fn issue883_rz_balls_overlap_rect_lowers_to_djnz_and_drops_dead_ld_b_ix() {
    let src = r#"
        struct RndState {
            save_col: [u8; 3],
            save_y: [u8; 3],
            pad: [u8; 2],
            num_saves: u8,
        }
        static mut G_RND: RndState = RndState {
            save_col: [0u8; 3],
            save_y: [0u8; 3],
            pad: [0u8; 2],
            num_saves: 0u8,
        };

        #[inline(never)]
        fn rz_balls_overlap_rect(col: u8, y: u8, w: u8, h: u8) -> bool {
            let n: u8 = G_RND.num_saves;
            if n == 0u8 {
                return false;
            }
            let col_end: u8 = col +% w;
            let y_end: u8 = y +% h;
            for i in 0u8..n {
                let sc: u8 = G_RND.save_col[i];
                if sc < col_end && col < sc +% 2u8 {
                    let sy: u8 = G_RND.save_y[i];
                    if sy < y_end && y < sy +% 5u8 {
                        return true;
                    }
                }
            }
            false
        }

        pub fn main() -> u8 {
            G_RND.num_saves = 2u8;
            G_RND.save_col[0] = 4u8;
            G_RND.save_y[0] = 10u8;
            G_RND.save_col[1] = 20u8;
            G_RND.save_y[1] = 30u8;
            let hit = rz_balls_overlap_rect(20u8, 32u8, 3u8, 4u8);
            let miss = rz_balls_overlap_rect(50u8, 32u8, 3u8, 4u8);
            if hit && !miss { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #883");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #883");
    let fn_asm = out
        .asm_listing
        .split("\nrz_balls_overlap_rect:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        fn_asm.contains("djnz "),
        "issue #883: rz_balls_overlap_rect must lower non-zero-guarded 0..n loop to djnz:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("ld b, (ix + 0)\n    ld a, b"),
        "issue #883: dead `ld b, (ix + 0); ld a, b` must fold to `ld a, (ix + 0)`:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #883: Z80 VM execution must return 1");
}

#[test]
fn issue885_hot_2d_ldir_and_bounded_run_use_ldi8_slide() {
    let src = r#"
        static mut SRC_BUF: [u8; 64] = [0u8; 64];
        static mut DST_BUF: [u8; 64] = [0u8; 64];
        static mut CMDS: [u8; 4] = [0u8; 4];

        #[hot]
        #[inline(never)]
        pub fn copy_rect_2d(d_in: u16, s_in: u16, w: u8, h: u8, stride: u16) {
            if w == 0u8 || h == 0u8 {
                return;
            }
            let mut d = d_in;
            let mut s = s_in;
            let ss: u16 = w as u16;
            unsafe {
                for _row in 0u8..h {
                    for x in 0u8..w {
                        mem_write_u8(d +% (x as u16), mem_read_u8(s +% (x as u16)));
                    }
                    d = d +% stride;
                    s = s +% ss;
                }
            }
        }

        #[hot]
        #[inline(never)]
        pub fn copy_rect_2d_unroll(d_in: u16, s_in: u16, w: u8, h: u8, stride: u16) {
            if w == 0u8 || h == 0u8 {
                return;
            }
            let mut d = d_in;
            let mut s = s_in;
            let ss: u16 = w as u16;
            unsafe {
                #[unroll(100%)]
                for _row in 0u8..h {
                    for x in 0u8..w {
                        mem_write_u8(d +% (x as u16), mem_read_u8(s +% (x as u16)));
                    }
                    d = d +% stride;
                    s = s +% ss;
                }
            }
        }

        #[hot]
        #[inline(never)]
        pub fn blit_runs(dst_in: &mut [u8; 64], src_in: &[u8; 64], cmds: &[u8; 4], n: u8) {
            let mut d_off: u8 = 0u8;
            let mut s_off: u8 = 0u8;
            let mut i: u8 = 0u8;
            while i < n {
                let code: u8 = cmds[i];
                i = i +% 1u8;
                let cnt: u8 = code & 0x0Fu8;
                if cnt != 0u8 {
                    for k in 0u8..cnt {
                        dst_in[d_off +% k] = src_in[s_off +% k];
                    }
                    d_off = d_off +% cnt;
                    s_off = s_off +% cnt;
                }
            }
        }

        pub fn main() -> u8 {
            for i in 0u8..32u8 {
                SRC_BUF[i] = i +% 1u8;
                DST_BUF[i] = 0u8;
            }
            copy_rect_2d(addr_of(DST_BUF), addr_of(SRC_BUF), 5u8, 3u8, 8u16);
            let ok1 = DST_BUF[0] == 1u8
                && DST_BUF[4] == 5u8
                && DST_BUF[5] == 0u8
                && DST_BUF[8] == 6u8
                && DST_BUF[12] == 10u8
                && DST_BUF[16] == 11u8
                && DST_BUF[20] == 15u8;

            for i in 0u8..32u8 {
                DST_BUF[i] = 0u8;
            }
            copy_rect_2d_unroll(addr_of(DST_BUF), addr_of(SRC_BUF), 5u8, 3u8, 8u16);
            let ok1b = DST_BUF[0] == 1u8
                && DST_BUF[4] == 5u8
                && DST_BUF[5] == 0u8
                && DST_BUF[8] == 6u8
                && DST_BUF[12] == 10u8
                && DST_BUF[16] == 11u8
                && DST_BUF[20] == 15u8;

            for i in 0u8..32u8 {
                DST_BUF[i] = 0u8;
            }
            CMDS[0] = 0x13u8; // cnt = 3
            CMDS[1] = 0x20u8; // cnt = 0 (skip)
            CMDS[2] = 0x3Au8; // cnt = 10
            blit_runs(&mut DST_BUF, &SRC_BUF, &CMDS, 3u8);
            let ok2 = DST_BUF[0] == 1u8
                && DST_BUF[2] == 3u8
                && DST_BUF[3] == 4u8
                && DST_BUF[12] == 13u8
                && DST_BUF[13] == 0u8;

            if ok1 && ok1b && ok2 { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #885");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #885");
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "issue #885: stack depth must remain statically proven with __aun_ldi8_:\n{:?}",
        out.stack_analysis
    );
    let rect_asm = out
        .asm_listing
        .split("\ncopy_rect_2d:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        rect_asm.contains("    ldir") && !rect_asm.contains("__aun_ldi8_"),
        "issue #885: plain #[hot] dynamic-width copy_rect_2d without #[unroll] must keep compact ldir:\n{rect_asm}"
    );
    let rect_unroll_asm = out
        .asm_listing
        .split("\ncopy_rect_2d_unroll:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        rect_unroll_asm.contains("__aun_ldi8_2d_")
            && rect_unroll_asm.contains("jp (iy)")
            && !rect_unroll_asm.contains("    ldir"),
        "issue #885: #[unroll] 2D copy_rect_2d_unroll must hoist IY and lower inner ldir to 8x ldi slide:\n{rect_unroll_asm}"
    );
    let blit_asm = out
        .asm_listing
        .split("\nblit_runs:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        blit_asm.contains("    ldir") && !blit_asm.contains("__aun_ldi8_"),
        "issue #885: outer-loop 1..=15 blit_runs must keep ldir instead of 131T Duff's device:\n{blit_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 1, "issue #885: Z80 VM execution must return 1");
}

#[test]
fn issue887_rz_draw_vfx_entry_forward_hl_walk_without_push_pop() {
    let src = r#"
        struct VfxEntry {
            x: u8,
            y: u8,
            ptr: u16,
            flags: u8,
        }

        static mut DATA: [u8; 4] = [3u8, 4u8, 0x12u8, 0x34u8];
        static mut ENTRY: VfxEntry = VfxEntry { x: 10u8, y: 20u8, ptr: 0u16, flags: 0x25u8 };
        static mut OUT_SUM: u8 = 0u8;

        #[inline(never)]
        fn sink_blit(x: u8, y: u8, color: u8, w: u8, h: u8, data_ptr: u16) {
            let b0 = unsafe { mem_read_u8(data_ptr) };
            let b1 = unsafe { mem_read_u8(data_ptr +% 1u16) };
            OUT_SUM = x +% y +% color +% w +% h +% b0 +% b1;
        }

        #[inline(never)]
        pub fn rz_draw_vfx_entry(e: &VfxEntry) {
            let fl = e.flags;
            if (fl & 0x20u8) == 0u8 {
                return;
            }
            let ptr = e.ptr;
            let color = ((!fl) & 0x07u8) | 0x70u8;
            let w = unsafe { mem_read_u8(ptr) };
            let h = unsafe { mem_read_u8(ptr +% 1u16) };
            sink_blit(e.x, e.y, color, w, h, ptr +% 2u16);
        }

        pub fn main() -> u8 {
            ENTRY.ptr = addr_of(DATA);
            rz_draw_vfx_entry(&ENTRY);
            // 10 + 20 + 0x72(114) + 3 + 4 + 0x12(18) + 0x34(52) = 221
            if OUT_SUM == 221u8 { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #887");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #887");
    let fn_asm = out
        .asm_listing
        .split("\nrz_draw_vfx_entry:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !fn_asm.contains("inc hl\n    inc hl\n    push hl") && !fn_asm.contains("dec hl"),
        "issue #887: rz_draw_vfx_entry must walk forward with inc hl instead of push hl / dec hl / pop hl:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #887: Z80 VM execution must return 1");
}

#[test]
fn issue888_u16_shr_13_to_15_uses_rlca_and_mask() {
    let src = r#"
        #[inline(never)]
        pub fn top2(r: u16) -> u8 {
            ((r >> 14u16) as u8) +% 2u8
        }

        #[inline(never)]
        pub fn top3(r: u16) -> u8 {
            (r >> 13u16) as u8
        }

        #[inline(never)]
        pub fn top1(r: u16) -> u8 {
            (r >> 15u16) as u8
        }

        pub fn main() -> u8 {
            let ok1 = top2(0x0000u16) == 2u8
                && top2(0x4000u16) == 3u8
                && top2(0x8000u16) == 4u8
                && top2(0xFFFFu16) == 5u8;
            let ok2 = top3(0xA000u16) == 5u8 && top3(0xE000u16) == 7u8;
            let ok3 = top1(0x7FFFu16) == 0u8 && top1(0x8000u16) == 1u8;
            if ok1 && ok2 && ok3 { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #888");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #888");
    for (name, mask) in [
        ("top2", "and 0x03"),
        ("top3", "and 0x07"),
        ("top1", "and 0x01"),
    ] {
        let fn_asm = out
            .asm_listing
            .split(&format!("\n{name}:"))
            .nth(1)
            .unwrap_or("")
            .split("\n\n")
            .next()
            .unwrap_or("");
        assert!(
            fn_asm.contains("rlca") && fn_asm.contains(mask) && !fn_asm.contains("srl l"),
            "issue #888: {name} must lower u16 >> 13..=15 to rlca + {mask} without srl l:\n{fn_asm}"
        );
    }
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #888: Z80 VM execution must return 1");
}

#[test]
fn issue894_hot_fn_skips_all_size_mode_outlining() {
    let src = r#"
        static mut TBL: [u16; 8] = [10u16, 20u16, 30u16, 40u16, 50u16, 60u16, 70u16, 80u16];
        static mut ACC: u16 = 0u16;

        #[hot]
        #[inline(never)]
        pub fn hot_step(a: u8, b: u8, c: u8) -> u16 {
            let x = TBL[a & 7u8] +% TBL[b & 7u8] +% 0x1234u16;
            ACC = x;
            let y = TBL[b & 7u8] +% TBL[c & 7u8] +% 0x1234u16;
            ACC = ACC +% y;
            let z = TBL[c & 7u8] +% TBL[a & 7u8] +% 0x1234u16;
            ACC = ACC +% z;
            ACC
        }

        #[inline(never)]
        pub fn cold_step(a: u8, b: u8, c: u8) -> u16 {
            let x = TBL[a & 7u8] +% TBL[b & 7u8] +% 0x1234u16;
            ACC = x;
            let y = TBL[b & 7u8] +% TBL[c & 7u8] +% 0x1234u16;
            ACC = ACC +% y;
            let z = TBL[c & 7u8] +% TBL[a & 7u8] +% 0x1234u16;
            ACC = ACC +% z;
            ACC
        }

        pub fn main() -> u8 {
            let r1 = hot_step(1u8, 2u8, 3u8);
            let r2 = cold_step(1u8, 2u8, 3u8);
            if r1 == r2 && r1 != 0u16 { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #894");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #894");
    let hot_asm = out
        .asm_listing
        .split("\nhot_step:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !hot_asm.contains("__aun_out_") && !hot_asm.contains("jp "),
        "issue #894: #[hot] function must skip all size-mode outlining and tail-merging:\n{hot_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #894: Z80 VM execution must return 1");
}

#[test]
fn issue891_indexed_alu_fold_unblocks_stride_hoisting() {
    let src = r#"
        struct Orb {
            active: u8,
            x: u8,
            y: u8,
        }

        static mut ORBS: [Orb; 4] = [
            Orb { active: 1u8, x: 10u8, y: 20u8 },
            Orb { active: 1u8, x: 50u8, y: 60u8 },
            Orb { active: 1u8, x: 100u8, y: 120u8 },
            Orb { active: 1u8, x: 150u8, y: 180u8 },
        ];
        static mut BX: u8 = 52u8;
        static mut BY: u8 = 61u8;

        #[inline(never)]
        pub fn check_orbs() -> u8 {
            let mut hit: u8 = 0u8;
            for i in 0u8..4u8 {
                let dx = BX -% ORBS[i].x +% 6u8;
                if dx < 13u8 {
                    let dy = BY -% ORBS[i].y +% 5u8;
                    if dy < 11u8 {
                        hit = hit +% 1u8;
                    }
                }
            }
            hit
        }

        pub fn main() -> u8 {
            if check_orbs() == 1u8 { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #891");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #891");
    let fn_asm = out
        .asm_listing
        .split("\ncheck_orbs:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        (fn_asm.contains("sub (ix + 1)") || fn_asm.contains("sub (iy + 1)"))
            && !fn_asm.contains("sub d\n"),
        "issue #891: check_orbs must fold `ld d,(ix/iy+1); ld a,(BX); sub d` to `sub (ix/iy+1)`:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #891: Z80 VM execution must return 1");
}

#[test]
fn issue890_opn_write_keeps_args_in_regs_across_delay_cycles() {
    let src = r#"
        #[inline(never)]
        pub fn opn_write(reg: u8, val: u8) {
            for _i in 0u8..16u8 {
                if (unsafe { io_in(0x44u8) } & 0x80u8) == 0u8 {
                    break;
                }
            }
            unsafe { io_out(0x44u8, reg); }
            delay_cycles(17u16);
            unsafe { io_out(0x45u8, val); }
        }

        pub fn main() -> u8 {
            opn_write(0x28u8, 0x0Fu8);
            1u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #890");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #890");
    let fn_asm = out
        .asm_listing
        .split("\nopn_write:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !fn_asm.contains("__aun_ram")
            && fn_asm.contains("ld d, a")
            && fn_asm.contains("ld a, d")
            && fn_asm.contains("ld a, e"),
        "issue #890: opn_write must keep reg/val in D/E across delay_cycles(17) with zero RAM spills:\n{fn_asm}"
    );
}

#[test]
fn issue889_2byte_strided_volatile_ix_demotes_to_hl() {
    let src = r#"
        static mut GVRAM: [u8; 1024] = [0u8; 1024];

        #[inline(never)]
        pub fn clear_2x_rows(off: u16, rows: u8) {
            if rows == 0u8 {
                return;
            }
            let mut p = addr_of(GVRAM) +% off;
            unsafe {
                for _r in 0u8..rows {
                    mem_write_u8_volatile(p, 0xFFu8);
                    mem_write_u8_volatile(p +% 1u16, 0xFFu8);
                    p = p +% 80u16;
                }
            }
        }

        pub fn main() -> u8 {
            clear_2x_rows(10u16, 3u8);
            let ok = GVRAM[10] == 0xFFu8
                && GVRAM[11] == 0xFFu8
                && GVRAM[12] == 0u8
                && GVRAM[90] == 0xFFu8
                && GVRAM[91] == 0xFFu8
                && GVRAM[170] == 0xFFu8
                && GVRAM[171] == 0xFFu8
                && GVRAM[172] == 0u8;
            if ok { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #889");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #889");
    let fn_asm = out
        .asm_listing
        .split("\nclear_2x_rows:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        fn_asm.contains("ld (hl), 0xFF")
            && fn_asm.contains("add hl, de")
            && !fn_asm.contains("add ix, de"),
        "issue #889: 2-byte strided volatile IX clear loop must demote to HL with stride-1:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #889: Z80 VM execution must return 1");
}

#[test]
fn issue892_strided_ldi_recognizes_u8_indexed_static_array_src() {
    let src = r#"
        static mut S_FDD_SEC_BUF: [u8; 64] = [0u8; 64];
        static mut GVRAM_ALU: [u8; 512] = [0u8; 512];

        #[inline(never)]
        pub fn draw_bit_orb(gv_in: u16, src_in: u8, rows: u8) {
            if rows == 0u8 {
                return;
            }
            let mut gv = gv_in;
            let mut src_i = src_in;
            for _r in 0u8..rows {
                GVRAM_ALU[gv] = S_FDD_SEC_BUF[src_i];
                GVRAM_ALU[gv +% 1u16] = S_FDD_SEC_BUF[src_i +% 1u8];
                GVRAM_ALU[gv +% 2u16] = S_FDD_SEC_BUF[src_i +% 2u8];
                src_i = src_i +% 3u8;
                gv = gv +% 80u16;
            }
        }

        pub fn main() -> u8 {
            for i in 0u8..16u8 {
                S_FDD_SEC_BUF[i] = i +% 1u8;
            }
            draw_bit_orb(10u16, 3u8, 3u8);
            let ok = GVRAM_ALU[10] == 4u8
                && GVRAM_ALU[11] == 5u8
                && GVRAM_ALU[12] == 6u8
                && GVRAM_ALU[90] == 7u8
                && GVRAM_ALU[92] == 9u8
                && GVRAM_ALU[170] == 10u8
                && GVRAM_ALU[172] == 12u8;
            if ok { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #892");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #892");
    let fn_asm = out
        .asm_listing
        .split("\ndraw_bit_orb:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        fn_asm.contains("__aun_sldi_") && fn_asm.contains("ldi\n    ldi\n    ldi"),
        "issue #892: draw_bit_orb must lower GVRAM_ALU[gv+0..3] = S_FDD_SEC_BUF[src_u8+0..3] to strided LDI:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #892: Z80 VM execution must return 1");
}

#[test]
fn issue893_small_bits_and_struct_passed_by_register() {
    let src = r#"
        #[bits]
        struct StepFlags {
            is_fm: bool,
            is_se: bool,
            can_out: bool,
        }

        struct Ch {
            wait: u16,
            vol: u8,
        }

        static mut CH0: Ch = Ch { wait: 10u16, vol: 0u8 };

        #[inline(never)]
        fn step_channel(c: &mut Ch, hw_ch: u8, flags: StepFlags) -> u8 {
            let mut r: u8 = hw_ch;
            if flags.is_fm {
                r = r +% 0x10u8;
            }
            if flags.is_se {
                r = r +% 0x20u8;
            }
            if flags.can_out {
                c.vol = r;
            }
            r
        }

        pub fn main() -> u8 {
            let a = step_channel(
                &mut CH0,
                3u8,
                StepFlags { is_fm: true, is_se: false, can_out: true },
            );
            let b = step_channel(
                &mut CH0,
                5u8,
                StepFlags { is_fm: false, is_se: true, can_out: false },
            );
            if a == 0x13u8 && b == 0x25u8 && CH0.vol == 0x13u8 { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #893");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #893");
    let fn_asm = out
        .asm_listing
        .split("\nstep_channel:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !fn_asm.contains("ld h, b\n    ld l, c\n    ld a, (hl)"),
        "issue #893: 1-byte StepFlags must be passed by value in register instead of BC RAM pointer:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #893: Z80 VM execution must return 1");
}

#[test]
fn issue895_speed_u16_const_cmp_avoids_ix_reload_when_reused() {
    let src = r#"
        struct Ch {
            flags: u8,
            ptr: u16,
            wait: u16,
            acc: u8,
            pad: [u8; 37],
        }

        static mut S_CH: [Ch; 2] = [
            Ch { flags: 1u8, ptr: 0u16, wait: 5u16, acc: 10u8, pad: [0u8; 37] },
            Ch { flags: 1u8, ptr: 0u16, wait: 1u16, acc: 20u8, pad: [0u8; 37] },
        ];

        #[inline(never)]
        fn fetch(c: &mut Ch, a: u8) {
            c.wait = 9u16;
            c.acc = c.acc +% a;
        }

        #[inline(never)]
        pub fn step(c: &mut Ch, a: u8, can_out: bool) {
            if c.wait > 1u16 {
                c.wait = c.wait -% 1u16;
                if can_out {
                    c.acc = c.acc +% a;
                }
                return;
            }
            fetch(c, a);
        }

        pub fn main() -> u8 {
            step(&mut S_CH[0], 3u8, true);
            step(&mut S_CH[1], 4u8, false);
            if S_CH[0].wait == 4u16
                && S_CH[0].acc == 13u8
                && S_CH[1].wait == 9u16
                && S_CH[1].acc == 24u8
            {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #895");
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #895");
    let fn_asm = out
        .asm_listing
        .split("\nstep:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    // Must not split into `(ix + 4)` high-byte compare followed by reloading `(ix + 3)/(ix + 4)` in successor.
    assert!(
        !(fn_asm.contains("ld a, (ix + 4)") && fn_asm.contains("ld l, (ix + 3)")),
        "issue #895: speed-mode split u16 compare must not reload (ix+3)/(ix+4) in successor:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #895: Z80 VM execution must return 1");
}

#[test]
fn issue896_hot_unswitch_preserves_osr_and_djnz() {
    let src = r#"
        struct Ch {
            flags: u8,
            ptr: u16,
            wait: u16,
            acc: u8,
            pad: [u8; 37],
        }

        static mut S_CH: [Ch; 8] = [
            Ch { flags: 0u8, ptr: 0u16, wait: 0u16, acc: 0u8, pad: [0u8; 37] },
            Ch { flags: 0u8, ptr: 0u16, wait: 0u16, acc: 0u8, pad: [0u8; 37] },
            Ch { flags: 0u8, ptr: 0u16, wait: 0u16, acc: 0u8, pad: [0u8; 37] },
            Ch { flags: 1u8, ptr: 0u16, wait: 5u16, acc: 10u8, pad: [0u8; 37] },
            Ch { flags: 0u8, ptr: 0u16, wait: 5u16, acc: 20u8, pad: [0u8; 37] },
            Ch { flags: 1u8, ptr: 0u16, wait: 1u16, acc: 30u8, pad: [0u8; 37] },
            Ch { flags: 0u8, ptr: 0u16, wait: 0u16, acc: 0u8, pad: [0u8; 37] },
            Ch { flags: 0u8, ptr: 0u16, wait: 0u16, acc: 0u8, pad: [0u8; 37] },
        ];
        static mut S_CHECK: bool = false;

        #[inline(never)]
        fn owned(i: u8) -> bool {
            (i & 1u8) == 0u8
        }

        #[inline(never)]
        fn fetch(c: &mut Ch, a: u8) {
            c.wait = 9u16;
            c.acc = c.acc +% a;
        }

        #[inline(never)]
        fn step(c: &mut Ch, a: u8, can_out: bool) {
            if c.wait > 1u16 {
                c.wait = c.wait -% 1u16;
                if can_out {
                    c.acc = c.acc +% a;
                }
                return;
            }
            fetch(c, a);
        }

        #[hot]
        #[inline(never)]
        pub fn tick() {
            let check: bool = S_CHECK;
            for i in 0u8..3u8 {
                let idx: u8 = 3u8 +% i;
                if S_CH[idx].flags != 0u8 {
                    let can_out: bool = !check || owned(i);
                    step(&mut S_CH[idx], i, can_out);
                }
            }
        }

        pub fn main() -> u8 {
            tick();
            if S_CH[3].wait == 4u16 && S_CH[3].acc == 10u8 && S_CH[5].wait == 9u16 && S_CH[5].acc == 32u8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #896");
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #896");
    let fn_asm = out
        .asm_listing
        .split("\ntick:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !fn_asm.contains("__aun_mul_") && fn_asm.contains("djnz "),
        "issue #896: #[hot] tick must not lose strided pointer + djnz or call __aun_mul_ after loop unswitching:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #896: Z80 VM execution must return 1");
}
