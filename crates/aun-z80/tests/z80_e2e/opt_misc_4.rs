use super::*;

fn fn_span_bytes(out: &aun_z80::LinkOutput, name: &str) -> u16 {
    let start = out.symbols[name];
    let next = out
        .symbols
        .values()
        .copied()
        .filter(|&a| a > start)
        .min()
        .unwrap_or(out.code_origin + out.resident_bin.len() as u16);
    next - start
}

#[test]
fn z80_e2e_issue761_mixed_sign_right_shift_fusion_on_truncation() {
    let src = r#"
        static mut OUT: [u8; 8] @ 0xC000;
        static mut OUT16: [u16; 2] @ 0xC010;

        #[inline(never)]
        pub fn split(y: i16) -> u8 {
            (((y >> 6i16) as u16) >> 1u16) as u8
        }

        #[inline(never)]
        pub fn fused(y: i16) -> u8 {
            (y >> 7i16) as u8
        }

        // Fill bit IS observable here (6 + 3 + 8 = 17 > 16): must NOT fuse to signed `>> 9`.
        #[inline(never)]
        pub fn observable_fill(y: i16) -> u8 {
            (((y >> 6i16) as u16) >> 3u16) as u8
        }

        // Wider u16 result observes the unsigned zero-fill bit 15: must NOT fuse to `>> 7i16`.
        #[inline(never)]
        pub fn wide_u16(y: i16) -> u16 {
            ((y >> 6i16) as u16) >> 1u16
        }

        pub fn main() {
            OUT[0] = split(-128i16);
            OUT[1] = fused(-128i16);
            OUT[2] = split(0x7F80i16);
            OUT[3] = fused(0x7F80i16);
            OUT[4] = split(-32767i16 -% 1i16);
            OUT[5] = fused(-32767i16 -% 1i16);
            OUT[6] = observable_fill(-1i16);
            OUT[7] = observable_fill(0x7FFFi16);
            OUT16[0] = wide_u16(-1i16);
            OUT16[1] = wide_u16(0x7F80i16);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #761");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC100,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #761");

    let split_bytes = fn_span_bytes(&out, "split");
    let fused_bytes = fn_span_bytes(&out, "fused");
    assert_eq!(
        split_bytes, fused_bytes,
        "issue #761: split ({split_bytes}B) must match fused ({fused_bytes}B):\n{}",
        out.asm_listing
    );
    assert!(
        split_bytes <= 4,
        "issue #761: expected split <= 4B (got {split_bytes}B):\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);

    for (idx, y) in [(0usize, -128i16), (2, 0x7F80i16), (4, i16::MIN)] {
        let exp = (((y >> 6) as u16) >> 1) as u8;
        assert_eq!(cpu.ram[0xC000 + idx], exp, "split({y}) mismatch");
        assert_eq!(cpu.ram[0xC000 + idx + 1], exp, "fused({y}) mismatch");
    }
    assert_eq!(cpu.ram[0xC006], ((((-1i16) >> 6) as u16) >> 3) as u8);
    assert_eq!(cpu.ram[0xC007], (((0x7FFFi16 >> 6) as u16) >> 3) as u8);
    let w0 = u16::from_le_bytes([cpu.ram[0xC010], cpu.ram[0xC011]]);
    let w1 = u16::from_le_bytes([cpu.ram[0xC012], cpu.ram[0xC013]]);
    assert_eq!(w0, (((-1i16) >> 6) as u16) >> 1);
    assert_eq!(w1, ((0x7F80i16 >> 6) as u16) >> 1);
}

#[test]
fn z80_e2e_issue762_widened_u8_floor_average_uses_carry() {
    let src = r#"
        static mut OUT: [u8; 6] @ 0xC000;

        #[inline(never)]
        pub fn mean(a: u8, b: u8) -> u8 {
            (((a as u16) +% (b as u16)) >> 1u16) as u8
        }

        pub fn main() {
            OUT[0] = mean(255u8, 255u8);
            OUT[1] = mean(0u8, 1u8);
            OUT[2] = mean(255u8, 0u8);
            OUT[3] = mean(128u8, 128u8);
            OUT[4] = mean(100u8, 200u8);
            OUT[5] = mean(0u8, 0u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #762");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC100,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #762");

    let mean_bytes = fn_span_bytes(&out, "mean");
    assert!(
        mean_bytes <= 4,
        "issue #762: expected mean(a, b) <= 4B (`add a, e; rra; ret` = 3B, got {mean_bytes}B):\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);

    assert_eq!(cpu.ram[0xC000], 255);
    assert_eq!(cpu.ram[0xC001], 0);
    assert_eq!(cpu.ram[0xC002], 127);
    assert_eq!(cpu.ram[0xC003], 128);
    assert_eq!(cpu.ram[0xC004], 150);
    assert_eq!(cpu.ram[0xC005], 0);
}

#[test]
fn z80_e2e_issue763_saturating_i16_to_u16_avoids_32bit_cmp() {
    let src = r#"
        static mut OUT16: [u16; 6] @ 0xC000;

        #[inline(never)]
        pub fn sat(y: i16) -> u16 {
            (y >> 6i16) as| u16
        }

        #[inline(never)]
        pub fn guarded(y: i16) -> u16 {
            if y < 0i16 { 0u16 } else { (y >> 6i16) as u16 }
        }

        pub fn main() {
            OUT16[0] = sat(-1i16);
            OUT16[1] = guarded(-1i16);
            OUT16[2] = sat(-32767i16 -% 1i16);
            OUT16[3] = guarded(-32767i16 -% 1i16);
            OUT16[4] = sat(32767i16);
            OUT16[5] = guarded(32767i16);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #763");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC100,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #763");

    let sat_bytes = fn_span_bytes(&out, "sat");
    let guarded_bytes = fn_span_bytes(&out, "guarded");
    assert!(
        sat_bytes <= guarded_bytes + 4,
        "issue #763: sat ({sat_bytes}B) should match guarded ({guarded_bytes}B, previously 52B):\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);

    let r16 = |i: usize| u16::from_le_bytes([cpu.ram[0xC000 + i * 2], cpu.ram[0xC000 + i * 2 + 1]]);
    assert_eq!(r16(0), 0);
    assert_eq!(r16(1), 0);
    assert_eq!(r16(2), 0);
    assert_eq!(r16(3), 0);
    assert_eq!(r16(4), (32767i16 >> 6) as u16);
    assert_eq!(r16(5), (32767i16 >> 6) as u16);
}

#[test]
fn z80_e2e_issue764_fold_unsigned_abs_diff_bound_test() {
    let src = r#"
        static mut OUT: [u8; 8] @ 0xC000;

        #[inline(never)]
        pub fn near(x: u8) -> bool {
            (if x >= 138u8 { x -% 138u8 } else { 138u8 -% x }) <= 24u8
        }

        #[inline(never)]
        pub fn interval(x: u8) -> bool {
            (x -% 114u8) <= 48u8
        }

        // Crosses 0 (10 - 20 < 0): must NOT naively fold to modular interval.
        #[inline(never)]
        pub fn near_lo_wrap(x: u8) -> bool {
            (if x >= 10u8 { x -% 10u8 } else { 10u8 -% x }) <= 20u8
        }

        // Crosses 255 (250 + 10 > 255): must NOT naively fold to modular interval.
        #[inline(never)]
        pub fn near_hi_wrap(x: u8) -> bool {
            (if x >= 250u8 { x -% 250u8 } else { 250u8 -% x }) <= 10u8
        }

        pub fn main() {
            OUT[0] = near(113u8) as u8;
            OUT[1] = near(114u8) as u8;
            OUT[2] = near(162u8) as u8;
            OUT[3] = near(163u8) as u8;
            OUT[4] = near_lo_wrap(0u8) as u8;
            OUT[5] = near_lo_wrap(255u8) as u8;
            OUT[6] = near_hi_wrap(255u8) as u8;
            OUT[7] = near_hi_wrap(0u8) as u8;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #764");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC100,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #764");

    let near_bytes = fn_span_bytes(&out, "near");
    let interval_bytes = fn_span_bytes(&out, "interval");
    assert_eq!(
        near_bytes, interval_bytes,
        "issue #764: near ({near_bytes}B) must match interval ({interval_bytes}B, previously 18B):\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);

    assert_eq!(cpu.ram[0xC000], 0); // 113 < 114
    assert_eq!(cpu.ram[0xC001], 1); // 114 in [114, 162]
    assert_eq!(cpu.ram[0xC002], 1); // 162 in [114, 162]
    assert_eq!(cpu.ram[0xC003], 0); // 163 > 162
    assert_eq!(cpu.ram[0xC004], 1); // |0 - 10| = 10 <= 20
    assert_eq!(cpu.ram[0xC005], 0); // |255 - 10| = 245 > 20 (must NOT wrap!)
    assert_eq!(cpu.ram[0xC006], 1); // |255 - 250| = 5 <= 10
    assert_eq!(cpu.ram[0xC007], 0); // |0 - 250| = 250 > 10 (must NOT wrap!)
}

#[test]
fn z80_e2e_issue765_prunes_unreachable_patchable_hsm_methods() {
    let make_src = |debug_flag: bool| {
        format!(
            r#"
        const DEBUG: bool = {debug_flag};
        static mut OUT: [u8; 4] @ 0xC000;

        #[dispatch(patchable)]
        #[strict_transitions]
        machine Game {{
            state S1;
            state S2;
            transitions {{
                S1 -> S2;
                S2 -> S1;
            }}
            on S1 {{
                fn tick(&mut self) -> u8 {{ 10u8 }}
                fn debug_draw(&mut self) -> u8 {{ 91u8 }}
                fn flip(&mut self) {{ transit S2; }}
            }}
            on S2 {{
                fn tick(&mut self) -> u8 {{ 20u8 }}
                fn debug_draw(&mut self) -> u8 {{ 92u8 }}
                fn flip(&mut self) {{ transit S1; }}
            }}
            initial S1;
        }}

        static mut G: Game = Game::new();

        pub fn main() {{
            OUT[0] = G.tick();
            if DEBUG {{
                OUT[1] = G.debug_draw();
            }}
            G.flip();
            OUT[2] = G.tick();
            if DEBUG {{
                OUT[3] = G.debug_draw();
            }}
        }}
    "#
        )
    };

    // 1. DEBUG = false: `debug_draw` dispatch stub and both state implementations must be pruned!
    let prog_off = aun_front::compile_str(0, &make_src(false)).expect("front #765 off");
    let out_off = aun_z80::compile_z80_with_options(
        &prog_off,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC100,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #765 off");
    assert!(
        !out_off.asm_listing.contains("debug_draw"),
        "issue #765: unreachable patchable method `debug_draw` must be pruned when DEBUG=false:\n{}",
        out_off.asm_listing
    );
    assert!(
        out_off.asm_listing.contains("Game_disp_tick"),
        "issue #765: live method `tick` must remain:\n{}",
        out_off.asm_listing
    );

    // 2. DEBUG = true: `debug_draw` dispatch works across S1 -> S2 on Z80 VM!
    let prog_on = aun_front::compile_str(0, &make_src(true)).expect("front #765 on");
    let out_on = aun_z80::compile_z80_with_options(
        &prog_on,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC100,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #765 on");
    assert!(
        out_on.asm_listing.contains("Game_disp_debug_draw"),
        "issue #765: `debug_draw` must be present when DEBUG=true:\n{}",
        out_on.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out_on.code_origin as usize..out_on.code_origin as usize + out_on.resident_bin.len()]
        .copy_from_slice(&out_on.resident_bin);
    cpu.call(&mut hal, out_on.symbols["__aun_start"], 0, 200_000);
    assert_eq!(cpu.ram[0xC000], 10);
    assert_eq!(cpu.ram[0xC001], 91);
    assert_eq!(cpu.ram[0xC002], 20);
    assert_eq!(cpu.ram[0xC003], 92);
}

#[test]
fn issue785_col_rle_cursor_regs_exhaustive_enum_and_self_copy() {
    let src = r#"
enum Plane : u8 { Blue = 0, Red = 1, Green = 2 }
enum ColRleOp : u8 { Literal = 0, Repeat = 1, Checker = 2, PrevColumn = 3 }

struct GvramRleRectOp {
    top: u16,
    w_cols: u16,
    h_lines: u8,
}

struct ColCursor {
    plane: Plane,
    dst: u16,
    y: u8,
    h: u8,
}

static mut STREAM: [u8; 32] = [0u8; 32];
static mut STREAM_POS: u8 = 0u8;
static mut OUT: [u8; 64] = [0u8; 64];
static mut OUT_POS: u8 = 0u8;

#[inline(never)]
fn stream_get() -> u8 {
    let p: u8 = STREAM_POS;
    STREAM_POS = p +% 1u8;
    STREAM[p]
}

#[inline(never)]
fn gvram_put_column(plane: Plane, dst: u16, col: &[u8; 200], h: u8) {
    let p: u8 = OUT_POS;
    OUT[p] = (plane as u8) +% (dst as u8);
    let mut i: u8 = 0u8;
    while i < h {
        OUT[p +% 1u8 +% i] = col[i];
        i = i +% 1u8;
    }
    OUT_POS = p +% 1u8 +% h;
}

#[inline]
fn col_put(cur: &mut ColCursor, column: &mut [u8; 200], v: u8) {
    column[cur.y] = v;
    cur.y = cur.y +% 1u8;
    if cur.y == cur.h {
        gvram_put_column(cur.plane, cur.dst, column, cur.h);
        cur.dst = cur.dst +% 1u16;
        cur.y = 0u8;
    }
}

#[inline(never)]
fn gvram_load_rle_rect(op: &GvramRleRectOp) {
    let mut column: [u8; 200] = [0u8; 200];
    let top: u16 = op.top;
    let end: u16 = top +% op.w_cols;
    for plane in 0u8..3u8 {
        let mut cur: ColCursor = ColCursor {
            plane: plane as! Plane,
            dst: top,
            y: 0u8,
            h: op.h_lines,
        };
        while cur.dst != end {
            let token: u8 = stream_get();
            let n: u8 = token & 0x3Fu8;
            match (token >> 6u8) as ColRleOp {
                ColRleOp::Literal => {
                    for _i in 0u8..=n {
                        col_put(&mut cur, &mut column, stream_get());
                    }
                }
                ColRleOp::Repeat => {
                    let v: u8 = stream_get();
                    for _i in 0u8..(n +% 3u8) {
                        col_put(&mut cur, &mut column, v);
                    }
                }
                ColRleOp::Checker => {
                    let v0: u8 = stream_get();
                    let v1: u8 = stream_get();
                    for _i in 0u8..(n +% 2u8) {
                        col_put(&mut cur, &mut column, v0);
                        col_put(&mut cur, &mut column, v1);
                    }
                }
                ColRleOp::PrevColumn => {
                    for _i in 0u8..(n +% 3u8) {
                        let v: u8 = column[cur.y];
                        col_put(&mut cur, &mut column, v);
                    }
                }
            }
        }
    }
}

pub fn main() {
    // 3 planes, w_cols=2, h_lines=4 => 8 bytes per plane
    // Plane 0: Repeat(1 => 4 bytes) 0xAA, PrevColumn(1 => 4 bytes)
    // Plane 1: Literal(3 => 4 bytes) 1,2,3,4, Checker(0 => 2 pairs = 4 bytes) 0x55, 0xCC
    // Plane 2: Repeat(5 => 8 bytes) 0x77
    STREAM[0] = (1u8 << 6u8) | 1u8;
    STREAM[1] = 0xAAu8;
    STREAM[2] = (3u8 << 6u8) | 1u8;
    STREAM[3] = (0u8 << 6u8) | 3u8;
    STREAM[4] = 1u8;
    STREAM[5] = 2u8;
    STREAM[6] = 3u8;
    STREAM[7] = 4u8;
    STREAM[8] = (2u8 << 6u8) | 0u8;
    STREAM[9] = 0x55u8;
    STREAM[10] = 0xCCu8;
    STREAM[11] = (1u8 << 6u8) | 5u8;
    STREAM[12] = 0x77u8;
    let op: GvramRleRectOp = GvramRleRectOp { top: 0x10u16, w_cols: 2u16, h_lines: 4u8 };
    gvram_load_rle_rect(&op);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #785");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xBE00,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #785");
    // 1. Exhaustive enum cast `(token >> 6u8) as ColRleOp` must not emit `cp 0x03` or `__aun_panic`.
    assert!(
        !out.asm_listing.contains("__aun_panic") && !out.asm_listing.contains("cp 0x03\n    jr z"),
        "issue #785: exhaustive 2-bit enum cast must drop unreachable panic arm:\n{}",
        out.asm_listing
    );
    // 2. Self-copy `let v = column[cur.y]; column[cur.y] = v;` must not emit `ld a, (hl); ld (hl), a`.
    assert!(
        !out.asm_listing.contains("ld a, (hl)\n    ld (hl), a"),
        "issue #785: non-volatile self-copy must be eliminated:\n{}",
        out.asm_listing
    );
    // 3. Inlined cursor fields (`cur.y` -> e, `cur.h` -> c), invariant `v` -> d, and `&column[cur.y]` -> hl
    //    must stay in registers on the hot path of Repeat / Checker / PrevColumn.
    assert!(
        out.asm_listing
            .contains("ld (hl), d\n    inc hl\n    inc e\n    ld a, e\n    cp c"),
        "issue #785: Repeat/Checker hot path must keep cursor in hl/e/c and v in d:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing
            .contains(":\n    inc e\n    ld a, e\n    cp c"),
        "issue #785: PrevColumn hot path must keep cur.y/cur.h in e/c:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let out_addr = out.symbols["OUT"] as usize;
    let expected: [u8; 30] = [
        // Plane 0 col 0 (dst 0x10) & col 1 (dst 0x11)
        0x10, 0xAA, 0xAA, 0xAA, 0xAA, 0x11, 0xAA, 0xAA, 0xAA, 0xAA,
        // Plane 1 col 0 (dst 0x10) & col 1 (dst 0x11)
        0x11, 1, 2, 3, 4, 0x12, 0x55, 0xCC, 0x55, 0xCC,
        // Plane 2 col 0 (dst 0x10) & col 1 (dst 0x11)
        0x12, 0x77, 0x77, 0x77, 0x77, 0x13, 0x77, 0x77, 0x77, 0x77,
    ];
    assert_eq!(&cpu.ram[out_addr..out_addr + 30], &expected);
}

#[test]
fn issue786_r2p_put_line_swap_true_carry_rotate_and_hl_cursor() {
    let src = r#"
static mut OUT_B: [u8; 4] = [0u8; 4];
static mut OUT_R: [u8; 4] = [0u8; 4];
static mut OUT_G: [u8; 4] = [0u8; 4];

#[inline(never)]
fn gvram_put_row(plane: u8, _dst: u16, row: &[u8], cols: u8) {
    for i in 0u8..cols {
        if plane == 0u8 {
            OUT_B[i] = row[i];
        } else if plane == 1u8 {
            OUT_R[i] = row[i];
        } else {
            OUT_G[i] = row[i];
        }
    }
}

#[inline]
fn r2p_swap_pixels(t: u8) -> u8 {
    ((t & 0x2Au8) >> 1u8) | ((t & 0x15u8) << 1u8)
}

#[inline(never)]
#[specialize(swap)]
fn r2p_put_line(dst: u16, line: &[u8; 176], rows: &mut [u8; 132], cols: u8, swap: bool) {
    let mut k: u8 = 0u8;
    for c in 0u8..cols {
        let mut b: u8 = 0u8;
        let mut r: u8 = 0u8;
        let mut gr: u8 = 0u8;
        for _q in 0u8..4u8 {
            let t: u8 = if swap { r2p_swap_pixels(line[k]) } else { line[k] };
            b = (b << 2u8) | (t >> 4u8);
            r = (r << 2u8) | ((t >> 2u8) & 0x03u8);
            gr = (gr << 2u8) | (t & 0x03u8);
            k = k +% 1u8;
        }
        rows[c] = b;
        rows[c +% 44u8] = r;
        rows[c +% 88u8] = gr;
    }
    gvram_put_row(0u8, dst, &rows[0u8..44u8], cols);
    gvram_put_row(1u8, dst, &rows[44u8..88u8], cols);
    gvram_put_row(2u8, dst, &rows[88u8..132u8], cols);
}

pub fn main() {
    let mut line: [u8; 176] = [0u8; 176];
    let mut rows: [u8; 132] = [0u8; 132];
    // Include values with high bits (0xC0) set to verify swap clears them bit-exactly.
    line[0] = 0xE7u8; // low 6 bits = 0x27 (b=10, r=01, g=11) -> swapped (b=01, r=10, g=11)
    line[1] = 0x9Cu8; // low 6 bits = 0x1C (b=01, r=11, g=00) -> swapped (b=10, r=11, g=00)
    line[2] = 0x72u8; // low 6 bits = 0x32 (b=11, r=00, g=10) -> swapped (b=11, r=00, g=01)
    line[3] = 0x09u8; // low 6 bits = 0x09 (b=00, r=10, g=01) -> swapped (b=00, r=01, g=10)
    line[4] = 0x2Au8; // swapped = 0x15 (b=01, r=01, g=01)
    line[5] = 0x15u8; // swapped = 0x2A (b=10, r=10, g=10)
    line[6] = 0x3Fu8; // swapped = 0x3F (b=11, r=11, g=11)
    line[7] = 0xC0u8; // swapped = 0x00 (b=00, r=00, g=00)
    r2p_put_line(0u16, &line, &mut rows, 2u8, true);
    r2p_put_line(0u16, &line, &mut rows, 1u8, false);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #786");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #786");
    assert!(
        out.asm_listing.contains(
            "ld a, (hl)\n    inc hl\n    rrca\n    rl e\n    rrca\n    rl e\n    rrca\n    rl d\n    rrca\n    rl d\n    rrca\n    rl c\n    rrca\n    rl c"
        ),
        "issue #786: swap=true copy must use 98T hl-cursor rrca/rl deinterleave:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("and 0x2A") && !out.asm_listing.contains("and 0x15"),
        "issue #786: swap=true copy must not emit old mask/shift swap:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing
            .contains("r2p_put_line__spec_0_bb2:\n    ld c, 0x00\n    ld a, (")
            && !out
                .asm_listing
                .contains("r2p_put_line__spec_1_bb2:\n    ld c, 0x00\n    ld a, ("),
        "issue #786: outer column loop must keep hl cursor instead of rebuilding line + k:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    // Col 0 (overwritten by swap=false): tokens 0xE7, 0x9C, 0x72, 0x09 (unmasked b = (b<<2)|(t>>4))
    // b: 0x0E -> 0x39 -> 0xE7 -> 0x9C (wait: let's compute exact: b0=0x0E, b1=(0x38|0x09)=0x39, b2=(0xE4|0x07)=0xE7, b3=(0x9C|0x00)=0x9C)
    assert_eq!(cpu.ram[out.symbols["OUT_B"] as usize], 0x9C);
    assert_eq!(cpu.ram[out.symbols["OUT_R"] as usize], 0x72);
    assert_eq!(cpu.ram[out.symbols["OUT_G"] as usize], 0xC9);
    // Col 1 (from swap=true): tokens 0x2A, 0x15, 0x3F, 0xC0 -> swapped 0x15, 0x2A, 0x3F, 0x00
    // b = 01_10_11_00 = 0x6C, r = 01_10_11_00 = 0x6C, g = 01_10_11_00 = 0x6C
    assert_eq!(cpu.ram[out.symbols["OUT_B"] as usize + 1], 0x6C);
    assert_eq!(cpu.ram[out.symbols["OUT_R"] as usize + 1], 0x6C);
    assert_eq!(cpu.ram[out.symbols["OUT_G"] as usize + 1], 0x6C);
}

#[test]
fn issue787_vshift_runtime_stride_ldi_run_keeps_stride_and_cursors_in_regs() {
    let src = r#"
static mut BUF: [u8; 512] = [0u8; 512];

#[inline(never)]
pub fn vshift(d0: u16, w: u8 in 1..=8, h: u8, dir: i8) {
    let mut d: u16 = d0;
    let stride: u16 = if dir < 0i8 { 80u16 } else { 0u16 -% 80u16 };
    for _r in 1u8..h {
        let s: u16 = d +% stride;
        for i in 0u8..w {
            BUF[d +% (i as u16)] = BUF[s +% (i as u16)];
        }
        d = s;
    }
    for i in 0u8..w {
        BUF[d +% (i as u16)] = 0xFFu8;
    }
}

pub fn main() {
    // Fill 3 rows at 0, 80, 160 with distinct patterns (w=4)
    for i in 0u8..4u8 {
        BUF[i as u16] = 0x10u8 +% i;
        BUF[80u16 +% (i as u16)] = 0x20u8 +% i;
        BUF[160u16 +% (i as u16)] = 0x30u8 +% i;
    }
    // Shift up (dir = -1 -> stride = +80): row 0 <- row 1, row 1 <- row 2, row 2 <- 0xFF
    vshift(0u16, 4u8, 3u8, -1i8);
    // Shift down (dir = 1 -> stride = -80) on rows 3..5: row 5 <- row 4, row 4 <- row 3, row 3 <- 0xFF
    for i in 0u8..3u8 {
        BUF[240u16 +% (i as u16)] = 0x40u8 +% i;
        BUF[320u16 +% (i as u16)] = 0x50u8 +% i;
        BUF[400u16 +% (i as u16)] = 0x60u8 +% i;
    }
    vshift(400u16, 3u8, 3u8, 1i8);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #787");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #787");
    let vshift_asm = out
        .asm_listing
        .split("\nmain:")
        .next()
        .unwrap_or(&out.asm_listing);
    assert!(
        vshift_asm.contains("add hl, bc\n    ex de, hl\n    add hl, bc\n    ex de, hl"),
        "issue #787: bounded ldi-run row loop must advance cursors in registers via bc = stride - w:\n{vshift_asm}"
    );
    assert!(
        !vshift_asm.contains("push hl") && !vshift_asm.contains("pop hl"),
        "issue #787: bounded ldi-run row loop must not push/pop cursors:\n{vshift_asm}"
    );
    assert!(
        !vshift_asm.contains("or a\n    jr z") && !vshift_asm.contains("add a, 0xFF"),
        "issue #787: final clear loop with w: u8 in 1..=8 must not keep a zero-trip guard:\n{vshift_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let buf = out.symbols["BUF"] as usize;
    assert_eq!(&cpu.ram[buf..buf + 4], &[0x20, 0x21, 0x22, 0x23]);
    assert_eq!(&cpu.ram[buf + 80..buf + 84], &[0x30, 0x31, 0x32, 0x33]);
    assert_eq!(&cpu.ram[buf + 160..buf + 164], &[0xFF, 0xFF, 0xFF, 0xFF]);
    assert_eq!(&cpu.ram[buf + 240..buf + 243], &[0xFF, 0xFF, 0xFF]);
    assert_eq!(&cpu.ram[buf + 320..buf + 323], &[0x40, 0x41, 0x42]);
    assert_eq!(&cpu.ram[buf + 400..buf + 403], &[0x50, 0x51, 0x52]);
}

#[test]
fn issue790_tail_jp_runtime_helper_clobber_summary_preserves_caller_pen() {
    let src = r#"
type q8_8 = fixed<i16, 8>;

#[inline(never)]
#[fixed_rounding(trunc)]
fn fmul(a: i16, b: i16) -> i16 {
    (q8_8::from_raw(a) *% q8_8::from_raw(b)).raw()
}

static mut NX: i16 = 0i16;
static mut NY: i16 = 0i16;
static mut X: i16 = 0i16;
static mut Y: i16 = 0i16;

#[inline(never)]
fn push(pen: i16) {
    X = X +% fmul(pen, NX);
    Y = Y +% fmul(pen, NY);
}

pub fn main() {
    NX = 0x0080i16;
    NY = 0x00C0i16;
    push(0x0140i16);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #790");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #790");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let x_addr = out.symbols["X"] as usize;
    let y_addr = out.symbols["Y"] as usize;
    let x = i16::from_le_bytes([cpu.ram[x_addr], cpu.ram[x_addr + 1]]);
    let y = i16::from_le_bytes([cpu.ram[y_addr], cpu.ram[y_addr + 1]]);
    // 0x0140 * 0x0080 >> 8 = 0x00A0; 0x0140 * 0x00C0 >> 8 = 0x00F0
    assert_eq!(x, 0x00A0, "X mismatch:\n{}", out.asm_listing);
    assert_eq!(
        y, 0x00F0,
        "Y mismatch (BC clobbered across tail-jp mulfix!):\n{}",
        out.asm_listing
    );
}

#[test]
fn issue791_fuse_two_sided_16bit_range_tests() {
    let src = r#"
static mut Y: i16 = 0i16;
static mut W: u16 = 0u16;
static mut OUT: [u8; 8] = [0u8; 8];

#[inline(never)]
fn in_i16_pos() -> u8 {
    if Y >= 21500i16 && Y <= 25200i16 { 1u8 } else { 0u8 }
}

#[inline(never)]
fn in_i16_neg(x: i16) -> u8 {
    if x >= -100i16 && x < 200i16 { 1u8 } else { 0u8 }
}

#[inline(never)]
fn out_i16_or(x: i16) -> u8 {
    if x < 1000i16 || x > 2000i16 { 1u8 } else { 0u8 }
}

#[inline(never)]
fn in_u16() -> u8 {
    if W >= 100u16 && W <= 500u16 { 1u8 } else { 0u8 }
}

pub fn main() {
    Y = 21499i16; OUT[0] = in_i16_pos();
    Y = 21500i16; OUT[1] = in_i16_pos();
    Y = 25200i16; OUT[2] = in_i16_pos();
    Y = -32767i16 -% 1i16; OUT[3] = in_i16_pos();
    OUT[4] = (in_i16_neg(-101i16) << 3u8) | (in_i16_neg(-100i16) << 2u8) | (in_i16_neg(199i16) << 1u8) | in_i16_neg(200i16);
    OUT[5] = (out_i16_or(999i16) << 2u8) | (out_i16_or(1000i16) << 1u8) | out_i16_or(2001i16);
    W = 99u16; OUT[6] = in_u16();
    W = 500u16; OUT[7] = in_u16();
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #791");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #791");
    assert!(
        !out.asm_listing.contains("__aun_cmp_s16") && !out.asm_listing.contains("jp pe,"),
        "issue #791: two-sided 16-bit range tests must fuse into unsigned subtract+compare (no signed overflow cmp):\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let out_addr = out.symbols["OUT"] as usize;
    assert_eq!(
        &cpu.ram[out_addr..out_addr + 8],
        &[0, 1, 1, 0, 0b0110, 0b101, 0, 1]
    );
}

#[test]
fn issue792_second_struct_ptr_promoted_to_iy_at_def_and_reuses_reloads() {
    let src = r#"
struct Body { x: i16, y: i16, vx: i16, vy: i16 }
struct Def { x: i16, y: i16, r: i16, k: i16 }

static mut BODIES: [Body; 2] = [Body { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16 }; 2];
const DEFS: [Def; 4] = [
    Def { x: 10i16, y: 20i16, r: 5i16, k: 3i16 },
    Def { x: 30i16, y: 40i16, r: 6i16, k: 4i16 },
    Def { x: 50i16, y: 60i16, r: 7i16, k: 5i16 },
    Def { x: 70i16, y: 80i16, r: 8i16, k: 6i16 },
];
static mut SEL: u8 = 0u8;

#[inline(never)]
fn hit(b: &mut Body, idx: u8) -> bool {
    let d: &Def = &DEFS[idx & 3u8];
    let dx: i16 = b.x -% d.x;
    let dy: i16 = b.y -% d.y;
    if dx +% dy > d.r {
        return false;
    }
    b.vx = b.vx +% d.k;
    b.vy = b.vy -% d.k;
    b.x = d.x +% d.r;
    true
}

pub fn main() {
    BODIES[0u8].x = 12i16;
    BODIES[0u8].y = 21i16;
    BODIES[0u8].vx = 100i16;
    BODIES[0u8].vy = 200i16;
    let i: u8 = SEL;
    let _ = hit(&mut BODIES[1u8], i);
    if hit(&mut BODIES[0u8], i) {
        SEL = 1u8;
    }
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #792");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #792");
    let hit_asm = out
        .asm_listing
        .split("\nmain:")
        .next()
        .unwrap_or(&out.asm_listing);
    assert!(
        hit_asm
            .contains("ld de, DEFS\n    add hl, de\n    push hl\n    pop iy\n    ld e, (iy + 0)"),
        "issue #792: second struct pointer `d` must promote to IY at its definition in entry block:\n{hit_asm}"
    );
    assert!(
        !hit_asm.contains("ld de, 0x0002") && !hit_asm.contains("ld de, 0x0004"),
        "issue #792: earlier blocks must not spill `d` to RAM + add field offsets in HL:\n{hit_asm}"
    );
    assert_eq!(
        hit_asm.matches("ld e, (iy + 6)").count(),
        1,
        "issue #792: repeated `(iy + 6)` load in straight-line block must reuse DE:\n{hit_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let sel_addr = out.symbols["SEL"] as usize;
    let bodies_addr = out.symbols["BODIES"] as usize;
    assert_eq!(cpu.ram[sel_addr], 1);
    assert_eq!(
        i16::from_le_bytes([cpu.ram[bodies_addr], cpu.ram[bodies_addr + 1]]),
        15
    );
    assert_eq!(
        i16::from_le_bytes([cpu.ram[bodies_addr + 4], cpu.ram[bodies_addr + 5]]),
        103
    );
    assert_eq!(
        i16::from_le_bytes([cpu.ram[bodies_addr + 6], cpu.ram[bodies_addr + 7]]),
        197
    );
}

#[test]
fn issue793_signed_clamp_unsigned_upper_cmp_no_reload_and_no_bc_shuffle() {
    let src = r#"
static mut X: i16 = 0i16;
static mut Y: i16 = 0i16;
static mut OUT: [i16; 5] = [0i16; 5];

#[inline(never)]
fn clamp() {
    Y = X as| i16 in 0..=16000;
}

#[inline(never)]
fn cmp_nonneg(a: i16, b: i16) -> u8 {
    if a < 0i16 || b < 0i16 {
        return 0u8;
    }
    if a > b { 2u8 } else { 1u8 }
}

pub fn main() {
    X = -10i16; clamp(); OUT[0] = Y;
    X = 0i16; clamp(); OUT[1] = Y;
    X = 3i16; clamp(); OUT[2] = Y;
    X = 16000i16; clamp(); OUT[3] = Y;
    X = 20000i16; clamp(); OUT[4] = Y;
    Y = cmp_nonneg(1000i16, 500i16) as i16;
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #793");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #793");
    assert!(
        !out.asm_listing.contains("jp pe,") && !out.asm_listing.contains("cmp_ovf"),
        "issue #793: VRP-proven non-negative signed compares must lower to unsigned (no jp pe / cmp_ovf):\n{}",
        out.asm_listing
    );
    let clamp_asm = out
        .asm_listing
        .split("\ncmp_nonneg:")
        .next()
        .unwrap_or(&out.asm_listing);
    assert!(
        !clamp_asm.contains("ld de, (__aun_ram)"),
        "issue #793: clamp must not reload X from RAM into DE when HL already holds X:\n{clamp_asm}"
    );
    assert!(
        !clamp_asm.contains("ld bc,")
            && !clamp_asm.contains("ld b, h")
            && !clamp_asm.contains("ld h, b"),
        "issue #793: clamp must not shuffle the result through BC:\n{clamp_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let out_addr = out.symbols["OUT"] as usize;
    let y_addr = out.symbols["Y"] as usize;
    let got: Vec<i16> = (0..5)
        .map(|i| i16::from_le_bytes([cpu.ram[out_addr + 2 * i], cpu.ram[out_addr + 2 * i + 1]]))
        .collect();
    assert_eq!(got, vec![0, 0, 3, 16000, 16000]);
    assert_eq!(
        i16::from_le_bytes([cpu.ram[y_addr], cpu.ram[y_addr + 1]]),
        2
    );
}

#[test]
fn issue794_and_795_fixed_const_method_and_fixed_range_clamp_e2e() {
    let src = r#"
const K: q8_8 = 1.5;
const LIMIT: q8_8 = 1.0;
static mut OUT: [i16; 5] = [0i16; 5];

#[inline(never)]
fn clamp_unit(v: q8_8) -> q8_8 {
    v as| q8_8 in -1.0..=LIMIT
}

pub fn main() {
    OUT[0] = K.raw();
    OUT[1] = K.int();
    OUT[2] = clamp_unit(2.5).raw();
    OUT[3] = clamp_unit(-2.5).raw();
    OUT[4] = clamp_unit(0.5).raw();
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #794/#795");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #794/#795");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let out_addr = out.symbols["OUT"] as usize;
    let got: Vec<i16> = (0..5)
        .map(|i| i16::from_le_bytes([cpu.ram[out_addr + 2 * i], cpu.ram[out_addr + 2 * i + 1]]))
        .collect();
    assert_eq!(got, vec![384, 1, 256, -256, 128]);
}

#[test]
fn issue796_fixed_point_two_sided_range_test_fuses() {
    let src = r#"
static mut YQ: q8_8 = 0.0;
static mut OUT: [u8; 4] = [0u8; 4];

#[inline(never)]
fn in_fixed_range() -> u8 {
    if YQ >= 83.984375 && YQ <= 98.4375 {
        1u8
    } else {
        0u8
    }
}

pub fn main() {
    YQ = q8_8::from_raw(21499i16); OUT[0] = in_fixed_range();
    YQ = q8_8::from_raw(21500i16); OUT[1] = in_fixed_range();
    YQ = q8_8::from_raw(25200i16); OUT[2] = in_fixed_range();
    YQ = q8_8::from_raw(25201i16); OUT[3] = in_fixed_range();
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #796");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #796");
    assert!(
        !out.asm_listing.contains("__aun_cmp_s16") && !out.asm_listing.contains("jp pe,"),
        "issue #796: fixed-point two-sided range test must fuse (no signed overflow cmp):\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let out_addr = out.symbols["OUT"] as usize;
    assert_eq!(&cpu.ram[out_addr..out_addr + 4], &[0, 1, 1, 0]);
}

#[test]
fn issue797_single_fixed_mul_wrapper_bypasses_jp_thunk() {
    let src = r#"
#[fixed_rounding(trunc)]
fn qmul(a: q8_8, b: q8_8) -> q8_8 {
    a *% b
}

static mut X: q8_8 = 1.5;
static mut Y: q8_8 = 2.0;
static mut Z: q8_8 = 0.0;

pub fn main() {
    Z = qmul(X, Y);
    Z = qmul(Z, X) +% qmul(Y, Y);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #797");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #797");
    assert!(
        !out.asm_listing.contains("call qmul") && !out.asm_listing.contains("\nqmul:"),
        "issue #797: private single-jp fixed-mul wrapper `qmul` must be bypassed and dropped:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("call __aun_mulfix_s16_trunc"),
        "issue #797: callers must call __aun_mulfix_s16_trunc directly:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let z_addr = out.symbols["Z"] as usize;
    // Z = 1.5 * 2.0 = 3.0; Z = 3.0 * 1.5 + 2.0 * 2.0 = 4.5 + 4.0 = 8.5 (2176 raw)
    assert_eq!(
        i16::from_le_bytes([cpu.ram[z_addr], cpu.ram[z_addr + 1]]),
        2176
    );
}

#[test]
fn issue799_iy_16bit_field_loads_directly_into_de_without_push_pop_hl() {
    let src = r#"
struct E { c: q8_8, s: q8_8 }
const LUT: [E; 2] = [E { c: 1.0, s: 0.5 }, E { c: 0.25, s: 2.0 }];
struct Ball { x: q8_8, y: q8_8 }

#[fixed_rounding(trunc)]
fn qmul(a: q8_8, b: q8_8) -> q8_8 { a *% b }

#[inline(never)]
fn proj(b: &mut Ball, i: u8, px: q8_8) -> q8_8 {
    let e: &E = &LUT[i & 1u8];
    qmul(b.x -% px, e.c) +% qmul(b.y -% 3.0, e.s)
}

static mut B: Ball = Ball { x: 1.0, y: 2.0 };
static mut B2: Ball = Ball { x: 1.0, y: 2.0 };
static mut R: q8_8 = 0.0;
static mut R2: q8_8 = 0.0;
static mut I: u8 = 0u8;
static mut P: q8_8 = 0.5;

pub fn main() {
    R2 = proj(&mut B2, I, P);
    R = proj(&mut B, I, P);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #799");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #799");
    let proj_asm = out
        .asm_listing
        .split("\nmain:")
        .next()
        .unwrap_or(&out.asm_listing);
    let direct_de_iy = proj_asm.contains("ld e, (iy + 0)\n    ld d, (iy + 1)")
        && proj_asm.contains("ld e, (iy + 2)\n    ld d, (iy + 3)")
        && !proj_asm.contains("ld l, (iy +")
        && !proj_asm.contains("ld h, (iy +");
    let direct_de_ix = proj_asm.contains("ld e, (ix + 0)\n    ld d, (ix + 1)")
        && proj_asm.contains("ld e, (ix + 2)\n    ld d, (ix + 3)")
        && !proj_asm.contains("ld l, (ix +")
        && !proj_asm.contains("ld h, (ix +");
    assert!(
        direct_de_iy || direct_de_ix,
        "issue #799: 16-bit indexed fields must load directly into DE without bouncing through HL:\n{proj_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let r_addr = out.symbols["R"] as usize;
    // (1.0 - 0.5) * 1.0 + (2.0 - 3.0) * 0.5 = 0.5 - 0.5 = 0.0
    assert_eq!(
        i16::from_le_bytes([cpu.ram[r_addr], cpu.ram[r_addr + 1]]),
        0
    );
}

#[test]
fn issue801_u8_abs_diff_lowers_to_sub_jr_nc_neg() {
    let src = r#"
static mut OUT: [u8; 5] = [0u8; 5];

#[inline(never)]
fn abs_diff_ret(a: u8, b: u8) -> u8 {
    if a >= b { a -% b } else { b -% a }
}

#[inline(never)]
fn abs_diff_mid(a: u8, b: u8, k: u8) -> u8 {
    let d: u8 = if a < b { b -% a } else { a -% b };
    d +% k
}

pub fn main() {
    OUT[0] = abs_diff_ret(10u8, 3u8);
    OUT[1] = abs_diff_ret(3u8, 10u8);
    OUT[2] = abs_diff_ret(0u8, 255u8);
    OUT[3] = abs_diff_ret(128u8, 128u8);
    OUT[4] = abs_diff_mid(5u8, 20u8, 1u8);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #801");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #801");
    let ret_asm = out
        .asm_listing
        .split("\nabs_diff_ret:\n")
        .nth(1)
        .unwrap()
        .split("\nabs_diff_mid:\n")
        .next()
        .unwrap();
    assert!(
        ret_asm.contains("sub e\n    ret nc\n    neg\n    ret"),
        "issue #801: out-of-line abs_diff_ret must lower to 4-byte `sub e; ret nc; neg; ret`:\n{ret_asm}"
    );
    let mid_asm = out
        .asm_listing
        .split("\nabs_diff_mid:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        mid_asm.contains("neg") && !mid_asm.contains("cp "),
        "issue #801: in-body abs_diff must lower to `sub; jr nc; neg` without `cp`:\n{mid_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let out_addr = out.symbols["OUT"] as usize;
    assert_eq!(&cpu.ram[out_addr..out_addr + 5], &[7, 7, 255, 0, 16]);
}

#[test]
fn issue803_overlay_calls_resident_private_jp_thunk() {
    let src = r#"
target t : z80 {
    space MainRam @ 0x0100..0x3FFF;
    stack MainStack @ 0xBF00..0xBFFF;
    on_swap(ops: &const [LoadOp]) => swap(ops);
}

fn swap(ops: &const [LoadOp]) { let _n: u16 = ops.len(); }

static mut RES_MUL: i16 = 0i16;
static mut OVL_MUL: i16 = 0i16;
static mut OVL_WRAP: u16 = 0u16;

#[fixed_rounding(trunc)]
#[inline(never)]
fn fmul_q88(a: i16, b: i16) -> i16 {
    (q8_8::from_raw(a) *% q8_8::from_raw(b)).raw()
}

#[inline(never)]
fn add_impl(a: u16, b: u16) -> u16 {
    a +% b +% 1u16
}

#[inline(never)]
fn add_wrap(a: u16, b: u16) -> u16 {
    add_impl(a, b)
}

impl M::A {
    #[inline(never)]
    fn ovl_compute(x: i16, y: i16) {
        OVL_MUL = fmul_q88(x, y);
        OVL_WRAP = add_wrap(x as u16, y as u16);
    }
}

machine M {
    #[swap_boundary]
    state A;
    #[swap_boundary]
    state B;
    transitions { A -> B; B -> A; }
    on A {
        fn step(&mut self, x: i16, y: i16) {
            ovl_compute(x, y);
        }
    }
    on B {
        fn step(&mut self, _x: i16, _y: i16) {}
    }
    initial A;
}

static mut G_M: M = M::new();

pub fn main() {
    RES_MUL = fmul_q88(0x0140i16, 0x0080i16);
    OVL_WRAP = add_wrap(10u16, 20u16);
    G_M.step(0x0200i16, 0x00C0i16);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #803");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 #803: overlay calling Resident private single-jp thunks must link");

    // Verify overlay blob directly calls `__aun_mulfix_s16_trunc` instead of `fmul_q88`.
    assert!(
        !out.overlays.is_empty(),
        "expected at least one overlay blob"
    );
    let ovl_a = out
        .overlays
        .iter()
        .find(|o| o.state_name == "A" || o.state_name == "M::A")
        .unwrap_or_else(|| {
            panic!(
                "M::A overlay not found; available: {:?}",
                out.overlays
                    .iter()
                    .map(|o| &o.state_name)
                    .collect::<Vec<_>>()
            )
        });
    assert!(
        ovl_a.asm_listing.contains("__aun_mulfix_s16_trunc")
            && !ovl_a.asm_listing.contains("call fmul_q88")
            && !ovl_a.asm_listing.contains("jp fmul_q88"),
        "issue #803: M::A overlay should bypass Resident `fmul_q88` thunk directly to `__aun_mulfix_s16_trunc`:\n{}",
        ovl_a.asm_listing
    );

    // Load Resident + M::A overlay into Z80 RAM and execute `main`.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.ram[ovl_a.origin as usize..ovl_a.origin as usize + ovl_a.bin.len()]
        .copy_from_slice(&ovl_a.bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let read_i16 = |sym: &str| {
        let a = out.symbols[sym] as usize;
        i16::from_le_bytes([cpu.ram[a], cpu.ram[a + 1]])
    };
    let read_u16 = |sym: &str| {
        let a = out.symbols[sym] as usize;
        u16::from_le_bytes([cpu.ram[a], cpu.ram[a + 1]])
    };
    assert_eq!(read_i16("RES_MUL"), 0x00A0);
    assert_eq!(read_i16("OVL_MUL"), 0x0180);
    assert_eq!(read_u16("OVL_WRAP"), 0x0200 + 0x00C0 + 1);
}

#[test]
fn issue804_range_test_fusion_for_struct_fields_and_inlined_helper() {
    let src = r#"
type Vel = fixed<i16, 9>;
struct Ball { active: bool, x: q8_8, vx: Vel, vy: Vel }

static mut BALL: Ball = Ball {
    active: true,
    x: q8_8::from_raw(0i16),
    vx: Vel::from_raw(0i16),
    vy: Vel::from_raw(0i16),
};
static mut OUT: [u8; 8] = [0u8; 8];

#[inline(never)]
fn field_range(b: &Ball) -> u8 {
    if b.vx >= -0.169921875 && b.vx <= 0.169921875 { 1u8 } else { 0u8 }
}

#[inline]
fn in_v(v: Vel, lo: Vel, hi: Vel) -> bool {
    v >= lo && v <= hi
}

#[inline(never)]
fn one_helper(b: &Ball) -> u8 {
    if in_v(b.vx, -0.169921875, 0.169921875) { 1u8 } else { 0u8 }
}

#[inline(never)]
fn chained_fields(b: &Ball) -> u8 {
    if b.vx >= -0.169921875 && b.vx <= 0.169921875 && b.vy >= -0.169921875 && b.vy <= 0.169921875 {
        1u8
    } else {
        0u8
    }
}

pub fn main() {
    // 0.169921875 * 512 = 87 (0x0057); -0.169921875 * 512 = -87 (0xFFA9)
    BALL.vx = Vel::from_raw(-88i16);
    OUT[0] = field_range(&BALL);
    OUT[1] = one_helper(&BALL);

    BALL.vx = Vel::from_raw(-87i16);
    OUT[2] = field_range(&BALL);
    OUT[3] = one_helper(&BALL);

    BALL.vx = Vel::from_raw(87i16);
    BALL.vy = Vel::from_raw(-87i16);
    OUT[4] = field_range(&BALL);
    OUT[5] = chained_fields(&BALL);

    BALL.vy = Vel::from_raw(88i16);
    OUT[6] = chained_fields(&BALL);

    BALL.vx = Vel::from_raw(88i16);
    OUT[7] = one_helper(&BALL);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #804");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #804");
    assert!(
        !out.asm_listing.contains("__aun_cmp_s16"),
        "issue #804: struct field and inlined-helper range tests must fuse without `__aun_cmp_s16`:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let out_addr = out.symbols["OUT"] as usize;
    assert_eq!(&cpu.ram[out_addr..out_addr + 8], &[0, 0, 1, 1, 1, 1, 0, 0]);
}

#[test]
fn issue805_saturating_i16_to_u16_before_shift_no_bc_detour() {
    let make_src = |body: &str| {
        format!(
            r#"
struct Point {{ tag: bool, x: q8_8, y: q8_8, dx: i16, dy: i16, col: u8, row: u16 }}
static mut P: Point = Point {{
    tag: false,
    x: q8_8::from_raw(0i16),
    y: q8_8::from_raw(0i16),
    dx: 0i16,
    dy: 0i16,
    col: 0u8,
    row: 0u16,
}};
static mut OUT_COL: [u8; 4] = [0u8; 4];
static mut OUT_ROW: [u16; 4] = [0u16; 4];

#[inline(never)]
fn convert(p: &mut Point) {{
    {body}
}}

pub fn main() {{
    // 0: negative inputs -> 0
    P.x = q8_8::from_raw(-100i16);
    P.y = q8_8::from_raw(-1i16);
    convert(&mut P);
    OUT_COL[0] = P.col;
    OUT_ROW[0] = P.row;

    // 1: zero inputs -> 0
    P.x = q8_8::from_raw(0i16);
    P.y = q8_8::from_raw(0i16);
    convert(&mut P);
    OUT_COL[1] = P.col;
    OUT_ROW[1] = P.row;

    // 2: positive in-range inputs
    P.x = q8_8::from_raw(0x0340i16);
    P.y = q8_8::from_raw(0x0580i16);
    convert(&mut P);
    OUT_COL[2] = P.col;
    OUT_ROW[2] = P.row;

    // 3: large positive input that wraps u8 col (0x7FC0 >> 6 = 0x01FF -> 0xFF; 0x4040 >> 6 = 0x0101 -> 0x01)
    P.x = q8_8::from_raw(0x4040i16);
    P.y = q8_8::from_raw(0x7FC0i16);
    convert(&mut P);
    OUT_COL[3] = P.col;
    OUT_ROW[3] = P.row;
}}
"#
        )
    };
    let sat_src = make_src(
        "p.col = ((p.x.raw() as| u16) >> 6u16) as u8;
         p.row = (p.y.raw() as| u16) >> 6u16;",
    );
    let guard_src = make_src(
        "p.col = if p.x < 0.0 { 0u8 } else { ((p.x.raw() as u16) >> 6u16) as u8 };
         p.row = if p.y < 0.0 { 0u16 } else { (p.y.raw() as u16) >> 6u16 };",
    );
    let compile_size = |src: &str| {
        let mut prog = aun_front::compile_str(0, src).expect("front #805");
        prog.opt_goal = aun_ir::OptGoal::Size;
        aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0xC000,
                ..CompileOptions::release()
            },
        )
        .expect("z80 #805")
    };
    let sat_out = compile_size(&sat_src);
    let guard_out = compile_size(&guard_src);
    assert!(
        !sat_out.asm_listing.contains("ld b, h") && !sat_out.asm_listing.contains("ld h, b"),
        "issue #805: saturating i16->u16 cast must not detour through BC:\n{}",
        sat_out.asm_listing
    );
    assert!(
        sat_out.resident_bin.len() <= guard_out.resident_bin.len(),
        "issue #805: saturating cast ({} B) should be <= explicit guard ({} B)\nsat:\n{}\nguard:\n{}",
        sat_out.resident_bin.len(),
        guard_out.resident_bin.len(),
        sat_out.asm_listing,
        guard_out.asm_listing
    );

    let run = |out: &aun_z80::LinkOutput| {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
        let col_addr = out.symbols["OUT_COL"] as usize;
        let row_addr = out.symbols["OUT_ROW"] as usize;
        let cols: Vec<u8> = cpu.ram[col_addr..col_addr + 4].to_vec();
        let rows: Vec<u16> = (0..4)
            .map(|i| u16::from_le_bytes([cpu.ram[row_addr + i * 2], cpu.ram[row_addr + i * 2 + 1]]))
            .collect();
        (cols, rows)
    };
    let (sat_cols, sat_rows) = run(&sat_out);
    let (guard_cols, guard_rows) = run(&guard_out);
    assert_eq!(sat_cols, vec![0, 0, 0x0D, 0x01]);
    assert_eq!(sat_rows, vec![0, 0, 0x16, 0x01FF]);
    assert_eq!(sat_cols, guard_cols);
    assert_eq!(sat_rows, guard_rows);
}

#[test]
fn issue806_ix_iy_field_sub_keeps_dx_in_bc_without_ram_spill() {
    let make_src = |use_second_param: bool| {
        let hit_body = if use_second_param {
            r#"
#[inline(never)]
fn test(b: &mut Body, d: &Def) -> bool {
    let dx: i16 = b.x -% d.x;
    let dy: i16 = b.y -% d.y;
    if dx +% dy > d.r {
        return false;
    }
    b.vx = dx +% d.k;
    b.vy = dy -% d.k;
    true
}

#[inline(never)]
fn hit(b: &mut Body, idx: u8) -> bool {
    test(b, &DEFS[idx & 3u8])
}
"#
        } else {
            r#"
#[inline(never)]
fn hit(b: &mut Body, idx: u8) -> bool {
    let d: &Def = &DEFS[idx & 3u8];
    let dx: i16 = b.x -% d.x;
    let dy: i16 = b.y -% d.y;
    if dx +% dy > d.r {
        return false;
    }
    b.vx = dx +% d.k;
    b.vy = dy -% d.k;
    true
}
"#
        };
        format!(
            r#"
struct Body {{ x: i16, y: i16, vx: i16, vy: i16 }}
struct Def {{ x: i16, y: i16, r: i16, k: i16 }}

static mut BODIES: [Body; 2] = [Body {{ x: 0i16, y: 0i16, vx: 0i16, vy: 0i16 }}; 2];
const DEFS: [Def; 4] = [
    Def {{ x: 10i16, y: 20i16, r: 5i16, k: 3i16 }},
    Def {{ x: 30i16, y: 40i16, r: 6i16, k: 4i16 }},
    Def {{ x: 50i16, y: 60i16, r: 7i16, k: 5i16 }},
    Def {{ x: 70i16, y: 80i16, r: 8i16, k: 6i16 }},
];
static mut SEL: u8 = 0u8;
static mut RES: u8 = 0u8;

{hit_body}

pub fn main() {{
    let _ = hit(&mut BODIES[1], SEL);
    BODIES[0].x = 12i16;
    BODIES[0].y = 21i16;
    SEL = 0u8;
    RES = if hit(&mut BODIES[0], SEL) {{ 1u8 }} else {{ 0u8 }};
}}
"#
        )
    };
    for use_second_param in [false, true] {
        let src = make_src(use_second_param);
        let mut prog = aun_front::compile_str(0, &src).expect("front #806");
        prog.opt_goal = aun_ir::OptGoal::Size;
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0xC000,
                ..CompileOptions::release()
            },
        )
        .expect("z80 #806");
        let target_fn = if use_second_param {
            "\ntest:\n"
        } else {
            "\nhit:\n"
        };
        let fn_asm = out
            .asm_listing
            .split(target_fn)
            .nth(1)
            .unwrap()
            .split("\nmain:\n")
            .next()
            .unwrap();
        let spill_stores = fn_asm.matches("ld (__aun_ram +").count();
        assert!(
            fn_asm.contains("ld b, h\n    ld c, l")
                && fn_asm.contains("add hl, bc")
                && spill_stores <= 1,
            "issue #806 (second_param={use_second_param}): paired IX/IY field sub should keep dx in BC (`add hl, bc`) with at most 1 spill (dy), got {spill_stores}:\n{fn_asm}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
        let res = cpu.ram[out.symbols["RES"] as usize];
        let b_addr = out.symbols["BODIES"] as usize;
        let vx = i16::from_le_bytes([cpu.ram[b_addr + 4], cpu.ram[b_addr + 5]]);
        let vy = i16::from_le_bytes([cpu.ram[b_addr + 6], cpu.ram[b_addr + 7]]);
        // dx = 12 - 10 = 2, dy = 21 - 20 = 1, dx + dy = 3 <= 5 -> hit = true, vx = 5, vy = -2
        assert_eq!(res, 1);
        assert_eq!(vx, 5);
        assert_eq!(vy, -2);
    }
}

#[test]
fn issue807_hoisted_bool_in_bounded_loop_inverts_adjacent_jr() {
    let src = r#"
static mut TMR: u8 = 0u8;
static mut TICK: u8 = 0u8;
static mut MASK: u8 = 0u8;
static mut FLASH: [u8; 5] = [0u8; 5];
static mut COLOR: [u8; 5] = [0u8; 5];
static mut START: u8 = 0u8;
static mut OUT: u8 = 0u8;
const BIT: [u8; 5] = [1u8, 2u8, 4u8, 8u8, 16u8];

#[inline(never)]
fn emit(i: u8, c: u8) {
    OUT = (OUT +% i) ^ c;
}

#[inline(never)]
fn draw() {
    let mut i: u8 = START as| u8 in 0..=4;
    let mut budget: u8 = 2u8;
    let celebrate: bool = TMR != 0u8 && (TICK & 1u8) != 0u8;
    let bits: u8 = MASK;
    for _step in 0u8..5u8 {
        let c: u8 = if FLASH[i] != 0u8 || celebrate {
            7u8
        } else if (bits & BIT[i]) != 0u8 {
            5u8
        } else {
            6u8
        };
        if COLOR[i] != c {
            COLOR[i] = c;
            emit(i, c);
            budget = budget -% 1u8;
            if budget == 0u8 {
                return;
            }
        }
        i = if i < 4u8 { i +% 1u8 } else { 0u8 };
    }
}

pub fn main() {
    TMR = 1u8;
    TICK = 1u8;
    MASK = 0b00101u8;
    START = 1u8;
    draw();
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #807");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #807");
    assert!(
        !out.asm_listing
            .contains("jr nz, draw_bb4\n    jr draw_tail"),
        "issue #807: adjacent `jr nz, L; jr tail; L:` must invert to `jr z, tail`:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    // celebrate = true -> c = 7 for i=1 and i=2 (budget=2):
    // emit(1, 7): OUT = (0 + 1) ^ 7 = 6
    // emit(2, 7): OUT = (6 + 2) ^ 7 = 15
    assert_eq!(cpu.ram[out.symbols["OUT"] as usize], 15);
    let col_addr = out.symbols["COLOR"] as usize;
    assert_eq!(&cpu.ram[col_addr..col_addr + 5], &[0, 7, 7, 0, 0]);
}

#[test]
fn issue808_q8_8_shift_add_sinks_hl_spill_to_de_in_high_arm() {
    let src = r#"
static mut MODE: u8 = 0u8;
static mut V: q8_8 = q8_8::from_raw(0i16);
static mut OUT: [i16; 6] = [0i16; 6];

#[inline(never)]
fn scale(v: q8_8) -> q8_8 {
    let fs: u8 = MODE;
    if fs == 0u8 {
        return v;
    }
    let q: q8_8 = v *% 0.25;
    if fs >= 3u8 {
        return v +% (q +% (q *% 0.25));
    }
    let base: q8_8 = if fs == 1u8 { q *% 0.5 } else { q };
    v +% (base -% (base *% 0.125))
}

pub fn main() {
    let vals: [i16; 2] = [0x0400i16, -0x0400i16];
    MODE = 0u8; OUT[0] = scale(q8_8::from_raw(vals[0])).raw();
    MODE = 1u8; OUT[1] = scale(q8_8::from_raw(vals[0])).raw();
    MODE = 2u8; OUT[2] = scale(q8_8::from_raw(vals[0])).raw();
    MODE = 3u8; OUT[3] = scale(q8_8::from_raw(vals[0])).raw();
    MODE = 3u8; OUT[4] = scale(q8_8::from_raw(vals[1])).raw();
    MODE = 1u8; OUT[5] = scale(q8_8::from_raw(vals[1])).raw();
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #808");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #808");
    let scale_asm = out
        .asm_listing
        .split("\nscale:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        !scale_asm.contains("ld (__aun_ram +") && scale_asm.contains("ld d, h"),
        "issue #808: `scale` must sink HL spill into high arm using DE without RAM store:\n{scale_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let out_addr = out.symbols["OUT"] as usize;
    let got: Vec<i16> = (0..6)
        .map(|i| i16::from_le_bytes([cpu.ram[out_addr + i * 2], cpu.ram[out_addr + i * 2 + 1]]))
        .collect();
    // 0x0400 = 1024:
    // mode 0: 1024
    // mode 1: q=256, base=128, 1024 + (128 - 16) = 1136
    // mode 2: q=256, base=256, 1024 + (256 - 32) = 1248
    // mode 3: q=256, 1024 + (256 + 64) = 1344
    // -1024 mode 3: q=-256, -1024 + (-256 + -64) = -1344
    // -1024 mode 1: q=-256, base=-128, -1024 + (-128 - -16) = -1136
    assert_eq!(got, vec![1024, 1136, 1248, 1344, -1344, -1136]);
}

#[test]
fn issue809_state_dispatch_preserves_caller_ix_pinning() {
    let src = r#"
target t : z80 {
    space Ram @ 0x8000..0xFFFF;
}

struct Ball {
    active: bool,
    x: i16,
    y: i16,
    vx: i16,
    vy: i16,
    x_px: u8,
    y_px: u16,
}

#[dispatch(patchable)]
machine Game {
    state Boot;
    state Stage1;
    initial Boot;
    transitions { Boot -> Stage1; Stage1 -> Boot; }
    on Boot {
        fn step_ball_fast(_b: &mut Ball, _bi: u8) {}
    }
    on Stage1 {
        fn step_ball_fast(b: &mut Ball, bi: u8) {
            b.x = b.x +% (bi as i16);
        }
    }
}

static mut G_GAME: Game;
static mut G_BALLS: [Ball; 3];

#[inline(never)]
fn helper(b: &mut Ball) {
    b.x = b.x +% b.vx;
    b.y = b.y +% b.vy;
}

#[inline(never)]
fn step_ball(b: &mut Ball, bi: u8) {
    b.x = b.x +% b.vx;
    b.y = b.y +% b.vy;
    b.vx = b.vx +% 1i16;
    b.vy = b.vy +% 1i16;
    helper(b);
    G_GAME.step_ball_fast(b, bi);
    b.x_px = (b.x >> 6i16) as u8;
    b.y_px = (b.y >> 6i16) as u16;
}

pub fn main() {
    G_GAME = Game::new();
    G_GAME.transit(Stage1 {});
    for i in 0u8..3u8 {
        G_BALLS[i].x = 64i16;
        G_BALLS[i].y = 128i16;
        G_BALLS[i].vx = 32i16;
        G_BALLS[i].vy = 64i16;
        step_ball(&mut G_BALLS[i], i);
    }
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #809");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #809");
    let step_asm = out
        .asm_listing
        .split("\nstep_ball:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        step_asm.contains("(ix +") && !step_asm.contains("push iy"),
        "issue #809: `step_ball` must keep `b` pinned in IX across `G_GAME.step_ball_fast(b, bi)` without falling back to IY:\n{step_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let balls = out.symbols["G_BALLS"] as usize;
    // sizeof(Ball) = 1 + 2 + 2 + 2 + 2 + 1 + 2 = 12 bytes
    for i in 0usize..3 {
        let base = balls + i * 12;
        let x = i16::from_le_bytes([cpu.ram[base + 1], cpu.ram[base + 2]]);
        let y = i16::from_le_bytes([cpu.ram[base + 3], cpu.ram[base + 4]]);
        let x_px = cpu.ram[base + 9];
        let y_px = u16::from_le_bytes([cpu.ram[base + 10], cpu.ram[base + 11]]);
        // x: 64 + 32 = 96; vx = 33; helper: x = 96 + 33 = 129; step_ball_fast: x = 129 + i
        // y: 128 + 64 = 192; vy = 65; helper: y = 192 + 65 = 257
        let exp_x = 129 + (i as i16);
        let exp_y = 257i16;
        assert_eq!(x, exp_x);
        assert_eq!(y, exp_y);
        assert_eq!(x_px, (exp_x >> 6) as u8);
        assert_eq!(y_px, (exp_y >> 6) as u16);
    }
}

#[test]
fn issue810_inplace_saturating_fixed_point_field_clamp_skips_store_when_in_range() {
    let src = r#"
type Vel = fixed<i16, 9>;
struct Ball { active: bool, x: q8_8, y: q8_8, vx: Vel, vy: Vel }

static mut B: Ball = Ball {
    active: true,
    x: q8_8::from_raw(0i16),
    y: q8_8::from_raw(0i16),
    vx: Vel::from_raw(0i16),
    vy: Vel::from_raw(0i16),
};
static mut OUT: [i16; 3] = [0i16; 3];

#[inline(never)]
fn lift(b: &mut Ball) {
    b.vy = b.vy as| Vel in -64.0..=-1.5546875;
}

pub fn main() {
    // -1.5546875 * 512 = -796 (0xFCE4)
    // 0: already in range (-1000 <= -796) -> unchanged
    B.vy = Vel::from_raw(-1000i16);
    lift(&mut B);
    OUT[0] = B.vy.raw();

    // 1: above upper bound (100 > -796) -> clamped to -796
    B.vy = Vel::from_raw(100i16);
    lift(&mut B);
    OUT[1] = B.vy.raw();

    // 2: at exact boundary (-796) -> unchanged
    B.vy = Vel::from_raw(-796i16);
    lift(&mut B);
    OUT[2] = B.vy.raw();

    let mut b2: Ball = B;
    lift(&mut b2);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #810");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #810");
    let lift_asm = out
        .asm_listing
        .split("\nlift:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        !lift_asm.contains("__aun_ram +") && lift_asm.contains("ld (ix + 7), 0xE4"),
        "issue #810: inplace fixed-point clamp must skip store when in range without RAM spill:\n{lift_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let out_addr = out.symbols["OUT"] as usize;
    let got: Vec<i16> = (0..3)
        .map(|i| i16::from_le_bytes([cpu.ram[out_addr + i * 2], cpu.ram[out_addr + i * 2 + 1]]))
        .collect();
    assert_eq!(got, vec![-1000, -796, -796]);
}

#[test]
fn issue811_volatile_vshift_keeps_register_only_ldi_row_loop() {
    let src = r#"
volatile static mut BUF: [u8; 320] = [0u8; 320];

#[inline(never)]
pub fn vshift(d0: u16, w: u8 in 1..=8, h: u8, dir: i8) {
    let mut d: u16 = d0;
    let stride: u16 = if dir < 0i8 { 80u16 } else { 0u16 -% 80u16 };
    for _r in 1u8..h {
        let s: u16 = d +% stride;
        for i in 0u8..w {
            BUF[d +% (i as u16)] = BUF[s +% (i as u16)];
        }
        d = s;
    }
    for i in 0u8..w {
        BUF[d +% (i as u16)] = 0xFFu8;
    }
}

pub fn main() {
    // Seed 3 rows of 4 bytes at stride 80: row0=0x10..0x13, row1=0x20..0x23, row2=0x30..0x33
    for i in 0u8..4u8 {
        BUF[i as u16] = 0x10u8 +% i;
        BUF[80u16 +% (i as u16)] = 0x20u8 +% i;
        BUF[160u16 +% (i as u16)] = 0x30u8 +% i;
    }
    // Shift up (dir < 0 => stride = +80): row0 <- row1, row1 <- row2, row2 <- 0xFF
    vshift(0u16, 4u8, 3u8, -1i8);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #811");
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #811");
    let vshift_asm = out
        .asm_listing
        .split("\nvshift:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        vshift_asm.contains("jp (iy)")
            && vshift_asm.contains("add hl, bc")
            && !vshift_asm.contains("push bc"),
        "issue #811: volatile vshift must use register-only ldi row loop (`jp (iy)` + `add hl, bc`, no `push bc`):\n{vshift_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let buf = out.symbols["BUF"] as usize;
    assert_eq!(&cpu.ram[buf..buf + 4], &[0x20, 0x21, 0x22, 0x23]);
    assert_eq!(&cpu.ram[buf + 80..buf + 84], &[0x30, 0x31, 0x32, 0x33]);
    assert_eq!(&cpu.ram[buf + 160..buf + 164], &[0xFF, 0xFF, 0xFF, 0xFF]);
}

#[test]
fn issue812_in_stack_param_prologue_marks_bc_clobbered_in_ipra() {
    let src = r#"
static mut TBL: [u16; 4] = [10u16, 20u16, 30u16, 40u16];
static mut OUT: [u8; 3] = [0u8; 3];

#[inline(never)]
pub fn callee(idx: u8 in A, p1: &mut u8 in DE, p2: &mut u16 in stack) {
    if idx >= 4u8 {
        return;
    }
    let v: u16 = TBL[idx];
    *p1 = v as u8;
    *p2 = v +% 1u16;
}

#[inline(never)]
pub fn caller(slot: u8, idx: u8, c0: u8, c1: u8) -> u8 {
    let mut want: u8 = if slot == 0u8 { c0 } else { c1 };
    if want != 0u8 {
        let mut a: u8 = 0u8;
        let mut b: u16 = 0u16;
        callee(idx, &mut a, &mut b);
        if a == 99u8 {
            want = 0u8;
        }
    }
    want
}

pub fn main() {
    OUT[0] = caller(0u8, 1u8, 0x42u8, 0x77u8);
    OUT[1] = caller(1u8, 2u8, 0x42u8, 0x77u8);
    OUT[2] = caller(0u8, 0u8, 0u8, 0x77u8);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #812");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #812");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let out_addr = out.symbols["OUT"] as usize;
    assert_eq!(
        &cpu.ram[out_addr..out_addr + 3],
        &[0x42, 0x77, 0x00],
        "issue #812: caller's live `want` must survive `in stack` callee prologue:\n{}",
        out.asm_listing
    );
}

#[test]
fn issue813_ret_cc_fallthrough_preserves_live_indexed_spill_store() {
    let src = r#"
struct Op {
    col: u8,
    y: u8,
    color: u8,
    mode: u8,
    str_addr: u16,
}

static mut LAST_COL: u8 = 0u8;
static mut LAST_Y: u8 = 0u8;
static mut MEM: [u8; 64] = [0u8; 64];
static mut BUF: [u8; 4] = [0x41u8, 0x01u8, 0x42u8, 0u8];
static mut RECORDED: [u8; 2] = [0u8; 2];

#[inline(never)]
fn sink(a: u8, b: u8, c: u8, d: u16, e: u8) {
    LAST_COL = d as u8;
    LAST_Y = e;
    for i in 0u8..e {
        MEM[i & 63u8] = a +% b +% c +% i;
    }
}

#[inline(never)]
fn run(op: &Op) {
    let start_col: u8 = op.col;
    let mut col: u8 = start_col;
    let mut y: u8 = op.y;
    let fg: u8 = op.color & 0x07u8;
    let mode: u8 = op.mode;
    let h: u8 = if mode == 0u8 { 8u8 } else { 12u8 };
    let pitch: u8 = if mode == 0u8 { 10u8 } else { 13u8 };
    let max_y: u8 = 200u8 -% h;
    let reset_rem: u8 = if mode == 0u8 { 0u8 } else { 2u8 };
    let mut ptr: u16 = op.str_addr;
    loop {
        let b0: u8 = unsafe { mem_read_u8(ptr) };
        ptr = ptr +% 1u16;
        if b0 == 0u8 {
            break;
        }
        if b0 == 0x01u8 {
            col = start_col;
            y = y +% pitch;
            if y > max_y {
                break;
            }
            continue;
        }
        sink(b0, fg, reset_rem, col as u16, h);
        col = col +% 2u8;
    }
}

pub fn main() {
    let op: Op = Op {
        col: 38u8,
        y: 10u8,
        color: 7u8,
        mode: 1u8,
        str_addr: addr_of(BUF),
    };
    run(&op);
    RECORDED[0] = LAST_COL;
    let op2: Op = Op {
        col: 12u8,
        y: 20u8,
        color: 3u8,
        mode: 0u8,
        str_addr: addr_of(BUF),
    };
    run(&op2);
    RECORDED[1] = LAST_COL;
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #813");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #813");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let rec = out.symbols["RECORDED"] as usize;
    // After 0x41 (col=38->40), 0x01 resets col=start_col (38), 0x42 calls sink(..., col=38, ...).
    // For op2 (start_col=12): 0x01 resets col=12, 0x42 calls sink(..., col=12, ...).
    assert_eq!(
        &cpu.ram[rec..rec + 2],
        &[38, 12],
        "issue #813: `start_col` spill store must remain live across conditional `ret z`:\n{}",
        out.asm_listing
    );
}

#[test]
fn issue815_size_mode_outlines_shared_bank_enter_exit_helpers() {
    let src = r#"
#[space(VramAlu)]
volatile static mut GVRAM_ALU: [u8; 256] @ 0xC000;
static mut _g_p32_base: u8 = 0x10u8;
static mut _g_irq_level: u8 = 0x05u8;

target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
    bank_group HighWindow @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xFFFF;
        bank VramAlu @ 0xC000..0xFFFF requires di;
        default HighMainRam;
        switch(to) {
            HighMainRam => {
                io_out(0xF5, 0x00);
                io_out(0xF1, _g_p32_base);
                io_out(0xF5, 0x00);
                io_out(0xF2, _g_irq_level);
            }
            VramAlu => {
                io_out(0xF4, _g_p32_base | 0x40);
                io_out(0xF4, 0x80);
            }
        }
    }
    interrupt_controller Pc88Int {
        disable => asm!("di");
        enable => asm!("ei");
    }
}

#[inline(never)]
pub fn f1(off: u16) {
    with bank(VramAlu) {
        io_out(0xF4u8, 0x07u8);
        GVRAM_ALU[off] = 0xAAu8;
    }
}

#[inline(never)]
pub fn f2(off: u16) {
    with bank(VramAlu) {
        io_out(0xF4u8, 0x00u8);
        GVRAM_ALU[off] = 0x55u8;
    }
}

pub fn main() {
    f1(1u16);
    f2(2u16);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #815");
    prog.opt_goal = aun_ir::OptGoal::Size;
    // Exercise VMIR directly even when the hybrid cost comparison selects legacy.
    for (goal, origin, shared) in [
        (aun_ir::OptGoal::Speed, 0x0100, false),
        (aun_ir::OptGoal::Size, 0xc000, false),
        (aun_ir::OptGoal::Size, 0x0100, true),
    ] {
        prog.opt_goal = goal;
        let analysis = aun_z80::analysis::ProgramAnalysis::analyze_with_options(
            &prog,
            &CompileOptions {
                code_origin: origin,
                ..CompileOptions::release()
            },
        );
        let f = prog.functions.iter().find(|f| f.name == "f1").unwrap();
        let vmir = aun_z80::vmir::isel::lower_mir_to_vmir(
            &prog,
            f,
            &analysis.fns[f.id as usize],
            &analysis.fns,
            &analysis.fn_clobbers,
            false,
            false,
        )
        .unwrap();
        let calls = vmir.blocks.iter().flat_map(|b| &b.insts).filter(|i|
            matches!(i, aun_z80::vmir::VmirInst::Call {target, ..} if target.starts_with("__aun_bank_"))
        ).count();
        assert_eq!(calls, if shared { 2 } else { 0 });
    }
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #815");
    assert!(
        out.asm_listing
            .contains("__aun_bank_enter_HighWindow_VramAlu_di:")
            && out
                .asm_listing
                .contains("__aun_bank_exit_HighWindow_HighMainRam_ei:")
            && out
                .asm_listing
                .contains("call __aun_bank_enter_HighWindow_VramAlu_di")
            && out
                .asm_listing
                .contains("jp __aun_bank_exit_HighWindow_HighMainRam_ei"),
        "issue #815: size mode should share bank enter/exit helpers and tail-jump exit:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    assert_eq!(cpu.ram[0xC001], 0xAA);
    assert_eq!(cpu.ram[0xC002], 0x55);
}
