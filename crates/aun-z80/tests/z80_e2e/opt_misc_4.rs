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
                fn flip(&mut self) {{ goto S2; }}
            }}
            on S2 {{
                fn tick(&mut self) -> u8 {{ 20u8 }}
                fn debug_draw(&mut self) -> u8 {{ 92u8 }}
                fn flip(&mut self) {{ goto S1; }}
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
