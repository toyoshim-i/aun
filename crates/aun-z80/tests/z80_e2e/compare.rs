//! Comparisons, range tests and branch layout.

use super::*;

#[test]
fn z80_e2e_issue205_u16_byte_boundary_bool_comparisons() {
    let src = r#"
        #[inline(never)] fn lt256(x: u16) -> bool { x < 256u16 }
        #[inline(never)] fn le255(x: u16) -> bool { x <= 255u16 }
        #[inline(never)] fn ge256(x: u16) -> bool { x >= 256u16 }
        #[inline(never)] fn gt255(x: u16) -> bool { x > 255u16 }
        #[inline(never)] fn lt512(x: u16) -> bool { x < 512u16 }
        #[inline(never)] fn ge512(x: u16) -> bool { x >= 512u16 }
        #[inline(never)] fn flipped_le(x: u16) -> bool { 256u16 <= x }

        pub fn main() -> u8 {
            if !lt256(0u16) { return 1u8; }
            if !lt256(255u16) { return 2u8; }
            if lt256(256u16) { return 3u8; }
            if lt256(65535u16) { return 4u8; }

            if !le255(255u16) { return 5u8; }
            if le255(256u16) { return 6u8; }

            if ge256(0u16) { return 7u8; }
            if ge256(255u16) { return 8u8; }
            if !ge256(256u16) { return 9u8; }
            if !ge256(65535u16) { return 10u8; }

            if gt255(255u16) { return 11u8; }
            if !gt255(256u16) { return 12u8; }

            if !lt512(511u16) { return 13u8; }
            if lt512(512u16) { return 14u8; }

            if ge512(511u16) { return 15u8; }
            if !ge512(512u16) { return 16u8; }
            if !ge512(65535u16) { return 17u8; }

            if flipped_le(255u16) { return 18u8; }
            if !flipped_le(256u16) { return 19u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
    assert!(
        !out.asm_listing.contains("sbc hl, de"),
        "issue #205: u16 byte-boundary bool comparisons must not emit 16-bit sbc hl, de:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #205");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #205 runtime failed at step {}", cpu.a);
}

#[test]
fn issue701_fuses_same_target_zero_tests_and_const_sub16() {
    let src = r#"
pub struct Ball {
    active: bool,
    pad: [u8; 11],
    in_shooter: bool,
    pad2: [u8; 19],
    magnet_held: u8,
}
static mut BALLS: [Ball; 3] @ 0xEC00;
static mut RNG: u16 = 0x1234u16;
static mut OUT: i16 = 0i16;

#[inline(never)]
pub fn count_free() -> u8 {
    let mut n: u8 = 0u8;
    for i in 0u8..3u8 {
        let b: &Ball = &BALLS[i];
        if b.active && !b.in_shooter && b.magnet_held == 0u8 {
            n = n +% 1u8;
        }
    }
    n
}

#[inline(never)]
pub fn jitter() {
    OUT = ((RNG & 0x00FFu16) as i16) -% 128i16;
}

#[export("_main")]
pub fn main() {
    io_out(0x10u8, count_free());
    jitter();
}
"#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    let asm = &out.asm_listing;
    assert!(
        asm.contains("or (ix + 32)"),
        "issue #701: expected `or (ix + 32)` fusion in count_free:\n{asm}"
    );
    assert!(
        asm.contains("ld de, 0xFF80") && asm.contains("add hl, de") && !asm.contains("sbc hl, de"),
        "issue #701: expected `ld de, 0xFF80; add hl, de` in jitter:\n{asm}"
    );

    // Execute both functions in the Z80 VM to verify runtime semantics.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    // Ball 0: active=1, in_shooter=0, magnet_held=0 -> free (counted)
    cpu.write8(0xEC00, 1);
    cpu.write8(0xEC00 + 12, 0);
    cpu.write8(0xEC00 + 32, 0);
    // Ball 1: active=1, in_shooter=1, magnet_held=0 -> not free
    cpu.write8(0xEC00 + 33, 1);
    cpu.write8(0xEC00 + 33 + 12, 1);
    cpu.write8(0xEC00 + 33 + 32, 0);
    // Ball 2: active=1, in_shooter=0, magnet_held=2 -> not free
    cpu.write8(0xEC00 + 66, 1);
    cpu.write8(0xEC00 + 66 + 12, 0);
    cpu.write8(0xEC00 + 66 + 32, 2);
    cpu.call(&mut hal, out.symbols["count_free"], 0, 100_000);
    assert_eq!(cpu.a, 1, "count_free should count only ball 0");

    // Ball 2 becomes free too -> count == 2
    cpu.write8(0xEC00 + 66 + 32, 0);
    cpu.call(&mut hal, out.symbols["count_free"], 0, 100_000);
    assert_eq!(cpu.a, 2, "count_free should count balls 0 and 2");

    // Verify jitter: RNG = 0x1234 -> (0x34) - 128 = 52 - 128 = -76 = 0xFFB4
    let rng_addr = out.symbols["RNG"];
    let out_addr = out.symbols["OUT"];
    cpu.write16(rng_addr, 0x1234);
    cpu.call(&mut hal, out.symbols["jitter"], 0, 100_000);
    assert_eq!(
        cpu.read16(out_addr),
        (-76i16) as u16,
        "jitter should compute 52 - 128 = -76"
    );
}

#[test]
fn z80_e2e_issue62_loop_hot_cmp_s16_and_test_root_dce() {
    let src = r#"
        fn test_only_helper(x: i16) -> i16 {
            x +% 17i16
        }

        #[test]
        fn unit_only_test() {
            let v: i16 = test_only_helper(5i16);
            assert!(v == 22i16);
        }

        #[inline(never)]
        fn hot_cmp_helper(a: i16, b: i16) -> u8 {
            let mut m: u8 = 0u8;
            if a < b { m = m | 1u8; }
            if a <= b { m = m | 2u8; }
            if a > b { m = m | 4u8; }
            if a >= b { m = m | 8u8; }
            m
        }

        #[inline(never)]
        fn cold_cmp_helper(a: i16, b: i16) -> u8 {
            let mut m: u8 = 0u8;
            if a < b { m = m | 1u8; }
            if a <= b { m = m | 2u8; }
            if a > b { m = m | 4u8; }
            if a >= b { m = m | 8u8; }
            m
        }

        pub fn main() -> u16 {
            let mut acc: u16 = cold_cmp_helper(-10i16, 20i16) as u16;
            for i in 0u8..4u8 {
                let a: i16 = ((i as i16) -% 2i16) *% 10000i16;
                let b: i16 = 5000i16 -% ((i as i16) *% 4000i16);
                acc = acc +% (hot_cmp_helper(a, b) as u16);
            }
            acc +% (cold_cmp_helper(30000i16, -30000i16) as u16)
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let mut results = Vec::new();
    for (is_release, base_opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x9000,
                ..base_opts
            },
        )
        .expect("compile_z80");

        assert!(
            !out.symbols.contains_key("unit_only_test")
                && !out.symbols.contains_key("test_only_helper"),
            "non-test build must drop #[test] roots and test-only helpers (release={is_release})"
        );
        let extract_fn = |name: &str| -> &str {
            let start = out
                .asm_listing
                .find(name)
                .unwrap_or_else(|| panic!("missing {name} in listing:\n{}", out.asm_listing));
            let rest = &out.asm_listing[start..];
            let end = rest
                .find("\nhot_cmp_helper:")
                .or_else(|| rest.find("\ncold_cmp_helper:"))
                .or_else(|| rest.find("\nmain:"))
                .filter(|&e| e > 0)
                .unwrap_or(rest.len());
            &rest[..end]
        };
        assert!(
            !extract_fn("hot_cmp_helper:").contains("call __aun_cmp_s16"),
            "loop-reachable hot_cmp_helper must keep i16 compares inline:\n{}",
            extract_fn("hot_cmp_helper:")
        );
        assert!(
            extract_fn("cold_cmp_helper:").contains("call __aun_cmp_s16"),
            "cold_cmp_helper must still share __aun_cmp_s16:\n{}",
            extract_fn("cold_cmp_helper:")
        );

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(
                cpu.steps < 100_000,
                "Z80 timeout on #62 (release={is_release})"
            );
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF);
        results.push(cpu.hl());
    }
    assert_eq!(results[0], results[1], "debug/release mismatch on #62");
    assert_ne!(results[0], 0);
}

#[test]
fn z80_e2e_issue154_size_goal_uses_cmp_s16_helper_in_loop_hot_fn() {
    // #154: Under OptGoal::Size, loop-hot functions (and loops) should use __aun_cmp_s16
    // instead of expanding 15-byte inline `jp pe, *_cmp_ovf_*` stubs, while OptGoal::Speed
    // keeps the inline form in loop-hot code.
    let src = r#"
        static mut A: i16 = 0i16;
        static mut B: i16 = 0i16;
        static mut C: i16 = 0i16;
        static mut ACC: u8 = 0u8;

        #[inline(never)]
        fn step_hot() {
            if A < 123i16 { ACC = ACC +% 1u8; }
            if B > -45i16 { ACC = ACC +% 2u8; }
            if C <= 77i16 { ACC = ACC +% 4u8; }
        }

        pub fn main() -> u8 {
            ACC = 0u8;
            for _ in 0u8..3u8 {
                step_hot();
            }
            ACC
        }
    "#;
    let mut prog_size = aun_front::compile_str(0, src).expect("front");
    prog_size.opt_goal = aun_ir::OptGoal::Size;
    let out_size = aun_z80::compile_z80_with_options(&prog_size, &[], CompileOptions::release())
        .expect("compile_z80 size");

    let mut prog_speed = aun_front::compile_str(0, src).expect("front");
    prog_speed.opt_goal = aun_ir::OptGoal::Speed;
    let out_speed = aun_z80::compile_z80_with_options(&prog_speed, &[], CompileOptions::release())
        .expect("compile_z80 speed");

    let step_size = out_size
        .asm_listing
        .split("step_hot:\n")
        .nth(1)
        .expect("step_hot size")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        step_size.contains("call __aun_cmp_s16"),
        "OptGoal::Size should use __aun_cmp_s16 in loop-hot step_hot:\n{step_size}"
    );
    assert!(
        !step_size.contains("_cmp_ovf_"),
        "OptGoal::Size should not emit inline _cmp_ovf_ stubs in step_hot:\n{step_size}"
    );

    let step_speed = out_speed
        .asm_listing
        .split("step_hot:\n")
        .nth(1)
        .expect("step_hot speed")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !step_speed.contains("call __aun_cmp_s16"),
        "OptGoal::Speed should keep inline signed i16 compares in loop-hot step_hot:\n{step_speed}"
    );

    // Runtime verification under OptGoal::Size
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out_size.code_origin as usize
        ..out_size.code_origin as usize + out_size.resident_bin.len()]
        .copy_from_slice(&out_size.resident_bin);
    if let Some(&init) = out_size.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    let write_i16 = |cpu: &mut Z80, sym: &str, v: i16| {
        let a = out_size.symbols[sym] as usize;
        let b = v.to_le_bytes();
        cpu.ram[a] = b[0];
        cpu.ram[a + 1] = b[1];
    };
    write_i16(&mut cpu, "A", 10);
    write_i16(&mut cpu, "B", -10);
    write_i16(&mut cpu, "C", 100);
    cpu.call(&mut hal, out_size.symbols["main"], 0, 50_000);
    // 3 iterations * (1 + 2 + 0) = 9
    assert_eq!(cpu.a, 9);
}

#[test]
fn z80_e2e_signed_i16_compares_exhaustive_no_xor80() {
    let src = r#"
        pub fn cmp_branches(a: i16, b: i16) -> u16 {
            let mut r: u16 = 0u16;
            if a < b  { r = r | 0x0001u16; }
            if a <= b { r = r | 0x0002u16; }
            if a > b  { r = r | 0x0004u16; }
            if a >= b { r = r | 0x0008u16; }
            if a == b { r = r | 0x0010u16; }
            if a != b { r = r | 0x0020u16; }
            if a < 0i16  { r = r | 0x0040u16; }
            if a <= 0i16 { r = r | 0x0080u16; }
            if a > 0i16  { r = r | 0x0100u16; }
            if a >= 0i16 { r = r | 0x0200u16; }
            if a == 0i16 { r = r | 0x0400u16; }
            if a != 0i16 { r = r | 0x0800u16; }
            if 0i16 < a  { r = r | 0x1000u16; }
            if 0i16 >= a { r = r | 0x2000u16; }
            r
        }

        pub fn cmp_bools(a: i16, b: i16) -> u16 {
            let c0: bool = a < b;
            let c1: bool = a <= b;
            let c2: bool = a > b;
            let c3: bool = a >= b;
            let c4: bool = a == b;
            let c5: bool = a != b;
            let c6: bool = a < 0i16;
            let c7: bool = a <= 0i16;
            let c8: bool = a > 0i16;
            let c9: bool = a >= 0i16;
            let c10: bool = a == 0i16;
            let c11: bool = a != 0i16;
            let c12: bool = 0i16 < a;
            let c13: bool = 0i16 >= a;
            let mut r: u16 = 0u16;
            if c0  { r = r | 0x0001u16; }
            if c1  { r = r | 0x0002u16; }
            if c2  { r = r | 0x0004u16; }
            if c3  { r = r | 0x0008u16; }
            if c4  { r = r | 0x0010u16; }
            if c5  { r = r | 0x0020u16; }
            if c6  { r = r | 0x0040u16; }
            if c7  { r = r | 0x0080u16; }
            if c8  { r = r | 0x0100u16; }
            if c9  { r = r | 0x0200u16; }
            if c10 { r = r | 0x0400u16; }
            if c11 { r = r | 0x0800u16; }
            if c12 { r = r | 0x1000u16; }
            if c13 { r = r | 0x2000u16; }
            r
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out_rel = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile release");
    let out_dbg = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::debug())
        .expect("compile debug");
    let (sdas, _, _) =
        compile_z80_sdasz80("cmp_i16", &prog, CompileOptions::release()).expect("compile sdasz80");

    for (label, text) in [
        ("release", &out_rel.asm_listing),
        ("debug", &out_dbg.asm_listing),
        ("sdasz80", &sdas),
    ] {
        // Branches test S^V or share the compare helper, which also serves a materialized `bool`;
        // only the latter may bias the sign to get its result in carry.
        let branches = text.split("cmp_branches:").nth(1).unwrap();
        let branches = branches.split("cmp_bools:").next().unwrap();
        let bools = text.split("cmp_bools:").nth(1).unwrap();
        assert!(bools.contains("call __aun_cmp_s16"), "{label}:\n{text}");
        assert!(
            !branches.contains("xor 0x80") && !branches.contains("xor #0x80"),
            "no xor 0x80 should be emitted for branches in {label}:\n{text}"
        );
    }

    let vals: &[i16] = &[-32768, -32767, -2, -1, 0, 1, 2, 32766, 32767];
    for (mode_name, compiled) in [("release", &out_rel), ("debug", &out_dbg)] {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[compiled.code_origin as usize
            ..compiled.code_origin as usize + compiled.resident_bin.len()]
            .copy_from_slice(&compiled.resident_bin);

        for &a in vals {
            for &b in vals {
                let mut expected: u16 = 0;
                if a < b {
                    expected |= 0x0001;
                }
                if a <= b {
                    expected |= 0x0002;
                }
                if a > b {
                    expected |= 0x0004;
                }
                if a >= b {
                    expected |= 0x0008;
                }
                if a == b {
                    expected |= 0x0010;
                }
                if a != b {
                    expected |= 0x0020;
                }
                if a < 0 {
                    expected |= 0x0040;
                }
                if a <= 0 {
                    expected |= 0x0080;
                }
                if a > 0 {
                    expected |= 0x0100;
                }
                if a >= 0 {
                    expected |= 0x0200;
                }
                if a == 0 {
                    expected |= 0x0400;
                }
                if a != 0 {
                    expected |= 0x0800;
                }
                if 0 < a {
                    expected |= 0x1000;
                }
                if 0 >= a {
                    expected |= 0x2000;
                }

                for fn_name in ["cmp_branches", "cmp_bools"] {
                    cpu.sp = 0xF000;
                    cpu.write8(0xFFFF, 0x76);
                    cpu.push16(0xFFFF);
                    cpu.set_hl(a as u16);
                    cpu.set_de(b as u16);
                    cpu.pc = compiled.symbols[fn_name];
                    cpu.halted = false;
                    while !cpu.halted {
                        assert!(cpu.steps < 50_000, "Z80 timeout in {fn_name}");
                        cpu.step(&mut hal);
                    }
                    assert_eq!(
                        cpu.hl(),
                        expected,
                        "{mode_name} {fn_name} mismatch for a={a}, b={b}: got 0x{:04X}, expected 0x{expected:04X}",
                        cpu.hl()
                    );
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue96_u16_small_const_fast_path_split_in_speed_mode() {
    let src = r#"
        #[inline(never)]
        pub fn check_wait(wait: u16) -> u8 {
            let mut bits: u8 = 0u8;
            if wait > 1u16 { bits = bits | 1u8; }
            if wait <= 1u16 { bits = bits | 2u8; }
            if wait >= 255u16 { bits = bits | 4u8; }
            if wait < 255u16 { bits = bits | 8u8; }
            bits
        }

        pub fn main() -> u16 {
            let mut acc: u16 = 0u16;
            // 0: <=1 (2) | <255 (8) = 10
            acc = acc +% (check_wait(0u16) as u16);
            // 1: <=1 (2) | <255 (8) = 10
            acc = acc +% ((check_wait(1u16) as u16) << 4u16);
            // 2: >1 (1) | <255 (8) = 9
            acc = acc +% ((check_wait(2u16) as u16) << 8u16);
            // 255: >1 (1) | >=255 (4) = 5; 256: >1 (1) | >=255 (4) = 5; 0xFFFF: 5
            let hi_sum: u8 = check_wait(255u16) +% check_wait(256u16) +% check_wait(0xFFFFu16);
            // hi_sum = 15 (0xF); acc = 0x09AA + 0xF000 = 0xF9AA
            acc +% ((hi_sum as u16) << 12u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80");
    let start = out.asm_listing.find("check_wait:").unwrap();
    let end = out.asm_listing[start + 1..].find("\nmain:").unwrap();
    let body = &out.asm_listing[start..start + 1 + end];
    assert!(
        !body.contains("sbc hl, de") && body.contains("cp 0x02") && body.contains("cp 0xFF"),
        "speed mode should split u16 small-const compares into hi-byte `or a` + low-byte `cp`:\n{body}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(
            cpu.steps < 50_000,
            "Z80 timeout on #96:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0xF9AA,
        "Z80 mismatch on #96:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue190_hot_attr_and_likely_unlikely_branch_layout() {
    let src = r#"
        #[inline(never)] fn cold_err(x: u8) -> u8 { x +% 100u8 }
        #[inline(never)] fn fast_work(x: u8) -> u8 { x +% 1u8 }

        #[inline(never)]
        pub fn test_unlikely(x: u8) -> u8 {
            let mut acc: u8 = x;
            if unlikely(x == 0u8) {
                acc = cold_err(acc);
            }
            fast_work(acc)
        }

        #[inline(never)]
        pub fn test_likely(x: u8) -> u8 {
            if likely(x != 0u8) {
                fast_work(x)
            } else {
                cold_err(x)
            }
        }

        fn small_helper(x: u8) -> u8 {
            let a: u8 = x +% 3u8;
            let b: u8 = a ^ 0x55u8;
            let c: u8 = b +% 7u8;
            c ^ 0xAAu8
        }

        #[hot]
        #[inline(never)]
        pub fn hot_caller(x: u8) -> u8 {
            small_helper(x) +% small_helper(x +% 1u8)
        }

        #[inline(never)]
        pub fn cold_caller(x: u8) -> u8 {
            small_helper(x) +% small_helper(x +% 2u8)
        }

        pub fn main() -> u8 {
            if test_unlikely(5u8) != 6u8 { return 1u8; }
            if test_unlikely(0u8) != 101u8 { return 2u8; }
            if test_likely(5u8) != 6u8 { return 3u8; }
            if test_likely(0u8) != 100u8 { return 4u8; }
            if hot_caller(1u8) != (small_helper(1u8) +% small_helper(2u8)) { return 5u8; }
            if cold_caller(1u8) != (small_helper(1u8) +% small_helper(3u8)) { return 6u8; }
            0u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front compile #190");
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #190");

    let extract_fn = |name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        let label = format!("{name}:");
        let prefix = format!("{name}_");
        for line in out.asm_listing.lines() {
            if line == label {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&prefix)
                    && line.ends_with(':')
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };

    // In both test_unlikely and test_likely, fast_work must appear before cold_err
    // so the hot path falls straight through and the cold arm sinks to the tail.
    for fname in ["test_unlikely", "test_likely"] {
        let asm = extract_fn(fname);
        let fast_pos = asm
            .find("fast_work")
            .unwrap_or_else(|| panic!("{fname} missing fast_work:\n{asm}"));
        let cold_pos = asm
            .find("cold_err")
            .unwrap_or_else(|| panic!("{fname} missing cold_err:\n{asm}"));
        assert!(
            fast_pos < cold_pos,
            "issue #190: {fname} must place hot fast_work before sunk cold_err:\n{asm}"
        );
    }

    // #[hot] hot_caller under Speed mode must inline small_helper.
    let hot_asm = extract_fn("hot_caller");
    assert!(
        !hot_asm.contains("call small_helper"),
        "issue #190: #[hot] caller under Speed mode should inline small_helper:\n{hot_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #190");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #190 runtime failed at step {}", cpu.a);
}

/// #548: fused `(d0 < 0) != (d1 < 0)` sign-difference test, branchless 0/1 lowering for
/// zero / byte-equality / unsigned-range bools, and bool materialization + branch fusion.
#[test]
fn z80_e2e_issue548_sign_diff_branchless_bool_and_branch_fusion() {
    let src = r#"
        #[inline(never)]
        fn opp_sign_branch(d0: i16, d1: i16) -> u8 {
            if (d0 < 0) != (d1 < 0) {
                return 1;
            }
            0
        }

        #[inline(never)]
        fn same_sign_bool(d0: i16, d1: i16) -> u8 {
            let b: bool = (d0 < 0) == (d1 < 0);
            if b { 1 } else { 0 }
        }

        #[inline(never)]
        fn branchless_u8_bools(x: u8) -> u8 {
            let a: bool = x == 0;
            let b: bool = x != 0;
            let c: bool = x == 5;
            let d: bool = x > 10;
            (a as u8) + ((b as u8) << 1) + ((c as u8) << 2) + ((d as u8) << 3)
        }

        #[inline(never)]
        fn branchless_u16_zero(w: u16) -> u8 {
            let z: bool = w == 0;
            let nz: bool = w != 0;
            (z as u8) + ((nz as u8) << 1)
        }

        pub fn main() -> u8 {
            if opp_sign_branch(10, 20) != 0 { return 1; }
            if opp_sign_branch(-10, -20) != 0 { return 2; }
            if opp_sign_branch(-1, 0) != 1 { return 3; }
            if opp_sign_branch(0, -1) != 1 { return 4; }
            if opp_sign_branch(-32767 - 1, 32767) != 1 { return 5; }
            if same_sign_bool(-5, -1) != 1 { return 6; }
            if same_sign_bool(-5, 0) != 0 { return 7; }
            if same_sign_bool(0, 100) != 1 { return 8; }
            if branchless_u8_bools(0) != 0x01 { return 9; }
            if branchless_u8_bools(1) != 0x02 { return 10; }
            if branchless_u8_bools(5) != 0x06 { return 11; }
            if branchless_u8_bools(10) != 0x02 { return 12; }
            if branchless_u8_bools(11) != 0x0A { return 13; }
            if branchless_u8_bools(255) != 0x0A { return 14; }
            if branchless_u16_zero(0) != 0x01 { return 15; }
            if branchless_u16_zero(1) != 0x02 { return 16; }
            if branchless_u16_zero(0x0100) != 0x02 { return 17; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #548");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #548");

    let slice_fn = |name: &str| -> String {
        let header = format!("{name}:");
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != header)
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with(&format!("{name}_"))
            })
            .collect::<Vec<_>>()
            .join("\n")
    };

    let opp_asm = slice_fn("opp_sign_branch");
    assert!(
        opp_asm.contains("xor ") && opp_asm.contains("add a, a"),
        "expected fused high-byte xor + add a, a in opp_sign_branch:\n{opp_asm}"
    );
    assert!(
        !opp_asm.contains("_cmp_"),
        "expected no bool materialization label in opp_sign_branch:\n{opp_asm}"
    );

    let u8_asm = slice_fn("branchless_u8_bools");
    assert!(
        (u8_asm.contains("rla") || u8_asm.contains("sbc a, a")) && !u8_asm.contains("_cmp_"),
        "expected branchless rla/sbc lowering without _cmp_ labels in branchless_u8_bools:\n{u8_asm}"
    );

    let u16_asm = slice_fn("branchless_u16_zero");
    assert!(
        (u16_asm.contains("rla") || u16_asm.contains("sbc a, a")) && !u16_asm.contains("_cmp_"),
        "expected branchless rla/sbc lowering without _cmp_ labels in branchless_u16_zero:\n{u16_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #548 Z80 runtime failed at check {}", cpu.a);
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
fn issue860_eliminates_redundant_ld_d_a_cp_d_swaps() {
    let src = r#"
static mut G_X: u8 = 0u8;
static mut G_PAD: [u8; 32] = [0u8; 32];
static mut G_Y: u8 = 0u8;
static mut G_OUT: u8 = 0u8;

#[inline(never)]
pub fn cmp_reg_vs_mem(c: u8) -> u8 {
    if c == G_X {
        11u8
    } else {
        22u8
    }
}

#[inline(never)]
pub fn cmp_mem_vs_mem() -> u8 {
    if G_X < G_Y {
        G_OUT = 1u8;
        1u8
    } else {
        G_OUT = 2u8;
        2u8
    }
}

pub fn main() -> u8 {
    G_X = 7u8;
    G_Y = 10u8;
    let a: u8 = cmp_reg_vs_mem(7u8);
    let b: u8 = cmp_reg_vs_mem(3u8);
    let c: u8 = cmp_mem_vs_mem();
    G_X = 12u8;
    let d: u8 = cmp_mem_vs_mem();
    let mut ok: u8 = 0u8;
    if a == 11u8 && b == 22u8 { ok = ok | 1u8; }
    if c == 1u8 && d == 2u8 { ok = ok | 2u8; }
    ok
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #860");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #860");
    assert!(
        !out.asm_listing.contains("cp d"),
        "issue #860: neither reg-vs-mem nor mem-vs-mem comparison should emit `ld d, a; ...; cp d`:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("cp (hl)"),
        "issue #860: mem-vs-mem comparison should use `ld hl, ...; ld a, (...); cp (hl)`:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 3, "issue #860: Z80 VM execution must return 3");
}

#[test]
fn issue864_non_eq_cmp_mem_rhs_and_page_aligned_index_addr() {
    let src = r#"
        static mut G_LIM: u8;
        static mut G_SUM: u8;
        static mut GVRAM: [u8; 16384] @ 0xC000;

        #[inline(never)]
        fn count_below(n: u8) -> u8 {
            let mut i: u8 = 0u8;
            let mut acc: u8 = 0u8;
            while i < G_LIM {
                acc = acc +% n;
                i = i +% 1u8;
            }
            G_SUM = acc;
            acc
        }

        #[inline(never)]
        fn cmp_below_lim(x: u8) -> u8 { if x < G_LIM { 1u8 } else { 0u8 } }
        #[inline(never)]
        fn write_gvram_any(off: u16, v: u8) { GVRAM[off] = v; }
        pub fn main() -> u8 {
            G_LIM = 4u8;
            let s: u8 = count_below(3u8);
            let lt: u8 = cmp_below_lim(2u8);
            write_gvram_any(0x0042u16, 0xA5u8);
            let rd: u8 = GVRAM[0x0042u16];
            if s == 12u8 && lt == 1u8 && rd == 0xA5u8 { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #864");
    for vmir_only in [false, true] {
        let out = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                ram_base: 0x8000,
                vmir_only,
                ..CompileOptions::release()
            },
        )
        .expect("compile #864");
        let fn_asm = |lbl: &str| {
            out.asm_listing
                .split(lbl)
                .nth(1)
                .unwrap_or("")
                .split("\n\n")
                .next()
                .unwrap_or("")
        };
        let (cnt_asm, cmp_asm, wr_asm) = (
            fn_asm("\ncount_below:"),
            fn_asm("\ncmp_below_lim:"),
            fn_asm("\nwrite_gvram_any:"),
        );
        assert!(
            cnt_asm.contains("djnz ") && !cnt_asm.contains("ld d, a"),
            "issue #864:\n{cnt_asm}"
        );
        assert!(
            cmp_asm.contains("cp (hl)") && !cmp_asm.contains("ld d, a"),
            "issue #864:\n{cmp_asm}"
        );
        assert!(!wr_asm.contains("ld de, 0xC000"), "issue #864:\n{wr_asm}");
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
        assert_eq!(cpu.a, 1, "issue #864: Z80 VM execution must return 1");
    }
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
fn issue898_hoisted_global_load_preserves_cmp_branch_fusion_and_caches_reloads() {
    let src = r#"
static mut MODE: u8 = 0u8;
static mut STATE: u8 = 0u8;
static mut OUT: u8 = 0u8;

#[inline(never)]
pub fn classify() -> u8 {
    if STATE < 2u8 {
        if MODE == 2u8 {
            OUT = 10u8;
        } else {
            OUT = 20u8;
        }
    } else {
        if MODE == 3u8 {
            OUT = 30u8;
        } else {
            OUT = 40u8;
        }
    }
    OUT
}

pub fn main() -> u8 {
    STATE = 1u8;
    MODE = 2u8;
    let r1 = classify();
    STATE = 2u8;
    MODE = 3u8;
    let r2 = classify();
    if r1 == 10u8 && r2 == 30u8 { 1u8 } else { 0u8 }
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #898");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #898");
    let fn_asm = out
        .asm_listing
        .split("\nclassify:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    // Hoisted global load must be placed before the `STATE < 2` Cmp so Cmp+Branch fuses
    // directly into `cp 0x02; jr nc/c` without materializing a boolean via `sbc a, a`.
    assert!(
        !fn_asm.contains("sbc a, a"),
        "issue #898: hoisted LoadPtr must not break Cmp+Branch fusion into sbc a, a:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #898: Z80 VM execution must return 1");
}

#[test]
fn issue935_u16_small_const_cmp_preserves_hl_without_sbc_spill() {
    let src = r#"
struct Ball {
    pad: [u8; 10],
    y_px: u16,
    hit: u8,
}

static mut BALL: Ball = Ball {
    pad: [0u8; 10],
    y_px: 0u16,
    hit: 0u8,
};

#[inline(never)]
pub fn collide_walls(b: &mut Ball) {
    let by: u16 = b.y_px;
    if by < 98u16 {
        return;
    }
    if (by -% 264u16) <= 87u16 {
        b.hit = 1u8;
        return;
    }
    if by >= 240u16 && (by -% 240u16) < 176u16 {
        b.hit = 2u8;
    }
}

pub fn main() -> u8 {
    BALL.y_px = 50u16;
    BALL.hit = 0u8;
    collide_walls(&mut BALL);
    let h0 = BALL.hit;

    BALL.y_px = 300u16;
    BALL.hit = 0u8;
    collide_walls(&mut BALL);
    let h1 = BALL.hit;

    BALL.y_px = 400u16;
    BALL.hit = 0u8;
    collide_walls(&mut BALL);
    let h2 = BALL.hit;

    BALL.y_px = 200u16;
    BALL.hit = 0u8;
    collide_walls(&mut BALL);
    let h3 = BALL.hit;

    if h0 == 0u8 && h1 == 1u8 && h2 == 2u8 && h3 == 0u8 {
        1u8
    } else {
        0u8
    }
}
"#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #935");
        prog.opt_goal = goal;
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .expect("z80 #935");
        let fn_asm = out
            .asm_listing
            .split("\ncollide_walls:\n")
            .nth(1)
            .unwrap()
            .split("\n\n")
            .next()
            .unwrap();
        if goal == aun_ir::OptGoal::Speed {
            assert!(
                !fn_asm.contains("sbc hl, de"),
                "issue #935 (Speed): u16 < K (K < 256) should use non-destructive H==0 && L<K instead of sbc hl, de:\n{fn_asm}"
            );
        }
        // Only the pointer to the result may wait in RAM.
        let spills = fn_asm.lines().filter(|l| l.contains("ld (__aun_ram"));
        assert!(
            spills.clone().count() <= 1 && fn_asm.matches("ld d, (hl)").count() <= 1,
            "issue #935 ({goal:?}): by should stay live across compares without spilling to __aun_ram:\n{fn_asm}"
        );
        assert!(
            fn_asm.contains("cp 0x62") && fn_asm.contains("cp 0x58") && fn_asm.contains("cp 0xF0"),
            "issue #935 ({goal:?}): expected cp 0x62 (<98), cp 0x58 (<=87), and cp 0xF0 (>=240):\n{fn_asm}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
        assert_eq!(
            cpu.a, 1,
            "issue #935 ({goal:?}): Z80 VM execution must return 1"
        );
    }
}

#[test]
fn issue947_hot_u16_range_check_uses_h_zero_split_even_when_hl_dead() {
    let src = r#"
#[inline(never)]
#[hot]
fn in_band_hot(y: u16) -> u8 {
    let d: u16 = y -% 228u16;
    if d < 49u16 {
        return 1u8;
    }
    return 0u8;
}

#[inline(never)]
fn in_band_size(y: u16) -> u8 {
    let d: u16 = y -% 228u16;
    if d < 49u16 {
        return 1u8;
    }
    return 0u8;
}

pub fn main() -> u8 {
    let a: u8 = in_band_hot(227u16);
    let b: u8 = in_band_hot(228u16);
    let c: u8 = in_band_hot(276u16);
    let d: u8 = in_band_hot(277u16);
    let e: u8 = in_band_size(250u16);
    a +% (b << 1u8) +% (c << 2u8) +% (d << 3u8) +% (e << 4u8)
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #947");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #947");

    let hot_asm = out
        .asm_listing
        .split("\nin_band_hot:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        hot_asm.contains("ld a, h\n    or a")
            && hot_asm.contains("cp 0x31")
            && !hot_asm.contains("sbc hl, de"),
        "issue #947: #[hot] u16 < 49 must emit H==0 split compare even when HL is dead:\n{hot_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    // a=0, b=1 (2), c=1 (4), d=0, e=1 (16) -> 22
    assert_eq!(cpu.a, 22u8);
}
