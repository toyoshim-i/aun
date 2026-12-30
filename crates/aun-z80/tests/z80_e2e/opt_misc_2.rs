use super::*;

#[test]
fn z80_e2e_phase3_range_annotations_casts_and_vrp() {
    let src = r#"
        type Vol = u8 in 0..=15;
        pub fn clamp_vol(x: u16) -> u8 {
            let v: Vol = x as| _;
            v
        }
        pub fn wrap_pow2(x: u8) -> u8 {
            let v: Vol = x as% _;
            v
        }
        pub fn wrap_ten(x: u8) -> u8 {
            let v: u8 in 0..=9 = x as% _;
            v
        }
        pub fn wrap_signed(x: i8) -> i8 {
            let v: i8 in -3..=3 = x as% _;
            v
        }
        pub fn checked_vol(x: u8) -> u8 {
            let v: Vol = x as! _;
            v & 15u8
        }
        pub fn ranged_param_vrp(v: Vol) -> u8 {
            v & 15u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out_rel = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile");
    // In release, ranged_param_vrp receives a callee-entry assert that VRP uses to fold `v & 15u8`!
    let rpv = out_rel
        .asm_listing
        .split("\nranged_param_vrp:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !rpv.contains("and 0x0F") && !rpv.contains("and 15"),
        "ranged_param_vrp should fold redundant `v & 15u8` via VRP in release:\n{rpv}"
    );
    // Power-of-two `as% Vol` should lower to `and 0x0F` without division/remainder!
    let wp2 = out_rel
        .asm_listing
        .split("\nwrap_pow2:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !wp2.contains("__aun_udiv"),
        "wrap_pow2 must use bitwise mask, not division:\n{wp2}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram
        [out_rel.code_origin as usize..out_rel.code_origin as usize + out_rel.resident_bin.len()]
        .copy_from_slice(&out_rel.resident_bin);
    for &(x, exp) in &[
        (0u16, 0u8),
        (7, 7),
        (15, 15),
        (16, 15),
        (300, 15),
        (65535, 15),
    ] {
        cpu.call(&mut hal, out_rel.symbols["clamp_vol"], x, 100_000);
        assert_eq!(cpu.a, exp, "clamp_vol({x})");
    }
    for x in [0u8, 1, 15, 16, 31, 255] {
        cpu.a = x;
        cpu.call(
            &mut hal,
            out_rel.symbols["wrap_pow2"],
            u16::from(x),
            100_000,
        );
        assert_eq!(cpu.a, x & 15, "wrap_pow2({x})");
        cpu.a = x;
        cpu.call(&mut hal, out_rel.symbols["wrap_ten"], u16::from(x), 100_000);
        assert_eq!(cpu.a, x % 10, "wrap_ten({x})");
    }
    for x in [-10i8, -4, -3, -1, 0, 1, 3, 4, 10] {
        cpu.a = x as u8;
        cpu.call(
            &mut hal,
            out_rel.symbols["wrap_signed"],
            u16::from(x as u8),
            100_000,
        );
        let expected = ((i16::from(x) + 3).rem_euclid(7) - 3) as i8;
        assert_eq!(cpu.a as i8, expected, "wrap_signed({x})");
    }
    for x in 0u8..=15 {
        cpu.a = x;
        cpu.call(
            &mut hal,
            out_rel.symbols["checked_vol"],
            u16::from(x),
            100_000,
        );
        assert_eq!(cpu.a, x, "checked_vol({x})");
        cpu.a = x;
        cpu.call(
            &mut hal,
            out_rel.symbols["ranged_param_vrp"],
            u16::from(x),
            100_000,
        );
        assert_eq!(cpu.a, x, "ranged_param_vrp({x})");
    }

    // In debug mode, out-of-range inputs to `checked_vol` and `ranged_param_vrp` must trap!
    let out_dbg = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::debug())
        .expect("z80 debug compile");
    for name in ["checked_vol", "ranged_param_vrp"] {
        let mut cpu = Z80::new();
        cpu.ram[out_dbg.code_origin as usize
            ..out_dbg.code_origin as usize + out_dbg.resident_bin.len()]
            .copy_from_slice(&out_dbg.resident_bin);
        cpu.sp = 0xF000;
        cpu.push16(0xFFFF);
        cpu.a = 16;
        cpu.pc = out_dbg.symbols[name];
        while !cpu.halted && cpu.pc != out_dbg.symbols["__aun_panic"] {
            assert!(cpu.steps < 100_000);
            cpu.step(&mut hal);
        }
        assert!(!cpu.halted, "debug {name}(16) must trap");
        assert_eq!(cpu.a, aun_ir::PanicCode::AssertionFailed as u8);
    }
}

#[test]
fn z80_e2e_issue144_repeat_literal_inline_always_and_const_field_index() {
    // #144:
    // 1. `V.line = [b' '; 44]` fills `V.line` in place (single ldir, no 44-byte temp).
    // 2. `#[inline(always)]` is honored even inside a large caller.
    // 3. `TVRAM[row].attr[0u8] = 36u8` folds the constant index into the `+0x50` field offset.
    let mut big_body = String::new();
    for k in 0..45u16 {
        big_body.push_str(&format!(
            "acc = acc +% (if outside(v +% {k}u16, &WIN) {{ 1u16 }} else {{ 2u16 }});\n"
        ));
    }
    let src = format!(
        r#"
        struct View {{ line: [u8; 44], x: u8 }}
        static mut V: View;

        struct TimerWin {{ lo: u16, hi: u16 }}
        const WIN: TimerWin = TimerWin {{ lo: 10u16, hi: 20u16 }};

        struct TvRow {{ left: [u8; 36], hud: [u8; 44], attr: [u8; 40] }}
        static mut TVRAM: [TvRow; 4] @ 0xD000u16;

        pub fn blank_rep() -> u8 {{
            V.line = [b' '; 44];
            V.line[0u8] +% V.line[43u8]
        }}

        #[inline(always)]
        fn outside(v: u16, w: &TimerWin) -> bool {{
            v < w.lo || v > w.hi
        }}

        pub fn big_caller(v: u16) -> u16 {{
            let mut acc: u16 = 0u16;
            {big_body}
            acc
        }}

        pub fn flush_attr(row: u8) -> u8 {{
            TVRAM[row].attr[0u8] = 36u8;
            TVRAM[row].attr[0u8]
        }}
    "#
    );
    let prog = aun_front::compile_str(0, &src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    // 1. blank_rep: only 1 ldir (in-place fill), no 44-byte temp copy
    let blank_body = out
        .asm_listing
        .split("blank_rep:\n")
        .nth(1)
        .expect("blank_rep")
        .split("\n\n")
        .next()
        .unwrap();
    assert_eq!(
        blank_body.matches("ldir").count(),
        1,
        "blank_rep should fill V.line in place with 1 ldir:\n{blank_body}"
    );

    // 2. big_caller: `outside` is inlined everywhere (no `call outside`)
    let big_body_asm = out
        .asm_listing
        .split("big_caller:\n")
        .nth(1)
        .expect("big_caller")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !big_body_asm.contains("call outside"),
        "#[inline(always)] must be honored in large callers:\n{big_body_asm}"
    );

    // 3. flush_attr: constant attr[0] folds into +0x50 with no runtime zero-index add
    let flush_body = out
        .asm_listing
        .split("flush_attr:\n")
        .nth(1)
        .expect("flush_attr")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !flush_body.contains("ld h, 0x00\n    add hl, de"),
        "TVRAM[row].attr[0] should fold constant index into field offset:\n{flush_body}"
    );

    // Runtime verification
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["blank_rep"], 0, 50_000);
    assert_eq!(cpu.a, b' '.wrapping_add(b' '));
    cpu.a = 2;
    cpu.call(&mut hal, out.symbols["flush_attr"], 0, 50_000);
    assert_eq!(cpu.a, 36);
    assert_eq!(cpu.ram[0xD000 + 2 * 120 + 80], 36);
}

#[test]
fn z80_e2e_issue166_inlined_bool_and_chain_threads_to_short_circuit_branches() {
    let helper_src = r#"
        struct Toc { magic: [u8; 4], n: u8 }
        static mut TOC: Toc @ 0xC000;
        static mut OUT: u8;

        #[inline]
        fn valid() -> bool {
            TOC.magic[0] == 0x42u8
                && TOC.magic[1] == 0x38u8
                && TOC.magic[2] == 0x38u8
                && TOC.magic[3] == 0x54u8
        }

        pub fn main() {
            if valid() {
                OUT = TOC.n;
            }
        }
    "#;
    let inline_src = r#"
        struct Toc { magic: [u8; 4], n: u8 }
        static mut TOC: Toc @ 0xC000;
        static mut OUT: u8;

        pub fn main() {
            if TOC.magic[0] == 0x42u8
                && TOC.magic[1] == 0x38u8
                && TOC.magic[2] == 0x38u8
                && TOC.magic[3] == 0x54u8
            {
                OUT = TOC.n;
            }
        }
    "#;
    let mut helper_prog = aun_front::compile_str(0, helper_src).expect("helper front");
    helper_prog.opt_goal = aun_ir::OptGoal::Size;
    let mut inline_prog = aun_front::compile_str(0, inline_src).expect("inline front");
    inline_prog.opt_goal = aun_ir::OptGoal::Size;

    let helper_out = aun_z80::compile_z80_with_options(
        &helper_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("helper compile");
    let inline_out = aun_z80::compile_z80_with_options(
        &inline_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("inline compile");

    assert_eq!(
        helper_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        "inlined bool && helper ({} B) should match inline condition ({} B):\n--- helper ---\n{}\n--- inline ---\n{}",
        helper_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        helper_out.asm_listing,
        inline_out.asm_listing
    );
    let main_asm = helper_out
        .asm_listing
        .split("__aun_startup_init:")
        .next()
        .unwrap_or(&helper_out.asm_listing);
    assert!(
        !main_asm.contains("or a"),
        "inlined bool && helper must not materialize/re-test 0/1 flags:\n{}",
        helper_out.asm_listing
    );

    // Also verify `if !valid()` and array `==` inside `#[inline] fn valid() -> bool` (#166 + #168).
    let arr_helper_src = r#"
        struct Toc { magic: [u8; 4], n: u8 }
        static mut TOC: Toc @ 0xC000;
        static mut OUT: u8;

        #[inline]
        fn valid() -> bool {
            TOC.magic == [0x42u8, 0x38u8, 0x38u8, 0x54u8]
        }

        pub fn main() {
            if valid() {
                OUT = TOC.n;
            }
        }
    "#;
    let mut arr_prog = aun_front::compile_str(0, arr_helper_src).expect("arr helper front");
    arr_prog.opt_goal = aun_ir::OptGoal::Size;
    let arr_out = aun_z80::compile_z80_with_options(
        &arr_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("arr helper compile");
    assert_eq!(
        arr_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        "inlined array == helper ({} B) should match inline condition ({} B):\n{}",
        arr_out.resident_bin.len(),
        inline_out.resident_bin.len(),
        arr_out.asm_listing
    );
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
fn z80_e2e_issue178_saturating_cast_matches_if_chain_size() {
    let src = r#"
        struct Ball {
            vx: i16,
            vy: i16,
        }
        static mut N: u8 = 0u8;
        static mut T: u16 = 0u16;
        static mut V: i16 = 0i16;
        static mut B: Ball = Ball { vx: 0i16, vy: 0i16 };

        pub fn s_if() -> u8 {
            let s: u8 = N;
            if s >= 6u8 { 5u8 } else if s > 0u8 { s } else { 1u8 }
        }
        pub fn s_as() -> u8 in 1..=5 {
            N as| u8 in 1..=5
        }

        pub fn p_if() -> u8 {
            let r: u16 = T / 60u16;
            if r >= 100u16 { 100u8 } else { r as u8 }
        }
        pub fn p_as() -> u8 {
            let r: u16 = T / 60u16;
            let p: u8 in 0..=100 = r as| u8 in 0..=100;
            p
        }

        pub fn v_if() {
            if V > 310i16 { V = 310i16; }
        }
        pub fn v_as() {
            V = V as| i16 in -32768..=310;
        }

        pub fn b_if(b: &mut Ball) {
            if b.vy > 310i16 { b.vy = 310i16; }
        }
        pub fn b_as(b: &mut Ball) {
            b.vy = b.vy as| i16 in -32768..=310;
        }

        pub fn main() -> u8 {
            // Exercise all functions so none are DCE'd.
            N = 0u8;
            if s_as() != s_if() || s_as() != 1u8 { return 1u8; }
            N = 3u8;
            if s_as() != s_if() || s_as() != 3u8 { return 2u8; }
            N = 9u8;
            if s_as() != s_if() || s_as() != 5u8 { return 3u8; }

            T = 5940u16; // 99
            if p_as() != p_if() || p_as() != 99u8 { return 4u8; }
            T = 6000u16; // 100
            if p_as() != p_if() || p_as() != 100u8 { return 5u8; }
            T = 9000u16; // 150 -> 100
            if p_as() != p_if() || p_as() != 100u8 { return 6u8; }

            V = 309i16; v_as();
            if V != 309i16 { return 7u8; }
            V = 311i16; v_as();
            if V != 310i16 { return 8u8; }
            V = -1000i16; v_if();
            if V != -1000i16 { return 9u8; }

            B.vy = 309i16; b_as(&mut B);
            if B.vy != 309i16 { return 10u8; }
            B.vy = 500i16; b_as(&mut B);
            if B.vy != 310i16 { return 11u8; }
            B.vy = 500i16; b_if(&mut B);
            if B.vy != 310i16 { return 12u8; }

            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #178");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #178");

    let code_end = out.code_origin as usize + out.resident_bin.len();
    let mut fn_starts: Vec<(usize, String)> = out
        .symbols
        .iter()
        .filter(|(k, v)| {
            let a = **v as usize;
            a >= out.code_origin as usize
                && a < code_end
                && !k.contains("_bb")
                && !k.contains("_cmp_")
                && !k.contains("_tail")
        })
        .map(|(k, v)| (*v as usize, k.clone()))
        .collect();
    fn_starts.sort_by_key(|(addr, _)| *addr);
    let fn_size = |name: &str| -> usize {
        let idx = fn_starts
            .iter()
            .position(|(_, k)| k == name)
            .unwrap_or_else(|| panic!("missing symbol {name}"));
        let start = fn_starts[idx].0;
        let end = fn_starts
            .iter()
            .skip(idx + 1)
            .find(|(a, _)| *a > start)
            .map(|(a, _)| *a)
            .unwrap_or(code_end);
        end - start
    };
    let s_if_sz = fn_size("s_if");
    let s_as_sz = fn_size("s_as");
    let p_if_sz = fn_size("p_if");
    let p_as_sz = fn_size("p_as");
    let v_if_sz = fn_size("v_if");
    let v_as_sz = fn_size("v_as");
    let b_if_sz = fn_size("b_if");
    let b_as_sz = fn_size("b_as");

    assert!(
        s_as_sz <= s_if_sz,
        "issue #178 (1): s_as ({s_as_sz} B) should be <= s_if ({s_if_sz} B):\n{}",
        out.asm_listing
    );
    assert!(
        p_as_sz <= p_if_sz,
        "issue #178 (2): p_as ({p_as_sz} B) should be <= p_if ({p_if_sz} B):\n{}",
        out.asm_listing
    );
    assert!(
        v_as_sz <= v_if_sz,
        "issue #178 (3a): v_as ({v_as_sz} B) should be <= v_if ({v_if_sz} B):\n{}",
        out.asm_listing
    );
    assert!(
        b_as_sz <= b_if_sz,
        "issue #178 (3b): b_as ({b_as_sz} B) should be <= b_if ({b_if_sz} B):\n{}",
        out.asm_listing
    );

    // Runtime verification on Z80.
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #178");
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.a, 0,
        "issue #178 runtime check failed at step {}",
        cpu.a
    );
}

#[test]
fn z80_e2e_granular_assert_and_range_checks_in_release() {
    let src = r#"
        pub fn check_user(x: u8) -> u8 {
            assert!(x < 10u8);
            x
        }
        pub fn check_ranged(x: u8 in 0..=2) -> u8 {
            x
        }
        pub fn main() -> u8 {
            check_user(1u8) + check_ranged(2u8)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile granular checks");

    let extract_fn = |asm: &str, name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        for line in asm.lines() {
            if line == format!("{name}:") {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&format!("{name}_"))
                    && line.ends_with(':')
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };

    // 1. --release default: both stripped.
    let out_none = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("release default");
    assert!(!extract_fn(&out_none.asm_listing, "check_user").contains("__aun_panic"));
    assert!(!extract_fn(&out_none.asm_listing, "check_ranged").contains("__aun_panic"));

    // 2. --release + check_asserts only: user assert kept, range check stripped.
    let out_assert = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            check_asserts: true,
            ..CompileOptions::release()
        },
    )
    .expect("release + check_asserts");
    assert!(extract_fn(&out_assert.asm_listing, "check_user").contains("__aun_panic"));
    assert!(!extract_fn(&out_assert.asm_listing, "check_ranged").contains("__aun_panic"));

    // 3. --release + check_range only: range check kept, user assert stripped.
    let out_range = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            check_range: true,
            ..CompileOptions::release()
        },
    )
    .expect("release + check_range");
    assert!(!extract_fn(&out_range.asm_listing, "check_user").contains("__aun_panic"));
    assert!(extract_fn(&out_range.asm_listing, "check_ranged").contains("__aun_panic"));

    // 4. --release + both: both kept.
    let out_both = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            check_asserts: true,
            check_range: true,
            ..CompileOptions::release()
        },
    )
    .expect("release + check_asserts + check_range");
    assert!(extract_fn(&out_both.asm_listing, "check_user").contains("__aun_panic"));
    assert!(extract_fn(&out_both.asm_listing, "check_ranged").contains("__aun_panic"));
}

#[test]
fn z80_e2e_issue187_const_table_reads_load_immediately_without_addr_spill() {
    let src = r#"
        const SX: [u8; 9] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8, 70u8, 80u8, 90u8];
        const SY: [u8; 9] = [11u8, 21u8, 31u8, 41u8, 51u8, 61u8, 71u8, 81u8, 91u8];
        const TX: [u8; 9] = [12u8, 22u8, 32u8, 42u8, 52u8, 62u8, 72u8, 82u8, 92u8];

        static mut OUT: u8 = 0u8;

        #[inline(never)]
        fn aim(sx: u8, tx: u8, lim: i8) -> i8 {
            (((tx as i16) -% (sx as i16)) >> 5i16) as i8 +% lim
        }
        #[inline(never)]
        fn spawn(kind: u8, sx: u8, sy: u8, vx: i8, vy: i8, tmr: u8) {
            OUT = kind +% sx +% sy +% (vx as u8) +% (vy as u8) +% tmr;
        }

        pub fn spawn_sword(p_idx: u8, lock_f: u8) {
            let pi: u16 = p_idx as u16;
            let sx: u8 = SX[pi];
            let sy: u8 = SY[pi];
            spawn(2u8, sx, sy, aim(sx, TX[pi], 3i8), 3i8, lock_f);
        }

        pub fn main() -> u8 {
            spawn_sword(3u8, 7u8);
            OUT
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #187");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #187");

    // Extract spawn_sword body and verify no 16-bit address spill (`ld (__aun_ram + ...), hl`).
    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "spawn_sword:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("spawn_sword_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    let hl_spills = fn_asm
        .lines()
        .filter(|l| l.contains("ld (__aun_ram +") && l.ends_with(", hl"))
        .count();
    assert_eq!(
        hl_spills, 0,
        "issue #187: spawn_sword should not spill 16-bit index/element addresses to RAM:\n{fn_asm}"
    );

    // Runtime verification.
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #187");
        cpu.step(&mut hal);
    }
    // SX[3]=40, SY[3]=41, TX[3]=42 -> aim(40,42,3) = ((42-40)>>5)+3 = 3 -> OUT = 2+40+41+3+3+7 = 96
    assert_eq!(cpu.a, 96, "issue #187 runtime mismatch");
}

#[test]
fn z80_e2e_issue194_zero_hi_reg_reuse_and_no_spilled_u16_table_iv() {
    let src = r#"
        const LUT_A: [u16; 16] = [
            10u16, 20u16, 30u16, 40u16, 50u16, 60u16, 70u16, 80u16,
            90u16, 100u16, 110u16, 120u16, 130u16, 140u16, 150u16, 160u16,
        ];
        const LUT_B: [u16; 16] = [
            1u16, 2u16, 3u16, 4u16, 5u16, 6u16, 7u16, 8u16,
            9u16, 10u16, 11u16, 12u16, 13u16, 14u16, 15u16, 16u16,
        ];
        const POS_X: [u8; 6] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8];
        const POS_Y: [u16; 6] = [100u16, 200u16, 300u16, 400u16, 500u16, 600u16];

        pub struct Cap { a: u8, b: u8, c: u8, d: u8, e: u8 }
        static mut CAPS: [Cap; 6] = [
            Cap { a: 1u8, b: 2u8, c: 3u8, d: 4u8, e: 5u8 },
            Cap { a: 2u8, b: 3u8, c: 4u8, d: 5u8, e: 6u8 },
            Cap { a: 3u8, b: 4u8, c: 5u8, d: 6u8, e: 7u8 },
            Cap { a: 4u8, b: 5u8, c: 6u8, d: 7u8, e: 8u8 },
            Cap { a: 5u8, b: 6u8, c: 7u8, d: 8u8, e: 9u8 },
            Cap { a: 6u8, b: 7u8, c: 8u8, d: 9u8, e: 10u8 },
        ];

        #[inline(never)]
        pub fn multi_lut(ang: u8) -> u16 {
            let idx: u16 = (ang & 0x0Fu8) as u16;
            let mut acc: u16 = LUT_A[idx] +% LUT_B[idx];
            if ang != 0u8 {
                acc = acc +% LUT_A[idx] +% LUT_B[idx];
            }
            acc
        }

        #[inline(never)]
        fn clobber_bc_cold(n: u16) -> u16 {
            let mut s: u16 = n;
            for i in 0u8..4u8 {
                s = s +% LUT_A[i as u16];
            }
            s
        }

        #[inline(never)]
        pub fn multi_lut_hoist(a: u8, b: u8, c: u8) -> u16 {
            if a == 255u8 {
                return clobber_bc_cold(b as u16);
            }
            let i0: u16 = (a & 0x03u8) as u16;
            let i1: u16 = (b & 0x03u8) as u16;
            let i2: u16 = (c & 0x03u8) as u16;
            (POS_X[i0] as u16) +% LUT_A[i1] +% LUT_B[i2]
        }

        #[inline(never)]
        pub fn capsule_sum(ball: &mut Cap) -> u16 {
            let mut acc: u16 = ball.a as u16;
            for i in 0u8..6u8 {
                let x: u8 = POS_X[i];
                let y: u16 = POS_Y[i];
                let c: u8 = CAPS[i].e;
                acc = acc +% (x as u16) +% y +% (c as u16);
            }
            acc
        }

        pub fn main() -> u8 {
            let mut s: u16 = 0u16;
            for k in 0u8..2u8 {
                s = s +% multi_lut(2u8 +% k);
            }
            // multi_lut(2): 2*(30+3)=66; multi_lut(3): 2*(40+4)=88 -> 154
            if s != 154u16 { return 1u8; }
            // multi_lut_hoist(2, 2, 3): POS_X[2](30) + LUT_A[2](30) + LUT_B[3](4) = 64
            if multi_lut_hoist(2u8, 2u8, 3u8) != 64u16 { return 3u8; }
            // capsule_sum(&mut CAPS[0]): 1 + (10+20+30+40+50+60=210) + (100+..+600=2100) + (5+6+7+8+9+10=45) = 2356
            if capsule_sum(&mut CAPS[0]) != 2356u16 { return 2u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #194");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #194");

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

    let lut_asm = extract_fn("multi_lut_hoist");
    assert!(
        (lut_asm.contains("ld b, 0x00") && lut_asm.contains("ld h, b"))
            || (!lut_asm.contains("__aun_ram") && lut_asm.contains("add hl, hl")),
        "issue #194: multi_lut_hoist must hoist `ld b, 0` or keep all LUT indices register-resident with zero RAM spills:\n{lut_asm}"
    );

    let cap_asm = extract_fn("capsule_sum");
    assert!(
        !cap_asm.contains("inc hl\n    inc hl"),
        "issue #194: capsule_sum must not spill POS_Y[i] as a 2-byte stepped pointer IV in RAM:\n{cap_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #194");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #194 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue197_bool_and_chain_head_fuses_branch() {
    let src = r#"
        pub struct St {
            armor_broken: u8,
            core_grace: u8,
            orbs: u8,
            unlocked: bool,
            elle: u8,
            noel: u8,
            last: u8,
        }
        static mut S: St = St {
            armor_broken: 0u8,
            core_grace: 0u8,
            orbs: 0u8,
            unlocked: false,
            elle: 0u8,
            noel: 0u8,
            last: 0u8,
        };

        #[inline(never)]
        fn orbs_alive() -> bool { S.orbs != 0u8 }

        #[inline(never)]
        pub fn sync_unlock() {
            S.unlocked = S.armor_broken != 0u8 && S.core_grace == 0u8 && !orbs_alive();
        }

        #[inline(never)]
        pub fn damage(force: u8, side: u8) -> u8 {
            let both: bool = S.elle == 0u8 && S.noel == 0u8;
            let synchro: bool = force == 0u8 && both && S.last != 0u8 && S.last != side;
            if force > 0u8 { force } else if synchro { 2u8 } else { 1u8 }
        }

        pub fn main() -> u8 {
            // Case 1: armor_broken = 0 -> unlocked = false
            sync_unlock();
            if S.unlocked { return 1u8; }
            // Case 2: armor_broken = 1, core_grace = 0, orbs = 0 -> unlocked = true
            S.armor_broken = 1u8;
            sync_unlock();
            if !S.unlocked { return 2u8; }
            // Case 3: orbs = 2 -> unlocked = false
            S.orbs = 2u8;
            sync_unlock();
            if S.unlocked { return 3u8; }
            // Case 4: damage with force=5 -> 5
            if damage(5u8, 1u8) != 5u8 { return 4u8; }
            // Case 5: damage with force=0, elle=0, noel=0, last=2, side=1 -> synchro=true -> 2
            S.last = 2u8;
            if damage(0u8, 1u8) != 2u8 { return 5u8; }
            // Case 6: damage with side == last -> synchro=false -> 1
            if damage(0u8, 2u8) != 1u8 { return 6u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #197");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #197");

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

    let sync_asm = extract_fn("sync_unlock");
    assert!(
        !sync_asm.contains("_cmp_"),
        "issue #197: sync_unlock must not materialize 0/1 and re-test in && chain:\n{sync_asm}"
    );
    let dmg_asm = extract_fn("damage");
    assert!(
        !dmg_asm.contains("damage_cmp_0:\n    or a")
            && !dmg_asm.contains("damage_cmp_1:\n    or a")
            && !dmg_asm.contains("damage_cmp_2:\n    or a"),
        "issue #197: damage must not materialize 0/1 and immediately re-test in && chain:\n{dmg_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #197");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #197 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue199_narrowing_extern_clobbers_monotonic_and_no_adj_store_reload() {
    let make_src = |clobbers: &str| {
        format!(
            r#"
        struct Cap {{
            fever_active: u8,
        }}
        struct S4State {{
            storm_tmr: u16,
            anim_tick: u8,
            mat_sy: [u8; 4],
            mat_hit: [u8; 4],
            pet_cd: [u8; 4],
            pet_vx: [i8; 4],
            pet_vy: [i8; 4],
            pet_sx: [u8; 4],
            pet_sy: [u8; 4],
        }}
        static mut G_CAP: Cap = Cap {{ fever_active: 0u8 }};
        static mut S4_STATE: S4State = S4State {{
            storm_tmr: 0u16,
            anim_tick: 0u8,
            mat_sy: [0u8; 4],
            mat_hit: [0u8; 4],
            pet_cd: [0u8; 4],
            pet_vx: [0i8; 4],
            pet_vy: [0i8; 4],
            pet_sx: [0u8; 4],
            pet_sy: [0u8; 4],
        }};

        extern "asm" {{
            fn _physics_rand16() -> u16 in de @ 0x4000 clobbers({clobbers});
        }}

        pub fn s4_step_ambient() {{
            let storm: bool = G_CAP.fever_active != 0u8 || S4_STATE.storm_tmr > 0u16;
            let t_base: u8 = if storm {{ S4_STATE.anim_tick << 1u8 }} else {{ S4_STATE.anim_tick }};
            for i in 0u8..4u8 {{
                let st: u8 = t_base +% (i *% 5u8);
                S4_STATE.mat_sy[i] = (((st >> 3u8) *% 5u8) +% (i *% 3u8)) & 15u8;
                if S4_STATE.mat_hit[i] > 0u8 {{ S4_STATE.mat_hit[i] = S4_STATE.mat_hit[i] -% 1u8; }}
                if S4_STATE.pet_cd[i] > 0u8 {{ S4_STATE.pet_cd[i] = S4_STATE.pet_cd[i] -% 1u8; }}
                let sway: i8 = if ((S4_STATE.anim_tick +% (i << 1u8)) & 8u8) != 0u8 {{ 2i8 }} else {{ -2i8 }};
                let mut dvx: i8 = S4_STATE.pet_vx[i] + sway;
                let mut dvy: i8 = S4_STATE.pet_vy[i];
                if storm {{
                    dvx = dvx << 1i8;
                    dvy = dvy << 1i8;
                }}
                let mut nx: i16 = (S4_STATE.pet_sx[i] as i16) +% (dvx as i16);
                let mut ny: i16 = (S4_STATE.pet_sy[i] as i16) +% (dvy as i16);
                if ny >= 194i16 || nx < 26i16 || nx > 244i16 {{
                    let r: u16 = _physics_rand16();
                    nx = 72i16 +% ((r & 0x7Fu16) as i16);
                    ny = 10i16 +% (((r >> 8u16) & 7u16) as i16);
                    S4_STATE.pet_vx[i] = 0i8;
                    S4_STATE.pet_vy[i] = 2i8;
                }} else {{
                    if S4_STATE.pet_vx[i] > 1i8 {{ S4_STATE.pet_vx[i] = S4_STATE.pet_vx[i] - 2i8; }}
                    else if S4_STATE.pet_vx[i] < -1i8 {{ S4_STATE.pet_vx[i] = S4_STATE.pet_vx[i] + 2i8; }}
                    else {{ S4_STATE.pet_vx[i] = 0i8; }}
                    if S4_STATE.pet_vy[i] < 2i8 {{ S4_STATE.pet_vy[i] = S4_STATE.pet_vy[i] + 2i8; }}
                }}
                S4_STATE.pet_sx[i] = nx as u8;
                S4_STATE.pet_sy[i] = ny as u8;
            }}
        }}

        pub fn main() -> u8 {{
            G_CAP.fever_active = 1u8;
            S4_STATE.anim_tick = 4u8;
            S4_STATE.pet_sx[0] = 100u8;
            S4_STATE.pet_sy[0] = 50u8;
            S4_STATE.pet_vx[0] = 3i8;
            S4_STATE.pet_vy[0] = 1i8;
            S4_STATE.pet_sx[1] = 250u8;
            S4_STATE.pet_sy[1] = 50u8;
            s4_step_ambient();
            if S4_STATE.pet_sx[0] != 102u8 {{ return 1u8; }}
            if S4_STATE.pet_sy[0] != 52u8 {{ return 2u8; }}
            if S4_STATE.pet_vx[0] != 1i8 {{ return 3u8; }}
            if S4_STATE.pet_vy[0] != 3i8 {{ return 4u8; }}
            if S4_STATE.pet_sx[1] != 107u8 {{ return 5u8; }}
            if S4_STATE.pet_sy[1] != 15u8 {{ return 6u8; }}
            0u8
        }}
        "#
        )
    };

    let has_adj_store_reload = |asm: &str| -> Option<String> {
        let mut prev: Option<&str> = None;
        for line in asm.lines() {
            let t = line.trim();
            if t.is_empty() || t.starts_with(';') {
                continue;
            }
            if let Some(p) = prev
                && let Some(slot) = p.strip_prefix("ld (").and_then(|s| s.strip_suffix("), a"))
                && t == format!("ld a, ({slot})")
            {
                return Some(format!("{p}\n{t}"));
            }
            prev = Some(t);
        }
        None
    };

    let broad_src = make_src("A, B, C, D, E, H, L, F");
    let narrow_src = make_src("A, D, E, H, L, F");

    let broad_prog = aun_front::compile_str(0, &broad_src).expect("broad front");
    let narrow_prog = aun_front::compile_str(0, &narrow_src).expect("narrow front");

    let opts = CompileOptions::release();
    let broad_out =
        aun_z80::compile_z80_with_options(&broad_prog, &[], opts.clone()).expect("broad compile");
    let narrow_out =
        aun_z80::compile_z80_with_options(&narrow_prog, &[], opts).expect("narrow compile");

    assert!(
        has_adj_store_reload(&broad_out.asm_listing).is_none(),
        "issue #199: broad asm has adjacent store+reload: {:?}\n{}",
        has_adj_store_reload(&broad_out.asm_listing),
        broad_out.asm_listing
    );
    assert!(
        has_adj_store_reload(&narrow_out.asm_listing).is_none(),
        "issue #199: narrow asm has adjacent store+reload: {:?}\n{}",
        has_adj_store_reload(&narrow_out.asm_listing),
        narrow_out.asm_listing
    );
    // Allow a tiny (<= 6 B) trade-off margin when narrowing clobbers lets an outer OSR IV
    // claim B alongside the newly available E register (#250).
    assert!(
        narrow_out.resident_bin.len() <= broad_out.resident_bin.len() + 6,
        "issue #199: narrowing _physics_rand16 clobbers grew binary from {} B to {} B\n--- BROAD ---\n{}\n--- NARROW ---\n{}",
        broad_out.resident_bin.len(),
        narrow_out.resident_bin.len(),
        broad_out.asm_listing,
        narrow_out.asm_listing
    );

    for (label, out) in [("broad", &broad_out), ("narrow", &narrow_out)] {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        // Stub _physics_rand16 at 0x4000: ld de, 0x0523; ret (0x11, 0x23, 0x05, 0xC9)
        cpu.write8(0x4000, 0x11);
        cpu.write8(0x4001, 0x23);
        cpu.write8(0x4002, 0x05);
        cpu.write8(0x4003, 0xC9);
        cpu.pc = out.code_origin;
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #199 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(
            cpu.a, 0,
            "issue #199 ({label}) runtime failed at step {}",
            cpu.a
        );
    }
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

#[test]
fn z80_e2e_issue189_byte_stream_cursor() {
    let src = r#"
        const STREAM: [u8; 8] = [0x10u8, 0x20u8, 0x99u8, 0xAAu8, 0x30u8, 0x40u8, 0x50u8, 0x60u8];
        static mut OUT_BUF: [u8; 8] = [0u8; 8];

        #[inline(never)]
        fn sum_stream(s: &const [u8]) -> u8 {
            let mut r: Cursor = Cursor::new(s);
            let mut acc: u8 = 0u8;
            while !r.is_empty() {
                acc = acc +% r.next_u8();
            }
            acc
        }

        pub fn main() -> u8 {
            let mut r: Cursor = Cursor::new(&STREAM);
            let mut w: CursorMut = CursorMut::new(&mut OUT_BUF);
            let p0: u8 = r.peek_u8();
            let b0: u8 = r.next_u8();
            let b1: u8 = r.next_u8();
            r.skip(2u8);
            let b2: u8 = r.next_u8();
            let b3: u8 = r.next_u8();
            w.write_u8(p0);
            w.write_u8(b0);
            w.write_u8(b1);
            w.write_u8(b2);
            w.write_u8(b3);
            w.write_u8(r.remaining() as u8);
            w.write_u8(if r.is_empty() { 1u8 } else { 0u8 });
            r.skip(2u16);
            w.write_u8(if r.is_empty() { 1u8 } else { 0u8 });
            if OUT_BUF[0] != 0x10u8 { return 1u8; }
            if OUT_BUF[1] != 0x10u8 { return 2u8; }
            if OUT_BUF[2] != 0x20u8 { return 3u8; }
            if OUT_BUF[3] != 0x30u8 { return 4u8; }
            if OUT_BUF[4] != 0x40u8 { return 5u8; }
            if OUT_BUF[5] != 2u8    { return 6u8; }
            if OUT_BUF[6] != 0u8    { return 7u8; }
            if OUT_BUF[7] != 1u8    { return 8u8; }
            if sum_stream(&STREAM[..]) != 0x93u8 { return 9u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #189");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 #189");
        assert!(
            out.asm_listing.contains("inc hl")
                || out.asm_listing.contains("inc de")
                || out.asm_listing.contains("inc bc"),
            "expected sequential pointer increment in Z80 asm:\n{}",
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
            assert!(cpu.steps < 50_000, "Z80 timeout on #189");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.a, 0, "issue #189 Z80 runtime failed at step {}", cpu.a);
    }
}

/// #504: the second loop nest's outer countdown reuses the first loop's counter slot. Stepping
/// `ld hl, __aun_ram + N` to `dec hl` inside the fixed-point peephole loop hid that slot from
/// dead-store elimination, which then dropped the `ld (slot), 2` init (4 rounds instead of 2).
#[test]
fn issue504_lifecycle_kernel_keeps_outer_countdown_init() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let source = fs::read_to_string(root.join("bench/kernels/lifecycle_aun.aun")).unwrap();
    let prog = aun_front::compile_str(0, &source).unwrap();
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["setup"], 0, 10_000_000);
    cpu.call(&mut hal, out.symbols["bench"], 0, 10_000_000);
    assert_eq!(cpu.hl(), 56710);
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

/// #549: eliminate BC<->HL phi round-trip copies and prefer 1-byte `ex de, hl` when source pair is dead.
#[test]
fn z80_e2e_issue549_bc_hl_phi_coalesce_and_ex_de_hl() {
    let src = r#"
        #[inline(never)]
        fn clamp_phi(x: i16, limit: i16) -> i16 {
            let mut r: i16 = x;
            if r < 0 {
                r = 0;
            }
            if r > limit {
                r = limit;
            }
            r
        }

        #[inline(never)]
        fn select_add_or_const(flag: u8, a: u16, b: u16) -> u16 {
            let mut out: u16 = 0x0040;
            if flag != 0 {
                out = a +% b;
            }
            out
        }

        pub fn main() -> u8 {
            if clamp_phi(-5, 100) != 0 { return 1; }
            if clamp_phi(50, 100) != 50 { return 2; }
            if clamp_phi(200, 100) != 100 { return 3; }
            if select_add_or_const(0, 10, 20) != 0x0040 { return 4; }
            if select_add_or_const(1, 10, 20) != 30 { return 5; }
            if select_add_or_const(2, 0x1234, 0x0111) != 0x1345 { return 6; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #549");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #549");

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

    let sel_asm = slice_fn("select_add_or_const");
    assert!(
        !sel_asm.contains("ld h, b") && !sel_asm.contains("ld b, h"),
        "expected no BC<->HL phi round-trip in select_add_or_const:\n{sel_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #549 Z80 runtime failed at check {}", cpu.a);
}

/// #550: inline small multi-arg forwarding wrappers at all call sites and avoid 4-byte
/// `ld bc, (nn)` when reloading a 1-byte spilled `a2` argument into `C`.
#[test]
fn z80_e2e_issue550_multi_arg_wrapper_inlining_and_1b_arg_load() {
    let src = r#"
        static mut ACC: u16 = 0u16;

        #[inline(never)]
        fn sink_5(a: u8, b: u8, c: u8, d: u8, e: u8) {
            ACC = ACC +% (a as u16) +% ((b as u16) << 1) +% ((c as u16) << 2) +% (d as u16) +% (e as u16);
        }

        fn s1_reticle(slot: u8, tidx: u8, active: u8, hi: u8, lo: u8) {
            sink_5(slot, tidx, active, hi, lo);
        }

        #[inline(never)]
        fn render_6(base: u8, active: u8) {
            s1_reticle(0, base, active, 4, 4);
            s1_reticle(1, base +% 1, active, 4, 4);
            s1_reticle(2, base +% 2, active, 5, 5);
            s1_reticle(3, base +% 3, active, 5, 5);
            s1_reticle(4, base +% 4, active, 6, 6);
            s1_reticle(5, base +% 5, active, 6, 6);
        }

        #[inline(never)]
        fn spill_a2_caller(x: u8, y: u8) -> u8 {
            let mut s: u8 = x +% 3;
            let t: u8 = y +% 7;
            // Force `s` and `t` across calls so `a2` reloads from RAM while `a0` is a 1-byte arg.
            sink_5(1, y, s, 2, 3);
            sink_5(2, x, t, 4, 5);
            s = s +% t;
            s
        }

        pub fn main() -> u8 {
            ACC = 0;
            render_6(1, 1);
            // Each call adds slot + 2*(base+slot) + 4*1 + hi + lo:
            // slot 0: 0 + 2 + 4 + 8 = 14
            // slot 1: 1 + 4 + 4 + 8 = 17
            // slot 2: 2 + 6 + 4 + 10 = 22
            // slot 3: 3 + 8 + 4 + 10 = 25
            // slot 4: 4 + 10 + 4 + 12 = 30
            // slot 5: 5 + 12 + 4 + 12 = 33
            // total = 141
            if ACC != 141 { return 1; }
            let r: u8 = spill_a2_caller(10, 20);
            if r != 40 { return 2; }
            // sink_5(1,20,13,2,3) = 1+40+52+5 = 98
            // sink_5(2,10,27,4,5) = 2+20+108+9 = 139
            // total = 141 + 98 + 139 = 378
            if ACC != 378 { return 3; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #550");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #550");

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

    let render_asm = slice_fn("render_6");
    assert!(
        !render_asm.contains("call s1_reticle"),
        "expected all 6 calls to s1_reticle wrapper to be inlined:\n{render_asm}"
    );
    assert!(
        !out.asm_listing.contains("\ns1_reticle:"),
        "expected dead private wrapper s1_reticle to be eliminated"
    );

    let caller_asm = slice_fn("spill_a2_caller");
    assert!(
        !caller_asm.contains("ld bc, (__aun_ram"),
        "expected 1-byte spilled arg2 to avoid 4-byte ld bc, (__aun_ram + ...):\n{caller_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #550 Z80 runtime failed at check {}", cpu.a);
}

/// #551: store-to-load forwarding for `(ix + d)` fields across `DE`-using updates, `srl a`
/// carry-bit extraction for `x >> 1` / `x & 1`, and dense `0..=7` `if/else` jump-table compression.
#[test]
fn z80_e2e_issue551_ix_store_forward_bit_extract_and_dense_jump_table() {
    let src = r#"
        struct Ball {
            active: u8,
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
        }

        static mut SCORE: u16 = 0u16;

        #[inline(never)]
        fn add_pts(v: u8, side: u8) {
            SCORE = SCORE +% (v as u16) +% ((side as u16) << 4);
        }

        #[inline(never)]
        fn on_target_hit(tidx: u8) {
            let pair: u8 = tidx >> 1;
            let side: u8 = tidx & 1;
            if pair == 0 {
                add_pts(1, side);
                add_pts(10, side);
            } else if pair == 1 {
                add_pts(2, side);
                add_pts(20, side);
            } else if pair == 2 {
                add_pts(3, side);
                add_pts(30, side);
            } else if pair == 3 {
                add_pts(4, side);
                add_pts(40, side);
            } else if pair == 4 {
                add_pts(5, side);
                add_pts(50, side);
            } else if pair == 5 {
                add_pts(6, side);
                add_pts(60, side);
            } else if pair == 6 {
                add_pts(7, side);
                add_pts(70, side);
            } else if pair == 7 {
                add_pts(8, side);
                add_pts(80, side);
            } else {
                add_pts(99, side);
            }
        }

        #[inline(never)]
        fn nudge_ball(b: &mut Ball, dvx: i16, dvy: i16) {
            b.vx = b.vx +% dvx;
            b.vy = b.vy +% dvy;
            if b.vx < -234 {
                b.vx = -234;
            } else if b.vx > 234 {
                b.vx = 234;
            }
            if b.vy < -234 {
                b.vy = -234;
            } else if b.vy > 234 {
                b.vy = 234;
            }
        }

        pub fn main() -> u8 {
            SCORE = 0;
            let mut t: u8 = 0;
            while t < 16 {
                on_target_hit(t);
                t = t +% 1;
            }
            // For each pair p in 0..8, two hits (side=0 and side=1):
            // each call does add_pts(p+1, side) + add_pts(10*(p+1), side) = 11*(p+1) + 32*side
            // sum over p=0..8, side=0..2: 2 * 11 * 36 + 8 * 32 = 792 + 256 = 1048
            if SCORE != 1048 { return 1; }

            let mut ball: Ball = Ball { active: 1, x: 0, y: 0, vx: 200, vy: -200 };
            nudge_ball(&mut ball, 100, -100);
            if ball.vx != 234 { return 2; }
            if ball.vy != -234 { return 3; }
            nudge_ball(&mut ball, -500, 300);
            if ball.vx != -234 { return 4; }
            if ball.vy != 66 { return 5; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #551");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #551");

    let hit_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "on_target_hit:")
        .skip(1)
        .take_while(|l| !l.trim().ends_with(':') || l.trim().starts_with("on_target_hit_"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        ((hit_asm.contains("srl a") && hit_asm.contains("rla"))
            || ((hit_asm.contains("srl c") || hit_asm.contains("srl e"))
                && hit_asm.contains("and 0x01")))
            && !hit_asm.contains("__aun_ram"),
        "expected compact register bit extraction with zero RAM spills in on_target_hit:\n{hit_asm}"
    );
    assert!(
        hit_asm.contains("__aun_jt_0") && out.asm_listing.contains("__aun_jtbl_dispatch"),
        "expected dense 0..=7 if/else chain to compress into jump table:\n{hit_asm}"
    );
    assert!(
        !hit_asm.contains("cp 0x01"),
        "expected linear cp 0x01 chain to be replaced by jump table:\n{hit_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #551 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue556_byte_pack_u16_direct_hl() {
    let src = r#"
        static mut ACC: u16 = 0;

        #[inline(never)]
        fn record(p0: u16, p1: u16) {
            ACC = ACC +% p0 ^ p1;
        }

        #[inline(never)]
        pub fn pack_pair(cx: u8, cy: u8, r: u8) -> u16 {
            let x0: u8 = cx -% r;
            let y0: u8 = cy -% r;
            ((x0 as u16) << 8u16) | (y0 as u16)
        }

        #[inline(never)]
        pub fn draw_ret_x(x0: u8, y0: u8, x1: u8, y1: u8) {
            record(((x0 as u16) << 8u16) | (y0 as u16), ((x1 as u16) << 8u16) | (y1 as u16));
            record(((x0 as u16) << 8u16) | (y1 as u16), ((x1 as u16) << 8u16) | (y0 as u16));
        }

        pub fn main() -> u8 {
            let p: u16 = pack_pair(0x55, 0x33, 0x11);
            if p != 0x4422 { return 1; }
            ACC = 0;
            draw_ret_x(0x12, 0x34, 0x56, 0x78);
            let e1: u16 = 0x1234u16 ^ 0x5678u16;
            let e2: u16 = (e1 +% 0x1278u16) ^ 0x5634u16;
            if ACC != e2 { return 2; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #556");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #556");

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

    let pack_asm = slice_fn("pack_pair");
    assert!(
        !pack_asm.contains("or l") && !pack_asm.contains("or h"),
        "expected direct H/L composition without OR in pack_pair:\n{pack_asm}"
    );
    let ret_asm = slice_fn("draw_ret_x");
    assert!(
        !ret_asm.contains("or l") && !ret_asm.contains("or h"),
        "expected direct H/L composition without OR in draw_ret_x:\n{ret_asm}"
    );
    assert!(
        !ret_asm.contains("ld l, 0x00") && !ret_asm.contains("ld h, 0x00"),
        "expected no zero-padded 16-bit half materialization in draw_ret_x:\n{ret_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #556 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue558_truncated_shr16_as_u8() {
    let src = r#"
        #[inline(never)]
        pub fn shr6_u8(x: i16) -> u8 {
            ((x >> 6i16) as u8) +% 16u8
        }

        #[inline(never)]
        pub fn shr7_u8(x: i16) -> u8 {
            (x >> 7i16) as u8
        }

        #[inline(never)]
        pub fn shr9_i16_u8(x: i16) -> u8 {
            (x >> 9i16) as u8
        }

        pub fn main() -> u8 {
            // 0x1234 >> 6 = 0x48 = 72; +16 = 88
            if shr6_u8(0x1234i16) != 88u8 { return 1; }
            // -64 >> 6 = -1 (0xFF); +16 = 15
            if shr6_u8(-64i16) != 15u8 { return 2; }
            // -1024 >> 6 = -16 (0xF0); +16 = 0
            if shr6_u8(-1024i16) != 0u8 { return 3; }
            // 0x1280 >> 7 = 0x25 = 37
            if shr7_u8(0x1280i16) != 37u8 { return 4; }
            // -128 >> 7 = -1 (0xFF)
            if shr7_u8(-128i16) != 0xFFu8 { return 5; }
            // -1024 >> 9 = -2 (0xFE)
            if shr9_i16_u8(-1024i16) != 0xFEu8 { return 6; }
            // 0x1400 >> 9 = 10
            if shr9_i16_u8(0x1400i16) != 10u8 { return 7; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #558");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #558");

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

    let s6 = slice_fn("shr6_u8");
    assert!(
        !s6.contains("sbc a, a") && !s6.contains("rla") && !s6.contains("__aun_ram"),
        "expected no sign-extension or RAM spill in shr6_u8:\n{s6}"
    );
    let s7 = slice_fn("shr7_u8");
    assert!(
        !s7.contains("sbc a, a") && !s7.contains("rla") && !s7.contains("__aun_ram"),
        "expected no sign-extension or RAM spill in shr7_u8:\n{s7}"
    );
    let s9 = slice_fn("shr9_i16_u8");
    assert!(
        s9.contains("sra a") && !s9.contains("sbc a, a") && !s9.contains("__aun_ram"),
        "expected direct high-byte sra a in shr9_i16_u8:\n{s9}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #558 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue562_div_rem_fusion_across_promoted_slots() {
    let src = r#"
        static mut OUT_M: u8 = 0;
        static mut OUT_S: u8 = 0;

        #[inline(never)]
        fn sink(v: u8) {
            OUT_M = OUT_M +% v;
        }

        #[inline(never)]
        pub fn format_time(rem_sec: u16) {
            let mins: u8 = (rem_sec / 60u16) as u8;
            let secs: u8 = (rem_sec -% (mins as u16) *% 60u16) as u8;
            sink(mins);
            sink(secs);
            OUT_S = mins +% secs;
        }

        pub fn main() -> u8 {
            OUT_M = 0;
            OUT_S = 0;
            format_time(185u16); // mins=3, secs=5
            if OUT_M != 8u8 { return 1; }
            if OUT_S != 8u8 { return 2; }
            format_time(659u16); // mins=10, secs=59
            if OUT_S != 69u8 { return 3; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #562");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #562");

    let fn_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "format_time:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("format_time_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(
        fn_asm.matches("call __aun_udivmod16").count(),
        1,
        "issue #562: expected single fused __aun_udivmod16 call in format_time:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("call __aun_udiv16") && !fn_asm.contains("call __aun_urem16"),
        "issue #562: expected no separate __aun_udiv16 / __aun_urem16 calls:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #562 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue563_const_struct_array_field_folding() {
    let src = r#"
        struct TargetDef {
            x: i16,
            y: i16,
            flags: u8,
        }

        const S3_TIDX_HAND_L: u8 = 2u8;
        const S3_TARGETS: [TargetDef; 4] = [
            TargetDef { x: 10i16, y: 20i16, flags: 1u8 },
            TargetDef { x: -30i16, y: 40i16, flags: 2u8 },
            TargetDef { x: 0x1234i16, y: -0x0123i16, flags: 7u8 },
            TargetDef { x: 50i16, y: 60i16, flags: 4u8 },
        ];

        static mut OUT_X: i16 = 0;
        static mut OUT_Y: i16 = 0;

        #[inline(never)]
        fn apply_pull(x: i16, y: i16) {
            OUT_X = x;
            OUT_Y = y;
        }

        #[inline(never)]
        pub fn apply_field_forces() -> u8 {
            apply_pull(S3_TARGETS[S3_TIDX_HAND_L].x, S3_TARGETS[S3_TIDX_HAND_L].y);
            S3_TARGETS[S3_TIDX_HAND_L].flags
        }

        pub fn main() -> u8 {
            let f: u8 = apply_field_forces();
            if f != 7u8 { return 1; }
            if OUT_X != 0x1234i16 { return 2; }
            if OUT_Y != -0x0123i16 { return 3; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #563");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #563");

    let fn_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "apply_field_forces:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("apply_field_forces_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !fn_asm.contains("S3_TARGETS"),
        "issue #563: expected S3_TARGETS[const].field to constant-fold without ROM loads:\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("0x1234"),
        "issue #563: expected immediate 0x1234 in apply_field_forces:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #563 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue561_early_return_guard_no_prologue_spills() {
    let src = r#"
        struct State1 {
            time_left: u16,
            fever_timer: u16,
            combo: u8,
        }
        struct Cap {
            fever_gauge: u8,
        }
        struct HudCache {
            prev_tl: u16,
            prev_ft: u16,
            prev_cm: u8,
            prev_fg: u8,
            redraws: u8,
            last_sum: u16,
        }

        pub static mut G_STATE: State1 = State1 { time_left: 0, fever_timer: 0, combo: 0 };
        pub static mut G_CAP: Cap = Cap { fever_gauge: 0 };
        static mut G_HUD: HudCache = HudCache {
            prev_tl: 0,
            prev_ft: 0,
            prev_cm: 0,
            prev_fg: 0,
            redraws: 0,
            last_sum: 0,
        };

        #[inline(never)]
        fn clobber_and_draw(v: u16) {
            G_HUD.redraws = G_HUD.redraws +% 1u8;
            // Mutate G_STATE/G_CAP on the slow path to verify snapshot semantics!
            G_STATE.time_left = G_STATE.time_left +% 1u16;
            G_STATE.combo = G_STATE.combo +% 1u8;
            G_HUD.last_sum = v;
        }

        #[inline(never)]
        pub fn hud_update_time(force: bool) {
            let tl: u16 = G_STATE.time_left;
            let ft: u16 = G_STATE.fever_timer;
            let cm: u8 = G_STATE.combo;
            let fg: u8 = G_CAP.fever_gauge;
            if !force
                && tl == G_HUD.prev_tl
                && ft == G_HUD.prev_ft
                && cm == G_HUD.prev_cm
                && fg == G_HUD.prev_fg
            {
                return;
            }
            G_HUD.prev_tl = tl;
            G_HUD.prev_ft = ft;
            G_HUD.prev_cm = cm;
            G_HUD.prev_fg = fg;
            clobber_and_draw(tl +% ft);
            // Read snapshot values AFTER the mutating slow-path call: must reflect pre-call values!
            G_HUD.last_sum = G_HUD.last_sum +% tl +% (cm as u16) +% (fg as u16);
        }

        pub fn main() -> u8 {
            G_STATE.time_left = 100u16;
            G_STATE.fever_timer = 20u16;
            G_STATE.combo = 5u8;
            G_CAP.fever_gauge = 3u8;
            G_HUD.prev_tl = 100u16;
            G_HUD.prev_ft = 20u16;
            G_HUD.prev_cm = 5u8;
            G_HUD.prev_fg = 3u8;
            G_HUD.redraws = 0u8;
            // Fast path: nothing changed -> must early-return with 0 redraws
            hud_update_time(false);
            if G_HUD.redraws != 0u8 { return 1; }
            // Slow path: force=true -> clobber_and_draw mutates G_STATE, but post-call uses
            // must observe the pre-call snapshots (100+20) + 100 + 5 + 3 = 228.
            hud_update_time(true);
            if G_HUD.redraws != 1u8 { return 2; }
            if G_HUD.last_sum != 228u16 { return 3; }
            // G_STATE was mutated to 101 / 6; calling with force=false now takes slow path.
            hud_update_time(false);
            if G_HUD.redraws != 2u8 { return 4; }
            // (101+20) + 101 + 6 + 3 = 231
            if G_HUD.last_sum != 231u16 { return 5; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #561");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #561");

    let fn_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "hud_update_time:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("hud_update_time_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    // Entry block before the first branch must NOT eagerly spill `force` or the 4 static locals.
    let entry_before_branch: String = fn_asm
        .lines()
        .take_while(|l| {
            let t = l.trim();
            !t.starts_with("jr ") && !t.starts_with("jp ")
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !entry_before_branch.contains("ld (__aun_ram"),
        "issue #561: entry block before early-return guard must not spill to __aun_ram:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #561 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue560_cold_branch_loop_calls_keep_hot_regs() {
    let src = r#"
        static mut G_CUR: [u8; 4] = [0u8; 4];
        static mut G_PREV: [u8; 4] = [0u8; 4];
        static mut G_TOG: u8 = 0u8;
        static mut G_LOG: [u8; 32] = [0u8; 32];
        static mut G_LOG_LEN: u8 = 0u8;

        // Force full BC+DE clobber via inline asm so calls genuinely clobber caller regs.
        #[inline(never)]
        fn vdp_spr(slot: u8, val: u8) {
            let idx: u8 = G_LOG_LEN;
            G_LOG[idx] = slot ^ val;
            G_LOG_LEN = idx +% 1u8;
            unsafe {
                asm!("ld bc, 0x5A5A\nld de, 0xA5A5", clobbers(bc, de));
            }
        }

        #[inline(never)]
        pub fn update_bits_sprites(force: u8) -> u8 {
            let tog: u8 = G_TOG;
            let mut c: u8 = 0u8;
            let mut drawn: u8 = 0u8;
            while c < 4u8 {
                let cur: u8 = G_CUR[c];
                if force == 0u8 && cur == G_PREV[c] {
                    c = c +% 1u8;
                    continue;
                }
                G_PREV[c] = cur;
                let base: u8 = c << 2u8;
                vdp_spr(base, 0x10u8);
                vdp_spr(base +% 1u8, cur);
                vdp_spr(base +% 2u8, tog);
                vdp_spr(base +% 3u8, cur ^ tog);
                drawn = drawn +% 1u8;
                c = c +% 1u8;
            }
            return drawn;
        }

        pub fn main() -> u8 {
            G_CUR[0] = 1u8;
            G_CUR[1] = 2u8;
            G_CUR[2] = 3u8;
            G_CUR[3] = 4u8;
            G_PREV[0] = 1u8;
            G_PREV[1] = 9u8; // differs -> 1 cold redraw, 3 hot skips
            G_PREV[2] = 3u8;
            G_PREV[3] = 4u8;
            G_TOG = 0x50u8;
            G_LOG_LEN = 0u8;

            let d1: u8 = update_bits_sprites(0u8);
            if d1 != 1u8 { return 1; }
            if G_LOG_LEN != 4u8 { return 2; }
            if G_PREV[1] != 2u8 { return 3; }
            // base = 1 << 2 = 4: entries are 4^0x10=0x14, 5^2=7, 6^0x50=0x56, 7^(2^0x50)=0x55
            if G_LOG[0] != 0x14u8 { return 4; }
            if G_LOG[1] != 0x07u8 { return 5; }
            if G_LOG[2] != 0x56u8 { return 6; }
            if G_LOG[3] != 0x55u8 { return 7; }

            // Second pass with force=0: all 4 iterations take the hot skip path.
            let d2: u8 = update_bits_sprites(0u8);
            if d2 != 0u8 { return 8; }
            if G_LOG_LEN != 4u8 { return 9; }

            // Third pass with force=1: all 4 iterations redraw (16 more log entries -> 20).
            let d3: u8 = update_bits_sprites(1u8);
            if d3 != 4u8 { return 10; }
            if G_LOG_LEN != 20u8 { return 11; }
            // Last entry (c=3, base=12, cur=4, tog=0x50): 15 ^ (4 ^ 0x50) = 15 ^ 0x54 = 0x5B
            if G_LOG[19] != 0x5Bu8 { return 12; }
            0
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #560");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let opts = CompileOptions {
        check_bounds: false,
        ..CompileOptions::default()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 #560");

    let fn_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "update_bits_sprites:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("update_bits_sprites_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let push_bc_count = fn_asm.lines().filter(|l| l.trim() == "push bc").count();
    let pop_bc_count = fn_asm.lines().filter(|l| l.trim() == "pop bc").count();
    assert!(
        push_bc_count == 1 && pop_bc_count == 1,
        "issue #560: expected 1 coalesced push/pop bc across 4 cold calls in update_bits_sprites:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
    assert_eq!(cpu.a, 0, "issue #560 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue578_cold_branch_inline_asm_keeps_hot_loop_locals_in_regs() {
    // Follow-up to #560 (#578): `s3_update_bits_sprites` has an `asm!` block (`call _caps_overlap_rect;
    // sbc a, a`) inside a cold redraw branch. Hot loop locals (`i`, `tog`, `fl`, `drawn`) must stay
    // in `B`/`C`/`D`/`E` with `push`/`pop` around the cold `InlineAsm` instead of spilling to RAM.
    let src = r#"
extern "asm" {
    fn _caps_overlap_rect();
}
static mut G_TOG: u8 @ 0xE020 = 0u8;
static mut G_OVERLAP_HITS: u8 @ 0xE021 = 0u8;
static mut G_CUR_VAL: u8 @ 0xE022 = 0u8;
static mut G_PREV_VAL: u8 @ 0xE023 = 0u8;

#[inline(never)]
pub fn s3_update_bits_sprites(fl: u8) -> u8 {
    let tog: u8 = G_TOG;
    let mut drawn: u8 = 0u8;
    let mut i: u8 = 0u8;
    while i < 4u8 {
        let cur: u8 = G_CUR_VAL +% i;
        if fl == 0u8 && cur == G_PREV_VAL {
            i = i +% 1u8;
            continue;
        }
        G_PREV_VAL = cur;
        let mut hit: u8 = 0u8;
        asm!("call _caps_overlap_rect\nsbc a, a", in("a") (cur ^ tog) +% i, out("a") hit);
        if hit != 0u8 {
            G_OVERLAP_HITS = G_OVERLAP_HITS +% 1u8;
        }
        drawn = drawn +% 1u8;
        i = i +% 1u8;
    }
    return drawn;
}

pub fn main() -> u8 {
    G_CUR_VAL = 0x80u8;
    G_PREV_VAL = 0x80u8; // i=0 matches (skip), i=1..3 differ (redraw)
    G_TOG = 0x00u8;
    G_OVERLAP_HITS = 0u8;

    let d1: u8 = s3_update_bits_sprites(0u8);
    if d1 != 3u8 { return 1; }
    if G_OVERLAP_HITS != 3u8 { return 2; }
    if G_PREV_VAL != 0x83u8 { return 3; }

    G_CUR_VAL = 0x01u8;
    G_PREV_VAL = 0x01u8;
    let d2: u8 = s3_update_bits_sprites(1u8);
    if d2 != 4u8 { return 4; }
    // Bit 7 is 0 for all 4 iterations -> no new hits
    if G_OVERLAP_HITS != 3u8 { return 5; }
    0u8
}
"#;
    let ext_asm = r#"
_caps_overlap_rect:
    ; Set carry iff bit 7 of A is set; aggressively clobber BC, DE, HL!
    rlca
    ld bc, 0xCAFE
    ld de, 0xBEEF
    ld hl, 0x1234
    ret
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #578");
    prog.opt_goal = aun_ir::OptGoal::Size;
    aun_ir::opt::optimize_program_with_config(&mut prog, &aun_ir::opt::OptConfig::z80());
    let opts = CompileOptions {
        check_bounds: false,
        ..CompileOptions::default()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[ext_asm], opts).expect("z80 #578");

    let fn_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "s3_update_bits_sprites:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("s3_update_bits_sprites_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let ram_ops = fn_asm.lines().filter(|l| l.contains("__aun_ram")).count();
    assert!(
        ram_ops <= 4,
        "issue #578: expected hot loop locals in regs across cold InlineAsm (<= 4 __aun_ram ops), got {ram_ops}:\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("push bc")
            && fn_asm.contains("pop bc")
            && fn_asm.contains("push de")
            && fn_asm.contains("pop de"),
        "issue #578: expected caller-save push/pop bc & de around cold InlineAsm:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
    assert_eq!(
        cpu.a, 0,
        "issue #578 Z80 runtime failed at check {}:\n{fn_asm}",
        cpu.a
    );
}

#[test]
fn z80_e2e_issue579_sinks_post_call_global_snapshots_past_early_return() {
    let src = r#"
static mut G_TIME: u16 @ 0xEC8C = 0u16;
static mut G_FEVER: u16 @ 0xECAD = 0u16;
static mut G_PREV_TIME: u16 @ 0xF010 = 0u16;
static mut G_PREV_FEVER: u16 @ 0xF012 = 0u16;
static mut G_OUT: u16 @ 0xF014 = 0u16;
#[inline(never)]
pub fn hud_div60_range(v: u16) -> u16 {
    G_TIME = 999u16;
    G_FEVER = 888u16;
    return v >> 2u16;
}
#[inline(never)]
pub fn hud_update_time(force: u8) {
    let tl: u16 = G_TIME;
    let ft: u16 = G_FEVER;
    if force == 0u8 && tl == G_PREV_TIME && ft == G_PREV_FEVER { return; }
    let q: u16 = hud_div60_range(tl);
    if q != 0u16 { G_OUT = q; }
    G_PREV_TIME = tl;
    G_PREV_FEVER = ft;
}
pub fn main() -> u8 {
    G_TIME = 120u16; G_FEVER = 45u16;
    G_PREV_TIME = 120u16; G_PREV_FEVER = 45u16; G_OUT = 0u16;
    hud_update_time(0u8);
    if G_OUT != 0u16 || G_TIME != 120u16 { return 1; }
    hud_update_time(1u8);
    if G_OUT != 30u16 || G_PREV_TIME != 120u16 || G_PREV_FEVER != 45u16 { return 2; }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #579");
    aun_ir::opt::optimize_program_with_config(&mut prog, &aun_ir::opt::OptConfig::z80());
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #579");
    let prologue: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "hud_update_time:")
        .skip(1)
        .take_while(|l| !l.trim().ends_with(':'))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !prologue.contains("__aun_ram"),
        "issue #579: expected zero prologue __aun_ram spills before early-return guard:\n{prologue}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #579 Z80 runtime failed at check {}", cpu.a);
}
