use super::*;

#[test]
fn z80_e2e_sat16_and_fixed_cast_and_entity_pool() {
    let ep_src = include_str!("../../../../bench/suite/entity_pool.aun");
    let driver = r#"
        pub fn sat_u16_add(a: u16, b: u16) -> u16 { a +| b }
        pub fn sat_u16_sub(a: u16, b: u16) -> u16 { a -| b }
        pub fn sat_i16_add(a: i16, b: i16) -> i16 { a +| b }
        pub fn sat_i16_sub(a: i16, b: i16) -> i16 { a -| b }
        pub fn sat_zero_sub(b: i16) -> i16 { 0i16 -| b }
        pub fn sat_small_const(a: i16) -> i16 { a +| 1i16 }

        pub fn fx_mul_half(x: q8_8) -> q8_8 { x *% 0.50q8_8 }
        pub fn fx_mul_qtr(x: q8_8) -> q8_8 { x *% 0.25q8_8 }
        pub fn fx_mul_rt(a: q8_8, b: q8_8) -> q8_8 { a *% b }
        pub fn fx_mul_q10_6(a: q10_6, b: q10_6) -> q10_6 { a *% b }
        pub fn fx_div_q8_8(a: q8_8, b: q8_8) -> q8_8 { a / b }
        pub fn fx_div_q10_6(a: q10_6, b: q10_6) -> q10_6 { a / b }
        pub fn fx_mul_u4_4(a: fixed<u8, 4>, b: fixed<u8, 4>) -> fixed<u8, 4> { a *% b }
        pub fn fx_div_u4_4(a: fixed<u8, 4>, b: fixed<u8, 4>) -> fixed<u8, 4> { a / b }

        pub fn main() -> u16 {
            // 16-bit saturating unsigned +| / -|
            if sat_u16_add(60000u16, 10000u16) != 0xFFFFu16 { return 0xE001u16; }
            if sat_u16_add(100u16, 200u16) != 300u16 { return 0xE002u16; }
            if sat_u16_sub(10u16, 50u16) != 0u16 { return 0xE003u16; }
            if sat_u16_sub(500u16, 123u16) != 377u16 { return 0xE004u16; }

            // 16-bit saturating signed +| / -| (including 0 -| i16::MIN and small const)
            let i16_min: i16 = -32767i16 -% 1i16;
            if sat_i16_add(30000i16, 5000i16) != 32767i16 { return 0xE005u16; }
            if sat_i16_add(-30000i16, -5000i16) != i16_min { return 0xE006u16; }
            if sat_i16_add(1200i16, -500i16) != 700i16 { return 0xE007u16; }
            if sat_i16_sub(30000i16, -5000i16) != 32767i16 { return 0xE008u16; }
            if sat_i16_sub(-30000i16, 5000i16) != i16_min { return 0xE009u16; }
            if sat_zero_sub(i16_min) != 32767i16 { return 0xE00Au16; }
            if sat_small_const(32767i16) != 32767i16 { return 0xE00Bu16; }

            // Fixed-point Cast scaling checks
            let q_u: q8_8 = 5u8 as q8_8;
            let q_i: q10_6 = (-3i8) as q10_6;
            let q_w: q8_8 = q_i as q8_8;
            let q_n: q10_6 = q_u as q10_6;
            let q_int: i16 = (-2.25q8_8) as i16;
            let q_i8: i8 = (-2.25q8_8) as i8;
            if q_u.raw() != 0x0500i16 || q_i.raw() != -192i16 { return 0xE00Cu16; }
            if q_w.raw() != -0x0300i16 || q_n.raw() != 320i16 { return 0xE00Du16; }
            if q_int != -3i16 || q_i8 != -3i8 { return 0xE00Eu16; }

            // Fixed-point Mul & Div scaling checks (pow2 const, runtime signed/unsigned, 8/16-bit)
            if fx_mul_half(-3.00q8_8) != -1.50q8_8 { return 0xE013u16; }
            if fx_mul_qtr(12.00q8_8) != 3.00q8_8 { return 0xE014u16; }
            if fx_mul_rt(1.50q8_8, -2.25q8_8) != -3.375q8_8 { return 0xE015u16; }
            if fx_mul_q10_6(-4.50q10_6, 3.00q10_6) != -13.50q10_6 { return 0xE016u16; }
            if fx_div_q8_8(3.00q8_8, 1.50q8_8) != 2.00q8_8 { return 0xE017u16; }
            if fx_div_q8_8(-3.00q8_8, 2.00q8_8) != -1.50q8_8 { return 0xE018u16; }
            if fx_div_q10_6(-9.00q10_6, -1.50q10_6) != 6.00q10_6 { return 0xE019u16; }
            let u4_25: fixed<u8, 4> = 2.5;
            let u4_15: fixed<u8, 4> = 1.5;
            let u4_30: fixed<u8, 4> = 3.0;
            if fx_mul_u4_4(u4_25, u4_15).raw() != 0x3Cu8 { return 0xE01Au16; }
            if fx_div_u4_4(u4_30, u4_15).raw() != 0x20u8 { return 0xE01Bu16; }

            // Execute entity_pool.aun simulation directly on Z80
            entity_pool_reset();
            if entity_pool_spawn(0u8, 20u8, 100u8, 4u8) != 1u8 || LIVE_MASK != 1u8 {
                return 0xE00Fu16;
            }
            let y1: u16 = entity_pool_step_all(0i8);
            if y1 != 100u16 { return 0xE010u16; }
            let y2: u16 = entity_pool_step_all(0i8);
            if y2 != 98u16 { return 0xE011u16; }
            for _t in 0u8..5u8 {
                let _y: u16 = entity_pool_step_all(0i8);
            }
            if LIVE_MASK != 0u8 { return 0xE012u16; }
            0x5A5Au16
        }
    "#;
    let combined = format!("{ep_src}\n{driver}");
    let prog = aun_front::compile_str(0, &combined).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    for (is_release, opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        if is_release {
            let active_sec = out
                .asm_listing
                .split("Actor__Active__step:")
                .nth(1)
                .and_then(|s| s.split("entity_pool_reset:").next())
                .expect("Actor__Active__step in listing");
            assert!(
                active_sec.contains("(ix + "),
                "expected IX self-promotion in Actor__Active__step:\n{active_sec}"
            );
            assert!(
                out.asm_listing.contains("ld bc, 0x0100")
                    || out.asm_listing.contains("_palloc_scan_max"),
                "expected 1-byte bitmap PoolAlloc specialization in release asm"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(
                cpu.steps < 500_000,
                "Z80 timeout on sat16/fixed/entity_pool"
            );
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(
            cpu.hl(),
            0x5A5A,
            "unexpected result 0x{:04X} (is_release={is_release})",
            cpu.hl()
        );
    }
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
fn z80_e2e_issue87_budget_bounds_compiler_generated_loops() {
    // (label, per-site declarations, body). `@` is the site number. With four identical sites
    // the outliner moves the loop counter setup into a shared helper; a single site keeps it.
    let cases: &[(&str, &str, &str)] = &[
        (
            "u16 mul",
            "static mut A@: u16 = 0u16; static mut B@: u16 = 0u16;",
            "A@ = A@ *% B@;",
        ),
        (
            "u16 x u8 mul",
            "static mut A@: u16 = 0u16; static mut B@: u8 = 0u8; static mut R@: u32 = 0u32;",
            "R@ = (A@ as u32) *% (B@ as u32);",
        ),
        (
            "fixed div, frac 5",
            "static mut A@: fixed<i16, 5> = 1.0;",
            "A@ = A@ / A@;",
        ),
        (
            "fixed div, frac 11",
            "static mut A@: fixed<i16, 11> = 1.0;",
            "A@ = A@ / A@;",
        ),
        (
            "u32 shl 13",
            "static mut A@: u32 = 0u32;",
            "A@ = A@ << 13u32;",
        ),
        (
            "u8 shl variable",
            "static mut A@: u8 = 0u8; static mut N@: u8 = 0u8;",
            "A@ = A@ << N@;",
        ),
        (
            "u16 shr variable",
            "static mut A@: u16 = 0u16; static mut N@: u16 = 0u16;",
            "A@ = A@ >> N@;",
        ),
        (
            "u32 shl variable",
            "static mut A@: u32 = 0u32; static mut N@: u32 = 0u32;",
            "A@ = A@ << N@;",
        ),
    ];
    let source = |decls: &str, body: &str, sites: usize| -> String {
        let mut src = String::new();
        for i in 1..=sites {
            src.push_str(&format!(
                "{}\n#[inline(never)]\n#[budget(60000T)]\nfn f{i}() {{ {} }}\n",
                decls.replace('@', &i.to_string()),
                body.replace('@', &i.to_string())
            ));
        }
        let calls: String = (1..=sites).map(|i| format!("f{i}(); ")).collect();
        src.push_str(&format!("pub fn main() {{ {calls}}}\n"));
        src
    };
    for &(label, decls, body) in cases {
        let prog = aun_front::compile_str(0, &source(decls, body, 4)).expect("front");
        let single = aun_front::compile_str(0, &source(decls, body, 1)).expect("front");
        for (mode, opts) in [
            ("debug", CompileOptions::debug()),
            ("release", CompileOptions::release()),
        ] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
                .unwrap_or_else(|e| panic!("{label} [{mode}]: {e}"));
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            // All-ones operands: every multiplier bit set, and the largest shift count.
            for g in &out.globals {
                for i in 0..g.size {
                    cpu.write8(g.addr + i, 0xFF);
                }
            }
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.pc = out.symbols["f1"];
            while !cpu.halted {
                assert!(cpu.steps < 100_000, "timeout: {label} [{mode}]");
                cpu.step(&mut hal);
            }
            // The trailing HALT sentinel is not part of `f1`.
            let measured = cpu.tstates - 4;
            let bound = u64::from(out.fn_wcet_tstates["f1"]);
            assert!(
                measured <= bound,
                "{label} [{mode}]: measured {measured} T > bound {bound} T"
            );
            // Outlining may only add its own call and return overhead to the bound.
            let (_, single_opts) = [
                ("debug", CompileOptions::debug()),
                ("release", CompileOptions::release()),
            ]
            .into_iter()
            .find(|(m, _)| *m == mode)
            .unwrap();
            let one = aun_z80::compile_z80_with_options(&single, &[], single_opts)
                .unwrap_or_else(|e| panic!("{label} [{mode}] single: {e}"));
            let one_bound = u64::from(one.fn_wcet_tstates["f1"]);
            // Debug arithmetic guards add further outlining opportunities and calls.
            let outline_allowance = if mode == "debug" { 600 } else { 120 };
            assert!(
                bound >= one_bound && bound <= one_bound + outline_allowance,
                "{label} [{mode}]: bound {bound} T with shared helpers, {one_bound} T without"
            );
        }
    }
}

#[test]
fn z80_e2e_issue87_budget_bounds_pool_scan_loops() {
    // Capacities on both sides of the single-byte bitmap specialization.
    for cap in [4u16, 8, 16, 20] {
        let src = format!(
            "struct E {{ v: u8 }}\nstatic mut P: Pool<E, {cap}>;\n\
             #[inline(never)]\n#[budget(60000T)]\n\
             fn f() {{ let h: Handle<E> = P.alloc(E {{ v: 1u8 }}); {{ let e: &mut E = P.get_mut(h); e.v = 2u8; }} P.free(h); }}\n\
             pub fn main() {{ f(); }}\n"
        );
        let prog = aun_front::compile_str(0, &src).expect("front");
        for (mode, opts) in [
            ("debug", CompileOptions::debug()),
            ("release", CompileOptions::release()),
        ] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
                .unwrap_or_else(|e| panic!("cap {cap} [{mode}]: {e}"));
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            // Every slot but the last is taken, so the scan runs its full length. The alive
            // bitmap follows the `cap` one-byte elements.
            let pool = out.globals.iter().find(|g| g.name == "P").unwrap().addr;
            for slot in 0..cap - 1 {
                let byte = pool + cap + slot / 8;
                let v = cpu.ram[byte as usize] | (1 << (slot % 8));
                cpu.write8(byte, v);
            }
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.pc = out.symbols["f"];
            while !cpu.halted {
                assert!(cpu.steps < 100_000, "timeout: cap {cap} [{mode}]");
                cpu.step(&mut hal);
            }
            assert_eq!(cpu.sp, 0xF000, "stack imbalance: cap {cap} [{mode}]");
            assert_eq!(
                cpu.ram[(pool + cap - 1) as usize],
                2,
                "last slot not used: cap {cap} [{mode}]"
            );
            let measured = cpu.tstates - 4;
            let bound = u64::from(out.fn_wcet_tstates["f"]);
            assert!(
                measured <= bound,
                "cap {cap} [{mode}]: measured {measured} T > bound {bound} T"
            );
            // Loose upper limit: catches a scan bounded far above the capacity.
            assert!(
                bound <= measured * 2,
                "cap {cap} [{mode}]: bound {bound} T is far above the measured {measured} T"
            );
        }
    }
}

#[test]
fn z80_e2e_issue82_rejects_unimplemented_fixed32_mul_and_div() {
    for base in ["i32", "u32"] {
        for frac in [1, 16, 31] {
            for op in ["*", "*%", "*|", "/"] {
                for rhs in ["B", "0.0"] {
                    let src = format!(
                        "static mut A: fixed<{base}, {frac}> = 0.0; static mut B: fixed<{base}, {frac}> = 0.0; pub fn main() {{ A = A {op} {rhs}; }}"
                    );
                    let prog = aun_front::compile_str(0, &src).expect("front");
                    for opts in [CompileOptions::debug(), CompileOptions::release()] {
                        let bin_err = aun_z80::compile_z80_with_options(&prog, &[], opts.clone())
                            .unwrap_err();
                        let sdas_err = compile_z80_sdasz80("fixed32", &prog, opts).unwrap_err();
                        for err in [bin_err, sdas_err] {
                            assert!(err.contains("64-bit intermediate is required"), "{err}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue78_fixed_multiply_matches_the_widened_product() {
    // Values around every byte boundary and both signs, plus a pseudo-random spread.
    let mut values = vec![
        0u16, 1, 2, 0x007F, 0x0080, 0x00FF, 0x0100, 0x0101, 0x0180, 0x0200, 0x7F00, 0x7FFF, 0x8000,
        0x8001, 0xFE00, 0xFF00, 0xFF01, 0xFF7F, 0xFF80, 0xFFFF,
    ];
    let mut seed = 0x1234u16;
    for _ in 0..24 {
        seed = seed.wrapping_mul(25173).wrapping_add(13849);
        values.push(seed);
    }
    for frac in 1u32..=8 {
        for signed in [false, true] {
            let ty = format!("fixed<{}, {frac}>", if signed { "i16" } else { "u16" });
            let src = format!(
                "static mut A: {ty};\nstatic mut B: {ty};\nstatic mut R: {ty};\n\
                 pub fn main() {{ R = A *% B; }}\n"
            );
            let p = aun_front::compile_str(0, &src).expect("front");
            let out =
                aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).expect("z80");
            assert!(out.asm_listing.contains("call __aun_mulfix_"));
            assert!(
                !out.asm_listing.contains("__aun_mulu16_32"),
                "wide helper still linked"
            );
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            let bound = u64::from(out.fn_wcet_tstates["main"]);
            for &a in &values {
                for &b in &values {
                    for (name, v) in [("A", a), ("B", b)] {
                        cpu.write8(addr(name), v as u8);
                        cpu.write8(addr(name) + 1, (v >> 8) as u8);
                    }
                    cpu.halted = false;
                    let before = cpu.tstates;
                    cpu.call(&mut hal, out.symbols["main"], 0, 10_000);
                    assert!(cpu.tstates - before <= bound + 4, "{ty}: {a:04X} * {b:04X}");
                    let got = u16::from_le_bytes([cpu.read8(addr("R")), cpu.read8(addr("R") + 1)]);
                    let want = if signed {
                        ((i64::from(a as i16) * i64::from(b as i16)) >> frac) as u16
                    } else {
                        ((u64::from(a) * u64::from(b)) >> frac) as u16
                    };
                    assert_eq!(got, want, "{ty}: {a:04X} * {b:04X}");
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue72_loop_carried_values_survive_slot_coalescing() {
    // Shapes where merging a header slot with a latch slot would be wrong if the live
    // ranges were judged badly: swaps, uses of the previous value after an update,
    // several `continue`s, `break`, and nesting.
    let src = r#"
        static mut DATA: [u8; 16];
        static mut OUT: [u16; 13];
        #[inline(never)]
        fn walk(n: u8, seed: u16) {
            let mut a: u16 = seed;
            let mut b: u16 = 3u16;
            let mut last: u8 = 0u8;
            let mut prev: u8 = 7u8;
            let mut best: u8 = 0u8;
            let mut trail: u16 = 0u16;
            for i in 0u8..n {
                let v: u8 = DATA[i];
                if v & 1u8 == 0u8 { continue; }
                if v > 200u8 { let t: u16 = a; a = b; b = t; continue; }
                if v == 99u8 { break; }
                prev = last;
                last = v;
                if v > best { best = v; }
                trail = trail *% 3u16 +% (prev as u16);
                let old: u16 = a;
                a = a +% (v as u16);
                b = b ^ old;
            }
            OUT[0] = a;
            OUT[1] = b;
            OUT[2] = last as u16;
            OUT[3] = prev as u16;
            OUT[4] = best as u16;
            OUT[5] = trail;
        }
        #[inline(never)]
        fn nested(n: u8) {
            let mut sum: u16 = 0u16;
            let mut keep: u16 = 1u16;
            for i in 0u8..n {
                for j in 0u8..n {
                    if DATA[j] < DATA[i] { continue; }
                    keep = keep +% sum;
                    sum = sum +% (DATA[j] as u16);
                }
                if DATA[i] & 2u8 == 0u8 { continue; }
                keep = keep ^ (i as u16);
            }
            OUT[6] = sum;
            OUT[7] = keep;
        }
        // Header slots copied into each other that are live at the same time.
        #[inline(never)]
        fn swaps(n: u8, p0: u16, q0: u16) {
            let mut p: u16 = p0;
            let mut q: u16 = q0;
            let mut r: u16 = 5u16;
            for i in 0u8..n {
                let t: u16 = p;
                p = q;
                q = r;
                r = t;
            }
            OUT[8] = p;
            OUT[9] = q;
            OUT[10] = r;
            let mut lag: u16 = 0u16;
            let mut x: u16 = p0;
            let mut k: u8 = 0u8;
            while k < n {
                let t: u16 = lag;
                lag = x;
                x = t +% 1u16;
                k = k +% 1u8;
            }
            OUT[11] = lag;
            OUT[12] = x;
        }
        pub fn main() {
            swaps(DATA[0] & 15u8, 100u16, 200u16);
            walk(16u8, 11u16);
            nested(16u8);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut seed = 0x35u8;
        for round in 0..200 {
            let mut data = [0u8; 16];
            for v in &mut data {
                seed = seed.wrapping_mul(141).wrapping_add(29);
                *v = if seed.is_multiple_of(31) {
                    99
                } else {
                    seed.rotate_left(3)
                };
            }
            let mut a = 11u16;
            let (mut b, mut last, mut prev, mut best, mut trail) = (3u16, 0u8, 7u8, 0u8, 0u16);
            for &v in &data {
                if v & 1 == 0 {
                    continue;
                }
                if v > 200 {
                    std::mem::swap(&mut a, &mut b);
                    continue;
                }
                if v == 99 {
                    break;
                }
                prev = last;
                last = v;
                best = best.max(v);
                trail = trail.wrapping_mul(3).wrapping_add(u16::from(prev));
                let old = a;
                a = a.wrapping_add(u16::from(v));
                b ^= old;
            }
            let (mut sum, mut keep) = (0u16, 1u16);
            for i in 0..16 {
                for j in 0..16 {
                    if data[j] < data[i] {
                        continue;
                    }
                    keep = keep.wrapping_add(sum);
                    sum = sum.wrapping_add(u16::from(data[j]));
                }
                if data[i] & 2 == 0 {
                    continue;
                }
                keep ^= i as u16;
            }
            let n = data[0] & 15;
            let (mut p_, mut q, mut r) = (100u16, 200u16, 5u16);
            let (mut lag, mut x) = (0u16, 100u16);
            for _ in 0..n {
                (p_, q, r) = (q, r, p_);
                (lag, x) = (x, lag.wrapping_add(1));
            }
            let want = [
                a,
                b,
                u16::from(last),
                u16::from(prev),
                u16::from(best),
                trail,
                sum,
                keep,
                p_,
                q,
                r,
                lag,
                x,
            ];

            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let base = addr("DATA") as usize;
            cpu.ram[base..base + 16].copy_from_slice(&data);
            cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
            for (i, w) in want.iter().enumerate() {
                let at = addr("OUT") + 2 * i as u16;
                let got = u16::from_le_bytes([cpu.read8(at), cpu.read8(at + 1)]);
                assert_eq!(got, *w, "[{mode}] round {round} OUT[{i}] data {data:?}");
            }
        }
    }
}

#[test]
fn z80_e2e_issue73_constant_countdowns_use_a_byte_counter() {
    for n in [0u16, 1, 2, 4, 100, 254, 255, 256, 257, 600] {
        let src = format!(
            r#"
            static mut CALLS: u16;
            static mut PLAIN: u16;
            static mut NESTED: u16;
            #[inline(never)]
            fn tick() {{ CALLS = CALLS +% 1u16; }}
            #[inline(never)]
            fn with_call() {{ for i in 0u16..{n}u16 {{ tick(); }} }}
            #[inline(never)]
            fn without_call() {{ for i in 0u16..{n}u16 {{ PLAIN = PLAIN +% 3u16; }} }}
            #[inline(never)]
            fn nested() {{
                for i in 0u16..5u16 {{
                    for j in 0u16..{n}u16 {{ NESTED = NESTED +% 1u16; }}
                    tick();
                }}
            }}
            pub fn main() {{
                CALLS = 0u16;
                PLAIN = 0u16;
                NESTED = 0u16;
                with_call();
                without_call();
                nested();
            }}
        "#
        );
        let p = aun_front::compile_str(0, &src).expect("front");
        for (mode, opts) in [
            ("debug", CompileOptions::debug()),
            ("release", CompileOptions::release()),
        ] {
            let out = aun_z80::compile_z80_with_options(&p, &[], opts)
                .unwrap_or_else(|e| panic!("n={n} [{mode}]: {e}"));
            if mode == "release" && (1..=256).contains(&n) {
                let listing = &out.asm_listing;
                let body = &listing[listing.find("with_call:").expect("with_call")..];
                let body = &body[..body.find("\n\n").unwrap_or(body.len())];
                assert!(
                    !body.contains("dec bc"),
                    "n={n}: byte counter expected:\n{body}"
                );
                if n == 256 {
                    assert!(
                        body.contains("dec b") || body.contains("dec c") || body.contains("djnz"),
                        "256 iterations must use a byte counter too:\n{body}"
                    );
                    assert!(!body.contains("0x0100"), "encode 256 as zero:\n{body}");
                }
            }
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            cpu.call(&mut hal, out.symbols["main"], 0, 2_000_000);
            let read16 = |a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
            assert_eq!(read16(addr("CALLS")), n.wrapping_add(5), "n={n} [{mode}]");
            assert_eq!(read16(addr("PLAIN")), n.wrapping_mul(3), "n={n} [{mode}]");
            assert_eq!(read16(addr("NESTED")), n.wrapping_mul(5), "n={n} [{mode}]");
        }
    }
}

#[test]
fn z80_e2e_issue78_fixed_multiply_fast_path_costs() {
    let source = "static mut A:q8_8; static mut B:q8_8; static mut R:q8_8; pub fn main(){R=A*%B;}";
    let p = aun_front::compile_str(0, source).unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    // Helper includes unrolled 8x8 and 8x16 fast paths (~275 B once), trading a one-time
    // helper cost for 4-7 B saved at every call site (HL/DE -> HL ABI).
    assert!(
        out.resident_bin.len() <= 320,
        "helper code-size regression: {}",
        out.resident_bin.len()
    );
    assert!(out.fn_wcet_tstates["main"] <= 1300);
    assert!(
        out.max_stack_bytes
            .expect("complete final-code stack bound")
            <= 8
    );
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let mut run = |a: u16, b: u16| {
        for (name, v) in [("A", a), ("B", b)] {
            cpu.write8(addr(name), v as u8);
            cpu.write8(addr(name) + 1, (v >> 8) as u8);
        }
        let cycles = cpu.call(&mut hal, out.symbols["main"], 0, 10000);
        let got = u16::from_le_bytes([cpu.read8(addr("R")), cpu.read8(addr("R") + 1)]);
        let want = ((i64::from(a as i16) * i64::from(b as i16)) >> 8) as u16;
        assert_eq!(got, want, "{a:04x} * {b:04x}");
        cycles
    };
    for (a, b) in [
        (0, 0x180),
        (0x80, 0x180),
        (0x100, 0x180),
        (0xff00, 0x180),
        (0xffff, 0x180),
        (0x7fff, 0x7fff),
        (0x8000, 0x8000),
        (0x101, 0x101),
        (0xff, 0xff),
    ] {
        let old_wide = match (a, b) {
            (0, _) => 686,
            (0x80, _) => 699,
            (0x100, _) => 1172,
            (0xff00, _) => 1252,
            (0xffff, _) => 779,
            (0x7fff, _) => 1438,
            (0x8000, _) => 1210,
            (0x101, _) => 1190,
            (0xff, _) => 790,
            _ => unreachable!(),
        };
        let cycles = run(a, b);
        assert!(
            cycles <= old_wide,
            "{a:04x} * {b:04x}: {cycles} > {old_wide}"
        );
    }
    let small = [
        0, 1, 0x20, 0x40, 0x80, 0xc0, 0x100, 0x180, 0x200, 0x300, 0x3ff, 0xffe0, 0xff80, 0xff00,
        0xfe80, 0xfe00, 0xfd00, 0xfc01,
    ];
    let (mut total, mut worst) = (0, 0);
    for a in small {
        for b in small {
            let c = run(a, b);
            total += c;
            worst = worst.max(c);
        }
    }
    assert!(
        total <= 160_000,
        "small-value total {total} exceeds fast-path 24-bit helper budget"
    );
    assert!(worst <= 900, "small-value worst {worst} exceeds budget");
}

#[test]
fn z80_e2e_issue78_fixed_multiply_const_shift_add_and_call_site_abi() {
    // Verify inline shift/add for negative powers of two and two-term power-of-two constants
    // matches exact floor rounding across boundary and signed/unsigned inputs, without calling
    // `__aun_mulfix_*`.
    let cases: &[(&str, bool, u32, &str, i64)] = &[
        ("q8_8", true, 8, "-1.0q8_8", -256),
        ("q8_8", true, 8, "-0.5q8_8", -128),
        ("q8_8", true, 8, "-2.0q8_8", -512),
        ("q8_8", true, 8, "0.75q8_8", 192),
        ("q8_8", true, 8, "-0.75q8_8", -192),
        ("q8_8", true, 8, "0.875q8_8", 224),
        ("q8_8", true, 8, "1.25q8_8", 320),
        ("q8_8", true, 8, "1.5q8_8", 384),
        ("q8_8", true, 8, "-1.5q8_8", -384),
        ("q8_8", true, 8, "3.0q8_8", 768),
        ("q8_8", true, 8, "-3.0q8_8", -768),
        ("fixed<u16, 8>", false, 8, "0.75", 192),
        ("fixed<u16, 8>", false, 8, "1.5", 384),
        ("fixed<u16, 8>", false, 8, "3.0", 768),
        ("q10_6", true, 6, "0.75q10_6", 48),
        ("q10_6", true, 6, "-0.5q10_6", -32),
    ];
    let inputs: &[u16] = &[
        0x0000, 0x0001, 0x0002, 0x007F, 0x0080, 0x00FF, 0x0100, 0x0180, 0x1234, 0x7FFF, 0x8000,
        0x8001, 0xFE80, 0xFF00, 0xFF80, 0xFFFE, 0xFFFF,
    ];
    for &(ty, signed, frac, lit, raw_c) in cases {
        let src = format!(
            "const K: {ty} = {lit};\nstatic mut X: {ty};\nstatic mut R: {ty};\n\
             pub fn main() {{ R = X *% K; }}\n"
        );
        let p = aun_front::compile_str(0, &src).expect("front");
        let out =
            aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).expect("z80");
        assert!(
            !out.asm_listing.contains("__aun_mulfix_"),
            "{ty} * {lit} should inline shift/add:\n{}",
            out.asm_listing
        );
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for &x in inputs {
            cpu.write8(addr("X"), x as u8);
            cpu.write8(addr("X") + 1, (x >> 8) as u8);
            cpu.call(&mut hal, out.symbols["main"], 0, 10_000);
            let got = u16::from_le_bytes([cpu.read8(addr("R")), cpu.read8(addr("R") + 1)]);
            let want = if signed {
                ((i64::from(x as i16) * raw_c) >> frac) as u16
            } else {
                ((u64::from(x) * (raw_c as u64)) >> frac) as u16
            };
            assert_eq!(got, want, "{ty}: {x:04X} * {lit}");
        }
    }

    // Verify call-site ABI uses HL/DE directly without `push hl; pop bc` or `ld h, l; ld l, d`.
    let chain_src = r#"
        static mut A: q8_8;
        static mut B: q8_8;
        static mut C: q8_8;
        static mut R: q8_8;
        pub fn main() {
            R = (A *% B) *% C;
        }
    "#;
    let p = aun_front::compile_str(0, chain_src).expect("front");
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).expect("z80");
    let main_asm = out
        .asm_listing
        .split("__aun_mulfix_s16:")
        .next()
        .unwrap_or(&out.asm_listing);
    assert!(
        !main_asm.contains("pop bc"),
        "q8_8 call site should not stage via push/pop bc:\n{main_asm}"
    );
    assert!(
        !main_asm.contains("ld l, d"),
        "q8_8 call site should receive result directly in HL:\n{main_asm}"
    );
}

#[test]
fn z80_e2e_issue111_runtime_bound_countdowns_narrow_to_u8() {
    let src = r#"
        static mut BUF: [u8; 256] = [1u8; 256];

        pub fn sum_u8_len(n: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in 0u16..(n as u16) {
                acc = acc +% (BUF[i] as u16);
            }
            acc
        }

        pub fn sum_start_to_256(start: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in (start as u16)..256u16 {
                acc = acc +% (BUF[i] as u16);
            }
            acc
        }

        pub fn sum_range_u8(start: u8, end: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in (start as u16)..(end as u16) {
                acc = acc +% (BUF[i] as u16);
            }
            acc
        }

        pub fn count_unbounded_u16(n: u16) -> u16 {
            let mut acc: u16 = 0u16;
            for _i in 0u16..n {
                acc = acc +% 1u16;
            }
            acc
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let is_release = opts.release;
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
        let slice_fn = |name: &str| {
            let marker = format!("{name}:\n");
            let rest = out
                .asm_listing
                .split(&marker)
                .nth(1)
                .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
            rest.split("\n\n").next().unwrap_or(rest).to_string()
        };

        if is_release {
            for name in ["sum_u8_len", "sum_start_to_256", "sum_range_u8"] {
                let body = slice_fn(name);
                assert!(
                    !body.contains("dec bc") && !body.contains("inc bc") && body.contains("djnz "),
                    "{name} should OSR and narrow runtime countdown to djnz:\n{body}"
                );
            }
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        // Initialize BUF[0..256] = 1
        let buf_addr = out.globals.iter().find(|g| g.name == "BUF").unwrap().addr;
        for k in 0..256u16 {
            cpu.write8(buf_addr + k, 1);
        }

        // sum_u8_len: 0, 1, 5, 255
        for n in [0u8, 1, 5, 255] {
            cpu.a = n;
            cpu.call(&mut hal, out.symbols["sum_u8_len"], 0, 200_000);
            assert_eq!(cpu.hl(), n as u16, "sum_u8_len({n})");
        }

        // sum_start_to_256: 0 (256 iters!), 1 (255 iters), 250 (6 iters), 255 (1 iter)
        for start in [0u8, 1, 250, 255] {
            cpu.a = start;
            cpu.call(&mut hal, out.symbols["sum_start_to_256"], 0, 200_000);
            assert_eq!(cpu.hl(), 256u16 - start as u16, "sum_start_to_256({start})");
        }

        // sum_range_u8: empty (0..0, 10..10, 20..5) and non-empty (3..10, 0..255)
        for (s, e) in [(0u8, 0u8), (10, 10), (20, 5), (3, 10), (0, 255)] {
            cpu.a = s;
            cpu.e = e;
            cpu.call(&mut hal, out.symbols["sum_range_u8"], e as u16, 200_000);
            let expected = if s < e { (e - s) as u16 } else { 0 };
            assert_eq!(cpu.hl(), expected, "sum_range_u8({s}, {e})");
        }

        // count_unbounded_u16: must still handle 0, 256, 257 accurately.
        for n in [0u16, 1, 256, 257] {
            cpu.call(&mut hal, out.symbols["count_unbounded_u16"], n, 200_000);
            assert_eq!(cpu.hl(), n, "count_unbounded_u16({n})");
        }
    }
}

#[test]
fn z80_e2e_issue116_two_level_indexing_hoist_and_osr() {
    let src = r#"
        struct Pal { pal_rb: [u8; 8], pal_g: [u8; 8] }
        const PALS: [Pal; 2] = [
            Pal {
                pal_rb: [0x00u8, 0x09u8, 0x12u8, 0x1Bu8, 0x24u8, 0x2Du8, 0x36u8, 0x3Fu8],
                pal_g:  [0x40u8, 0x41u8, 0x42u8, 0x43u8, 0x44u8, 0x45u8, 0x46u8, 0x47u8],
            },
            Pal {
                pal_rb: [0x38u8, 0x31u8, 0x2Au8, 0x23u8, 0x1Cu8, 0x15u8, 0x0Eu8, 0x07u8],
                pal_g:  [0x47u8, 0x46u8, 0x45u8, 0x44u8, 0x43u8, 0x42u8, 0x41u8, 0x40u8],
            },
        ];
        static mut RB: [u8; 8] = [0u8; 8];
        static mut G: [u8; 8] = [0u8; 8];

        pub fn fade_a(pal_idx: u8, lv: u8) -> u16 {
            let base: u16 = addr_of(PALS) +% ((pal_idx as u16) << 4u16);
            for i in 0u8..8u8 {
                let prb: u8 = unsafe { mem_read_u8(base +% (i as u16)) };
                let pg: u8 = unsafe { mem_read_u8(base +% 8u16 +% (i as u16)) };
                RB[i as u16] = ((((prb >> 3u8) & 7u8) *% lv / 7u8) << 3u8) | ((prb & 7u8) *% lv / 7u8);
                G[i as u16] = 0x40u8 | ((pg & 7u8) *% lv / 7u8);
            }
            let mut h: u16 = 0u16;
            for i in 0u16..8u16 {
                h = (h *% 31u16) +% (RB[i] as u16) +% (G[i] as u16);
            }
            h
        }

        pub fn fade_b(pal_idx: u8, lv: u8) -> u16 {
            let p: u16 = pal_idx as u16;
            for i in 0u8..8u8 {
                let prb: u8 = PALS[p].pal_rb[i as u16];
                let pg: u8 = PALS[p].pal_g[i as u16];
                RB[i as u16] = ((((prb >> 3u8) & 7u8) *% lv / 7u8) << 3u8) | ((prb & 7u8) *% lv / 7u8);
                G[i as u16] = 0x40u8 | ((pg & 7u8) *% lv / 7u8);
            }
            let mut h: u16 = 0u16;
            for i in 0u16..8u16 {
                h = (h *% 31u16) +% (RB[i] as u16) +% (G[i] as u16);
            }
            h
        }

        pub fn fade_c(pal_idx: u8, lv: u8) -> u16 {
            let pal: &Pal = &PALS[pal_idx as u16];
            for i in 0u8..8u8 {
                let prb: u8 = pal.pal_rb[i as u16];
                let pg: u8 = pal.pal_g[i as u16];
                RB[i as u16] = ((((prb >> 3u8) & 7u8) *% lv / 7u8) << 3u8) | ((prb & 7u8) *% lv / 7u8);
                G[i as u16] = 0x40u8 | ((pg & 7u8) *% lv / 7u8);
            }
            let mut h: u16 = 0u16;
            for i in 0u16..8u16 {
                h = (h *% 31u16) +% (RB[i] as u16) +% (G[i] as u16);
            }
            h
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let is_release = opts.release;
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
        let slice_fn = |name: &str| {
            let marker = format!("{name}:\n");
            let rest = out
                .asm_listing
                .split(&marker)
                .nth(1)
                .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
            rest.split("\n\n").next().unwrap_or(rest).to_string()
        };

        if is_release {
            for name in ["fade_b", "fade_c"] {
                let body = slice_fn(name);
                assert!(
                    body.contains("(ix + 0)")
                        && body.contains("(ix + 8)")
                        && body.contains("inc ix"),
                    "{name} should share one IX stepped pointer for pal_rb[i] and pal_g[i]:\n{body}"
                );
            }
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init_addr) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init_addr, 0, 100_000);
        }

        for pal_idx in [0u8, 1u8] {
            for lv in [0u8, 3u8, 7u8] {
                cpu.a = pal_idx;
                cpu.e = lv;
                cpu.call(&mut hal, out.symbols["fade_a"], lv as u16, 200_000);
                let ha = cpu.hl();

                cpu.a = pal_idx;
                cpu.e = lv;
                cpu.call(&mut hal, out.symbols["fade_b"], lv as u16, 200_000);
                let hb = cpu.hl();

                cpu.a = pal_idx;
                cpu.e = lv;
                cpu.call(&mut hal, out.symbols["fade_c"], lv as u16, 200_000);
                let hc = cpu.hl();

                assert_eq!(hb, ha, "fade_b({pal_idx}, {lv}) != fade_a");
                assert_eq!(hc, ha, "fade_c({pal_idx}, {lv}) != fade_a");
            }
        }
    }
}

#[test]
fn z80_e2e_issue110_loop_carried_phi_coalescing_and_reg_retention() {
    let src = r#"
        struct Ball { x: i16, y: i16, x_px: u8, y_px: u16, pad: [u8; 26] }
        struct Seg { min_x: u8, max_x: u8, min_y: u16, max_y: u16, dx: u8, dy: u16 }

        static mut BALLS: [Ball; 3] = [Ball { x: 0i16, y: 0i16, x_px: 0u8, y_px: 0u16, pad: [0u8; 26] }; 3];
        const SEGS: [Seg; 4] = [
            Seg { min_x: 10u8, max_x: 50u8, min_y: 20u16, max_y: 80u16, dx: 2u8, dy: 5u16 },
            Seg { min_x: 60u8, max_x: 90u8, min_y: 10u16, max_y: 40u16, dx: 1u8, dy: 3u16 },
            Seg { min_x: 10u8, max_x: 80u8, min_y: 5u16, max_y: 100u16, dx: 4u8, dy: 7u16 },
            Seg { min_x: 0u8, max_x: 200u8, min_y: 200u16, max_y: 300u16, dx: 9u8, dy: 11u16 },
        ];

        pub fn collide_multi_continue(bi: u16) -> u16 {
            let mut bx: u8 = BALLS[bi].x_px;
            let mut by: u16 = BALLS[bi].y_px;
            for wi in 0u16..4u16 {
                if bx < SEGS[wi].min_x { continue; }
                if bx > SEGS[wi].max_x { continue; }
                if by < SEGS[wi].min_y { continue; }
                if by > SEGS[wi].max_y { continue; }
                bx = bx +% SEGS[wi].dx;
                by = by +% SEGS[wi].dy;
            }
            BALLS[bi].x_px = bx;
            BALLS[bi].y_px = by;
            by +% (bx as u16)
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release");

    // Verify exact runtime results on Z80 emulator across hit and continue paths.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let balls_addr = out.globals.iter().find(|g| g.name == "BALLS").unwrap().addr;
    let b0 = balls_addr;
    // Start at bx=20, by=30:
    // wi=0: 10<=20<=50, 20<=30<=80 -> hit: bx=22, by=35
    // wi=1: 22<60 -> continue
    // wi=2: 10<=22<=80, 5<=35<=100 -> hit: bx=26, by=42
    // wi=3: 42<200 -> continue
    // Final: bx=26, by=42, ret=68
    cpu.write8(b0 + 4, 20);
    cpu.write16(b0 + 5, 30);
    cpu.call(&mut hal, out.symbols["collide_multi_continue"], 0, 100_000);
    assert_eq!(cpu.hl(), 68);
    assert_eq!(cpu.read8(b0 + 4), 26);
    assert_eq!(cpu.read16(b0 + 5), 42);
}

#[test]
fn z80_e2e_issue111_runtime_start_countdowns_use_byte_latches() {
    // The `collide_walls` shapes from #111: runtime or Phi starts and ends, an IX-strided
    // element and `continue`. Each should count down in one byte register.
    let src = r#"
        struct Seg { min_x: u8, max_x: u8, min_y: u16, max_y: u16, x1: i16, y1: i16, nx: i16, ny: i16, pad: [u8; 11] }
        const SEGS: [Seg; 4] = [
            Seg { min_x: 1u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 3i16, ny: 4i16, pad: [0u8; 11] },
            Seg { min_x: 5u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 30i16, ny: 4i16, pad: [0u8; 11] },
            Seg { min_x: 50u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 300i16, ny: 4i16, pad: [0u8; 11] },
            Seg { min_x: 0u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 3000i16, ny: 4i16, pad: [0u8; 11] },
        ];
        static mut HIT: u16 = 0u16;
        static mut BIG: [u8; 300] = [1u8; 300];

        #[inline(never)]
        fn t3(start: u8, bx: u8) { for wi in (start as u16)..4u16 { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); } }
        #[inline(never)]
        fn t4(bx: u8) { let ws: u16 = if bx < 10u8 { 2u16 } else { 0u16 }; for wi in ws..4u16 { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); } }
        #[inline(never)]
        fn t5(bx: u8) { let we: u16 = if bx < 10u8 { 2u16 } else { 4u16 }; for wi in 0u16..we { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); } }
        #[inline(never)]
        fn t6(bx: u8, by: u16) {
            let mut ws: u16 = 0u16; let mut we: u16 = 0u16;
            if by < 161u16 { ws = 0u16; we = 1u16; }
            else if by < 246u16 { ws = if bx < 20u8 { 2u16 } else { 0u16 }; we = 4u16; }
            else { ws = if bx < 120u8 { 1u16 } else { 0u16 }; we = 4u16; }
            for wi in ws..we { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); }
        }
        // More than 255 iterations: stays a 16-bit count.
        #[inline(never)]
        fn wide(start: u16) { for i in start..300u16 { HIT = HIT +% (BIG[i] as u16); } }

        pub fn run(seed: u8) -> u16 {
            HIT = 0u16;
            t3(seed & 7u8, seed);
            t4(seed);
            t5(seed);
            t6(seed, (seed as u16) *% 2u16);
            wide((seed as u16) *% 3u16);
            HIT
        }
    "#;
    let segs: [(u8, u16); 4] = [(1, 3), (5, 30), (50, 300), (0, 3000)];
    let walk = |hit: &mut u16, bx: u8, ws: u16, we: u16| {
        for wi in ws..we {
            let (min_x, nx) = segs[wi as usize];
            if bx >= min_x {
                *hit = hit.wrapping_add(nx);
            }
        }
    };
    let expected = |seed: u8| {
        let mut hit = 0u16;
        walk(&mut hit, seed, u16::from(seed & 7), 4);
        walk(&mut hit, seed, if seed < 10 { 2 } else { 0 }, 4);
        walk(&mut hit, seed, 0, if seed < 10 { 2 } else { 4 });
        let by = u16::from(seed) * 2;
        let (ws, we) = if by < 161 {
            (0, 1)
        } else if by < 246 {
            (if seed < 20 { 2 } else { 0 }, 4)
        } else {
            (if seed < 120 { 1 } else { 0 }, 4)
        };
        walk(&mut hit, seed, ws, we);
        hit.wrapping_add(300u16.saturating_sub(u16::from(seed) * 3))
    };
    for (tag, opts) in [
        ("i111_rel", CompileOptions::release()),
        ("i111_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 3, 4, 5, 7, 9, 10, 60, 81, 100, 123, 130, 200, 255];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        if tag == "i111_rel" {
            for name in ["t3", "t4", "t5", "t6"] {
                let body = sdas
                    .split(&format!("\n{name}:"))
                    .nth(1)
                    .unwrap()
                    .split("\n\n")
                    .next()
                    .unwrap();
                assert!(
                    !body.contains("inc bc") && !body.contains("dec bc"),
                    "{name}:\n{body}"
                );
                assert!(
                    body.contains("dec b\n") || body.contains("djnz"),
                    "{name}:\n{body}"
                );
            }
        }
    }
}

#[test]
fn z80_e2e_loop_carried_copies_skip_continue_edges() {
    // #110: `bx` / `by` change only on the hit path. The continue edges must not copy `by`
    // back to its own slot.
    let src = r#"
        struct Seg { min_x: u8, max_x: u8, min_y: u16, nx: i16 }
        const SEGS: [Seg; 4] = [
            Seg { min_x: 1u8, max_x: 9u8, min_y: 2u16, nx: 3i16 },
            Seg { min_x: 5u8, max_x: 200u8, min_y: 300u16, nx: 30i16 },
            Seg { min_x: 0u8, max_x: 90u8, min_y: 0u16, nx: 300i16 },
            Seg { min_x: 20u8, max_x: 255u8, min_y: 100u16, nx: 3000i16 },
        ];
        static mut HIT: i16 = 0i16;
        static mut BX: u8 = 0u8;
        static mut BY: u16 = 0u16;

        #[inline(never)]
        fn loop_d(bx0: u8, by0: u16) {
            let mut bx: u8 = bx0;
            let mut by: u16 = by0;
            for wi in 0u16..4u16 {
                if bx < SEGS[wi].min_x || bx > SEGS[wi].max_x || by < SEGS[wi].min_y { continue; }
                HIT = HIT +% SEGS[wi].nx +% (by as i16);
                bx = BX; by = BY;
            }
        }

        pub fn run(seed: u8) -> u16 {
            HIT = 0i16;
            BX = seed >> 1u8;
            BY = (seed as u16) *% 3u16;
            loop_d(seed, (seed as u16) *% 5u16);
            HIT as u16
        }
    "#;
    let segs: [(u8, u8, u16, i16); 4] = [
        (1, 9, 2, 3),
        (5, 200, 300, 30),
        (0, 90, 0, 300),
        (20, 255, 100, 3000),
    ];
    let expected = |seed: u8| {
        let (mut bx, mut by, mut hit) = (seed, u16::from(seed) * 5, 0i16);
        for &(min_x, max_x, min_y, nx) in &segs {
            if bx < min_x || bx > max_x || by < min_y {
                continue;
            }
            hit = hit.wrapping_add(nx).wrapping_add(by as i16);
            bx = seed >> 1;
            by = u16::from(seed) * 3;
        }
        hit as u16
    };
    for (tag, opts) in [
        ("i110_rel", CompileOptions::release()),
        ("i110_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 2, 5, 9, 10, 40, 60, 61, 80, 100, 150, 255];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        if tag == "i110_rel" {
            let body = sdas
                .split("\nloop_d:")
                .nth(1)
                .unwrap()
                .split("\n\n")
                .next()
                .unwrap();
            // No `ld hl, (m)` that is stored straight back to `m` (labels in between allowed).
            let insts: Vec<&str> = body
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty() && !l.ends_with(':'))
                .collect();
            for w in insts.windows(2) {
                if let Some(m) = w[0].strip_prefix("ld hl, ") {
                    assert_ne!(w[1], format!("ld {m}, hl"), "{body}");
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue147_bcd_const_digit_loop_cmp_and_single_ldir_copy() {
    // #147:
    // 1. `m.digit(const k)` reads the nibble in place (no snapshot, no `__aun_bcd_digit_*` helper).
    // 2. BCD `!=` on multi-byte BCD uses a compact `djnz` loop instead of unrolling 5x.
    // 3. `PREV = SC` between non-overlapping statics emits a single `ldir` (no temp snapshot).
    let src = r#"
        static mut SC: bcd<10> = 1234567890u32 as bcd<10>;
        static mut PREV: bcd<10> = 0u32 as bcd<10>;
        static mut LINE: [u8; 4] = [0u8; 4];

        pub fn show_mult(raw: u16) -> u16 {
            let m: bcd<4> = raw as bcd<4>;
            LINE[0u8] = b'0' +% m.digit(3u8);
            LINE[1u8] = b'0' +% m.digit(2u8);
            LINE[2u8] = b'0' +% m.digit(1u8);
            LINE[3u8] = b'0' +% m.digit(0u8);
            ((LINE[0u8] as u16) << 8u16) | (LINE[3u8] as u16)
        }

        pub fn score_changed() -> u8 {
            if SC != PREV {
                PREV = SC;
                return 1u8;
            }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let mult_body = out
        .asm_listing
        .split("show_mult:\n")
        .nth(1)
        .expect("show_mult")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !mult_body.contains("__aun_bcd_digit_"),
        "constant m.digit(k) must not call __aun_bcd_digit_*:\n{mult_body}"
    );

    let sc_body = out
        .asm_listing
        .split("score_changed:\n")
        .nth(1)
        .expect("score_changed")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        sc_body.contains("djnz"),
        "bcd<10> != should use compact djnz loop:\n{sc_body}"
    );
    assert_eq!(
        sc_body.matches("ldir").count(),
        1,
        "PREV = SC between disjoint statics should use a single ldir:\n{sc_body}"
    );

    // Runtime verification
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["show_mult"], 4729, 100_000);
    assert_eq!(cpu.hl(), ((b'4' as u16) << 8) | (b'9' as u16));

    cpu.call(&mut hal, out.symbols["score_changed"], 0, 100_000);
    assert_eq!(cpu.a, 1);
    cpu.call(&mut hal, out.symbols["score_changed"], 0, 100_000);
    assert_eq!(cpu.a, 0);
}

#[test]
fn z80_e2e_issue148_fixed_static_locals_rematerialize_across_calls() {
    // #148: Locals loaded from a fixed-address static that is not written by intervening
    // calls must be rematerialized directly from the static instead of spilled to Uchiguri RAM.
    let src = r#"
        struct St { a: u8, b: u8, c: u8, d: u8 }
        static mut G: St @ 0xD200u16;
        static mut LINE: [u8; 8] = [0u8; 8];

        #[inline(never)]
        fn put(pos: u8, v: u8) {
            LINE[pos] = v;
        }

        #[inline(never)]
        fn clobber_g(v: u8) {
            G.c = v;
        }

        pub fn draw() -> u8 {
            let a: u8 = G.a;
            let b: u8 = G.b;
            let c: u8 = G.c;
            put(0u8, a);
            put(1u8, b);
            put(2u8, c);
            put(3u8, a +% b +% c);
            LINE[3u8]
        }

        pub fn draw_clobbered() -> u8 {
            let a: u8 = G.a;
            let b: u8 = G.b;
            let c: u8 = G.c;
            clobber_g(99u8);
            put(0u8, a);
            put(1u8, b);
            put(2u8, c);
            put(3u8, a +% b +% c);
            LINE[3u8]
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let draw_body = out
        .asm_listing
        .split("draw:\n")
        .nth(1)
        .expect("draw")
        .split("\n\n")
        .next()
        .unwrap();
    // No spill stores to __aun_ram inside `draw` (a, b, c reload directly from 0xD200..0xD202).
    assert!(
        !draw_body.contains("ld (__aun_ram"),
        "draw should rematerialize G.a/b/c from 0xD200..0xD202 instead of spilling to __aun_ram:\n{draw_body}"
    );
    assert!(
        draw_body.contains("ld a, (0xD202)"),
        "draw should reload G.c directly from 0xD202:\n{draw_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.ram[0xD200] = 10;
    cpu.ram[0xD201] = 20;
    cpu.ram[0xD202] = 30;
    cpu.call(&mut hal, out.symbols["draw"], 0, 100_000);
    assert_eq!(cpu.a, 60);

    // Soundness: when a callee mutates G.c, `c` must keep its snapshot (30, not 99).
    cpu.ram[0xD200] = 10;
    cpu.ram[0xD201] = 20;
    cpu.ram[0xD202] = 30;
    cpu.call(&mut hal, out.symbols["draw_clobbered"], 0, 100_000);
    assert_eq!(cpu.a, 60);
    assert_eq!(cpu.ram[0xD202], 99);
}

#[test]
fn z80_e2e_issue150_leaf_helpers_entry_params_osr_and_bcd_unroll() {
    // #150:
    // 1. Entry register args move directly via register moves (`ld b, c` / `ld c, a`)
    //    and store straight into struct literal fields without Uchiguri round-trips.
    // 2. `LINE[p] = s[i]; p = p +% 1u8;` strength-reduces `LINE[p]` to a running pointer.
    // 3. `(val as bcd<2>).digits_msd_padded()` unrolls to straight-line nibble extracts.
    let src = r#"
        struct FillOp { col: u8, y: u8, w: u8, h: u8, color: u8 }
        static mut LINE: [u8; 44] = [0u8; 44];
        static mut LAST_SUM: u8 = 0u8;

        #[inline(never)]
        fn sink_op(op: &FillOp) {
            LAST_SUM = op.col +% op.y +% op.w +% op.h +% op.color;
        }

        #[inline(never)]
        fn put_str(pos: u8, s: &const [u8]) {
            let mut p: u8 = pos;
            for i in 0u16..s.len() {
                LINE[p] = s[i];
                p = p +% 1u8;
            }
        }

        #[inline(never)]
        fn put_2d(pos: u8, val: u8) {
            let mut p: u8 = pos;
            for d in (val as bcd<2>).digits_msd_padded() {
                LINE[p] = b'0' +% d;
                p = p +% 1u8;
            }
        }

        #[inline(never)]
        fn fill_box(col: u8, y: u8, w: u8, h: u8, color: u8) {
            let op: FillOp = FillOp { col: col, y: y, w: w, h: h, color: color };
            sink_op(&op);
        }

        pub fn run() -> u8 {
            put_str(0u8, b"HI");
            put_2d(4u8, 42u8);
            fill_box(1u8, 2u8, 3u8, 4u8, 5u8);
            fill_box(1u8, 2u8, 3u8, 4u8, 5u8);
            fill_box(1u8, 2u8, 3u8, 4u8, 5u8);
            LAST_SUM
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let fn_body = |name: &str| -> &str {
        out.asm_listing
            .split(&format!("{name}:\n"))
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name}"))
            .split("\n\n")
            .next()
            .unwrap()
    };

    // 1. put_str: either lowers to `ldir` (#412) or direct `ld b, c` without spills
    let put_str_body = fn_body("put_str");
    assert!(
        put_str_body.contains("ldir")
            || (put_str_body.contains("ld b, c") && !put_str_body.contains("ld (__aun_ram")),
        "put_str should lower to `ldir` (#412) or move len directly with `ld b, c`:\n{put_str_body}"
    );
    let put_str_loop = put_str_body.split("put_str_bb2:\n").nth(1).unwrap_or("");
    assert!(
        !put_str_loop.contains("add hl, de"),
        "put_str loop should use a running pointer instead of recomputing &LINE[p]:\n{put_str_body}"
    );

    // 2. put_2d: unrolled bcd<2> digits_msd_padded() with zero branches
    let put_2d_body = fn_body("put_2d");
    assert!(
        !put_2d_body.contains("jr ") && !put_2d_body.contains("jp "),
        "put_2d should unroll bcd<2>.digits_msd_padded() without loop branches:\n{put_2d_body}"
    );

    // 3. fill_box: all 5 register params stored straight into FillOp (exact 5 stores, no param spills;
    //    either direct `ld (__aun_ram + k), r` or HL-walked `ld (hl), r`).
    let fill_box_body = fn_body("fill_box");
    let store_count =
        fill_box_body.matches("ld (__aun_ram").count() + fill_box_body.matches("ld (hl), ").count();
    assert_eq!(
        store_count, 5,
        "fill_box should store 5 reg params straight into FillOp (got {store_count} stores):\n{fill_box_body}"
    );

    // Runtime verification
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
    assert_eq!(cpu.a, 15);
    let line_addr = out.symbols["LINE"] as usize;
    assert_eq!(cpu.ram[line_addr], b'H');
    assert_eq!(cpu.ram[line_addr + 1], b'I');
    assert_eq!(cpu.ram[line_addr + 4], b'4');
    assert_eq!(cpu.ram[line_addr + 5], b'2');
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
fn z80_e2e_issue114_fixed_mul_hook_and_trunc_rounding() {
    // 1. Built-in #[fixed_rounding(trunc)] vs default floor on Z80 (both q8_8 and q10_6).
    let src = r#"
        #[inline(never)]
        fn mul_q88_floor(a: q8_8, b: q8_8) -> q8_8 {
            a *% b
        }

        #[inline(never)]
        #[fixed_rounding(trunc)]
        fn mul_q88_trunc(a: q8_8, b: q8_8) -> q8_8 {
            a *% b
        }

        #[inline(never)]
        fn mul_q106_floor(a: q10_6, b: q10_6) -> q10_6 {
            a *% b
        }

        #[inline(never)]
        #[fixed_rounding(trunc)]
        fn mul_q106_trunc(a: q10_6, b: q10_6) -> q10_6 {
            a *% b
        }

        pub fn main() -> u16 {
            // q8_8: -0.5 (-128) * 0.004 (1) = -128/256 -> floor = -1, trunc = 0
            let f8: i16 = mul_q88_floor(-0.5q8_8, 0.004q8_8).raw();
            let t8: i16 = mul_q88_trunc(-0.5q8_8, 0.004q8_8).raw();
            // q8_8 exact: -1.5 (-384) * 0.5 (128) = -49152/256 = -192 (exact in both!)
            let e8: i16 = mul_q88_trunc(-1.5q8_8, 0.5q8_8).raw();
            // q10_6: -0.5 (-32) * 0.016 (1) = -32/64 -> floor = -1, trunc = 0
            let f6: i16 = mul_q106_floor(-0.5q10_6, 0.016q10_6).raw();
            let t6: i16 = mul_q106_trunc(-0.5q10_6, 0.016q10_6).raw();
            // Check all 5 values and pack result bits: expect 0x001F
            let mut ok: u16 = 0u16;
            if f8 == -1i16 { ok = ok | 1u16; }
            if t8 == 0i16 { ok = ok | 2u16; }
            if e8 == -192i16 { ok = ok | 4u16; }
            if f6 == -1i16 { ok = ok | 8u16; }
            if t6 == 0i16 { ok = ok | 16u16; }
            ok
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
    assert!(
        out.asm_listing.contains("__aun_mulfix_s16_trunc"),
        "expected __aun_mulfix_s16_trunc helper:\n{}",
        out.asm_listing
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #114");
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x001F,
        "Z80 mismatch on #114:\n{}",
        out.asm_listing
    );

    // 2. Custom #[fixed_mul(q8_8)] extern "asm" hook linked with external ASM routine.
    let hook_src = r#"
        extern "asm" {
            #[fixed_mul(q8_8)]
            #[wcet(50T)]
            fn custom_fmul_q88(a: q8_8 in HL, b: q8_8 in DE) -> q8_8 in HL clobbers(AF, HL);
        }

        pub fn main() -> u16 {
            let r: q8_8 = 1.0q8_8 *% 2.0q8_8;
            r.raw() as u16
        }
    "#;
    let ext_asm = aun_z80::ExternalAsm {
        name: "custom_fmul.s".to_string(),
        source: r#"
.area _CODE
custom_fmul_q88::
    add hl, de
    ret
"#
        .to_string(),
        is_startup: false,
        owner_state: None,
    };
    let prog_h = aun_front::compile_str(0, hook_src).expect("front hook");
    let out_h = aun_z80::compile_z80_with_external_asms(
        &prog_h,
        &[ext_asm],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 hook");
    assert!(
        out_h.asm_listing.contains("call custom_fmul_q88")
            || out_h.asm_listing.contains("jp custom_fmul_q88"),
        "#[fixed_mul(q8_8)] must emit call/tail-jump to bound extern even for constant operands:\n{}",
        out_h.asm_listing
    );
    let mut cpu2 = Z80::new();
    let mut hal2 = MockHal::default();
    cpu2.ram[out_h.code_origin as usize..out_h.code_origin as usize + out_h.resident_bin.len()]
        .copy_from_slice(&out_h.resident_bin);
    cpu2.sp = 0xBFFF;
    cpu2.write8(0xFFFF, 0x76);
    cpu2.push16(0xFFFF);
    cpu2.pc = out_h.code_origin;
    cpu2.halted = false;
    while !cpu2.halted {
        assert!(cpu2.steps < 50_000, "Z80 timeout on #114 hook");
        cpu2.step(&mut hal2);
    }
    // custom_fmul_q88 returns HL + DE = 0x0100 + 0x0200 = 0x0300 (proving the custom hook ran!)
    assert_eq!(
        cpu2.hl(),
        0x0300,
        "Z80 hook mismatch on #114:\n{}",
        out_h.asm_listing
    );
}

#[test]
fn z80_e2e_issue416_dual_coindexed_predec_loop_promotes_ptrs_and_djnz() {
    // #416: `while j > 0 { j = j -% 1; let idx = j +% 4; G_HUD.score_digits[idx] = ... + tmp[j] + carry }`
    // should OSR both arrays into decrementing walking pointers (IX + IY) with `field_disp == 0`,
    // sink `j -= 1` to the latch for `djnz`, and avoid spilling the loop counter / pointers to RAM.
    let src = r#"
        struct HudState {
            score_digits: [u8; 9],
        }
        static mut G_HUD: HudState = HudState { score_digits: [0u8; 9] };

        #[inline(never)]
        fn hud_score_digits_add_u16(delta_in: u16) {
            let mut delta: u16 = delta_in;
            let mut tmp: [u8; 5] = [0u8; 5];
            let mut k: u8 = 5u8;
            while k > 0u8 {
                k = k -% 1u8;
                let q: u16 = delta / 10u16;
                tmp[k] = (delta -% (q *% 10u16)) as u8;
                delta = q;
            }
            let mut carry: u8 = 0u8;
            let mut j: u8 = 5u8;
            while j > 0u8 {
                j = j -% 1u8;
                let idx: u8 = j +% 4u8;
                let mut s: u8 = G_HUD.score_digits[idx] +% tmp[j] +% carry;
                if s >= 10u8 {
                    s = s -% 10u8;
                    carry = 1u8;
                } else {
                    carry = 0u8;
                }
                G_HUD.score_digits[idx] = s;
            }
        }

        pub fn main() -> u16 {
            G_HUD.score_digits[4] = 1u8;
            G_HUD.score_digits[5] = 2u8;
            G_HUD.score_digits[6] = 3u8;
            G_HUD.score_digits[7] = 4u8;
            G_HUD.score_digits[8] = 5u8;
            hud_score_digits_add_u16(9876u16);
            // 12345 + 9876 = 22221
            let mut acc: u16 = 0u16;
            for i in 4u8..9u8 {
                acc = acc *% 10u16 +% (G_HUD.score_digits[i] as u16);
            }
            acc
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #416");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80 #416");

    let fn_asm = out
        .asm_listing
        .split("hud_score_digits_add_u16:\n")
        .nth(1)
        .expect("hud_score_digits_add_u16 asm")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        (fn_asm.contains("dec ix") && fn_asm.contains("dec iy"))
            || (fn_asm.contains("dec hl") && fn_asm.contains("dec de")),
        "expected #416 dual co-indexed pre-decrement loop to promote both pointers to registers (IX/IY or HL/DE'):\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("djnz "),
        "expected #416 pre-decrement countdown loop to sink j -= 1 and emit djnz:\n{fn_asm}"
    );
    let loop2_asm = fn_asm
        .split("hud_score_digits_add_u16_bb5:\n")
        .nth(1)
        .expect("loop2 asm");
    assert!(
        !loop2_asm.contains("__aun_ram"),
        "expected #416 dual-pointer loop body to have zero RAM spills:\n{loop2_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #416");
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        22221,
        "12345 + 9876 must equal 22221 on Z80 (#416):\n{fn_asm}"
    );
}

#[test]
fn z80_e2e_issue422_hud_put_str_ldir_no_ram_spills() {
    let src = r#"
        static mut LINE: [u8; 40] = [0x20u8; 40];
        static mut LINE_FIXED: [u8; 40] @ 0xF100u16;

        #[inline(never)]
        fn hud_put_str(pos: u8, s: &const [u8]) {
            let mut p: u8 = pos;
            let mut i: u8 = 0u8;
            while (i as u16) < s.len() {
                LINE[p] = s[i];
                p = p +% 1u8;
                i = i +% 1u8;
            }
        }

        #[inline(never)]
        fn hud_put_str_fixed(pos: u8, s: &const [u8]) {
            let mut p: u8 = pos;
            let mut i: u8 = 0u8;
            while (i as u16) < s.len() {
                LINE_FIXED[p] = s[i];
                p = p +% 1u8;
                i = i +% 1u8;
            }
        }

        pub fn main() -> u8 {
            hud_put_str(4u8, "HI!");
            hud_put_str(0u8, "");
            hud_put_str_fixed(4u8, "OK!");
            hud_put_str_fixed(0u8, "");
            LINE[4] +% LINE[5] +% LINE[6] +% LINE_FIXED[4] +% LINE_FIXED[5] +% LINE_FIXED[6]
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #422");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80 #422");

    let slice_fn = |name: &str| {
        let marker = format!("{name}:\n");
        out.asm_listing
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name} asm in:\n{}", out.asm_listing))
            .split("\n\n")
            .next()
            .unwrap()
    };

    let reloc_asm = slice_fn("hud_put_str");
    assert!(
        reloc_asm.contains("ldir"),
        "expected #422 hud_put_str to use ldir:\n{reloc_asm}"
    );
    assert!(
        !reloc_asm.contains("(__aun_ram"),
        "expected #422 hud_put_str to have zero RAM arg spills:\n{reloc_asm}"
    );

    let fixed_asm = slice_fn("hud_put_str_fixed");
    assert!(
        fixed_asm.contains("ldir") && fixed_asm.contains("ld h, 0xF1"),
        "expected #422 page-aligned hud_put_str_fixed to fold 0xF100+a via ld h, 0xF1 + ldir:\n{fixed_asm}"
    );
    assert!(
        !fixed_asm.contains("(__aun_ram") && !fixed_asm.contains("add hl, de"),
        "expected #422 hud_put_str_fixed to have zero RAM spills and no add hl, de:\n{fixed_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #422");
        cpu.step(&mut hal);
    }
    let expected = b'H'
        .wrapping_add(b'I')
        .wrapping_add(b'!')
        .wrapping_add(b'O')
        .wrapping_add(b'K')
        .wrapping_add(b'!');
    assert_eq!(
        cpu.a, expected,
        "hud_put_str result mismatch (#422):\n{reloc_asm}\n---\n{fixed_asm}"
    );
}

#[test]
fn z80_e2e_issue423_mul16_outlines_shared_helper_under_size() {
    let src = r#"
        #[inline(never)]
        fn mul_a(x: u16, y: u16) -> u16 { x *% y }
        #[inline(never)]
        fn mul_b(x: u16, y: u8) -> u16 { x *% (y as u16) }
        #[inline(never)]
        fn mul_c(x: u16, y: u16) -> u16 { (x +% 1u16) *% y }

        pub fn main() -> u16 {
            mul_a(300u16, 45u16) +% mul_b(1234u16, 17u8) +% mul_c(200u16, 19u16)
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #423");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80 #423");

    assert!(
        out.asm_listing.contains("__aun_mul16:")
            && (out.asm_listing.contains("call __aun_mul16")
                || out.asm_listing.contains("jp __aun_mul16")),
        "expected #423 --opt=size to outline mul16/mul16x8 to shared __aun_mul16:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("_mul16_lp_") && !out.asm_listing.contains("_mul16x8_lp_"),
        "expected #423 zero inline mul16/mul16x8 loops under --opt=size:\n{}",
        out.asm_listing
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #423");
        cpu.step(&mut hal);
    }
    let expected = 300u16
        .wrapping_mul(45)
        .wrapping_add(1234u16.wrapping_mul(17))
        .wrapping_add(201u16.wrapping_mul(19));
    assert_eq!(cpu.hl(), expected, "mul16 helper result mismatch (#423)");
}

#[test]
fn z80_e2e_issue424_u32_global_add_direct_store() {
    let src = r#"
        static mut G_SCORE: u32 @ 0xF04Fu16;
        static mut G_DELTA: u32 @ 0xF053u16;

        #[inline(never)]
        fn add_score() {
            G_SCORE = G_SCORE +% G_DELTA;
        }

        pub fn main() -> u16 {
            G_SCORE = 0x0001_FFFEu32;
            G_DELTA = 0x0002_0005u32;
            add_score();
            ((G_SCORE >> 16u32) as u16) +% (G_SCORE as u16)
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #424");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80 #424");

    let fn_asm = out
        .asm_listing
        .split("add_score:\n")
        .nth(1)
        .expect("add_score asm")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !fn_asm.contains("__aun_ram"),
        "expected #424 add_score to direct-store u32 add results without __aun_ram spills:\n{fn_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #424");
        cpu.step(&mut hal);
    }
    // 0x0001_FFFE + 0x0002_0005 = 0x0004_0003 -> hi (0x0004) + lo (0x0003) = 7
    assert_eq!(cpu.hl(), 7, "u32 global add mismatch (#424):\n{fn_asm}");
}

#[test]
fn z80_e2e_issue425_aligned256_struct_subarray_low_byte_add() {
    let src = r#"
        struct HudWork {
            pad: [u8; 44],
            score_digits: [u8; 9],
        }
        static mut G_HUD: HudWork @ 0xF100u16;

        #[inline(never)]
        fn write_digit(idx: u8, val: u8) {
            G_HUD.score_digits[idx] = val;
        }

        #[inline(never)]
        fn read_digit(idx: u8) -> u8 {
            G_HUD.score_digits[idx]
        }

        pub fn main() -> u8 {
            write_digit(0u8, 3u8);
            write_digit(8u8, 9u8);
            read_digit(0u8) +% read_digit(8u8)
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #425");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80 #425");

    for name in ["write_digit", "read_digit"] {
        let marker = format!("{name}:\n");
        let fn_asm = out
            .asm_listing
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name}"))
            .split("\n\n")
            .next()
            .unwrap();
        assert!(
            fn_asm.contains("add a, 0x2C") && fn_asm.contains("ld h, 0xF1"),
            "expected #425 {name} to use 8-bit add a, 0x2C + ld h, 0xF1:\n{fn_asm}"
        );
        assert!(
            !fn_asm.contains("add hl, de") && !fn_asm.contains("0xF12C"),
            "expected #425 {name} not to emit 16-bit ld de, 0xF12C; add hl, de:\n{fn_asm}"
        );
    }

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
        assert!(cpu.steps < 50_000, "Z80 timeout on #425");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 12, "aligned256 sub-array result mismatch (#425)");
}

#[test]
fn z80_e2e_issues429_430_431_432_mul16_dec16z_zero_init_rla_and_page_fold() {
    let src = r#"
        static mut T1: u16 @ 0xEC8Au16;
        static mut T2: u16 @ 0xEC8Cu16;
        static mut T3: u16 @ 0xEC8Eu16;
        static mut FIRED: u8 @ 0xEC90u16;
        static mut BUF: [u8; 16] @ 0xEC00u16;

        #[inline(never)]
        fn mul_balanced_a(a: u16, b: u16) -> u16 { a *% b }
        #[inline(never)]
        fn mul_balanced_b(a: u16, b: u16) -> u16 { (a +% 1u16) *% b }

        #[inline(never)]
        fn tick_timers() {
            if T1 != 0u16 {
                T1 = T1 -% 1u16;
                if T1 == 0u16 { FIRED = FIRED | 1u8; }
            }
            if T2 != 0u16 {
                T2 = T2 -% 1u16;
                if T2 == 0u16 { FIRED = FIRED | 2u8; }
            }
            if T3 != 0u16 {
                T3 = T3 -% 1u16;
                if T3 == 0u16 { FIRED = FIRED | 4u8; }
            }
        }

        #[inline(never)]
        fn shr4_u8(x: u16) -> u8 { (x >> 4u16) as u8 }

        #[inline(never)]
        fn read_buf(i: u8) -> u8 { BUF[i] }

        pub fn main() -> u16 {
            T1 = 0u16;
            T2 = 1u16;
            T3 = 2u16;
            FIRED = 0u8;
            tick_timers();
            BUF[3u8] = shr4_u8(0x0AB0u16);
            let m = mul_balanced_a(20u16, 30u16) +% mul_balanced_b(10u16, 5u16);
            m +% (FIRED as u16) +% (read_buf(3u8) as u16) +% T3
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #429-#432");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80 #429-#432");

    // #429.1: balanced mode outlines mul16 to shared `__aun_mul16`
    assert!(
        out.asm_listing.contains("__aun_mul16:") && !out.asm_listing.contains("_mul16_lp_"),
        "issue #429.1: expected balanced mode to share __aun_mul16:\n{}",
        out.asm_listing
    );
    // #430: 3x 16-bit countdowns outline to `__aun_dec16_z`
    assert!(
        out.asm_listing.contains("__aun_dec16_z:")
            && out.asm_listing.matches("call __aun_dec16_z").count() == 3,
        "issue #430: expected 3x 16-bit countdowns outlined to __aun_dec16_z:\n{}",
        out.asm_listing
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #429-#432");
        cpu.step(&mut hal);
    }
    // T1=0 (stays 0, no fire), T2=1->0 (fires bit 1 => FIRED=2), T3=2->1 (no fire, T3=1)
    // shr4_u8(0x0AB0) = 0xAB (171), m = 600 + 55 = 655
    // total = 655 + 2 + 171 + 1 = 829
    assert_eq!(
        cpu.hl(),
        829,
        "result mismatch on #429-#432:\n{}",
        out.asm_listing
    );
    assert_eq!(cpu.read16(0xEC8A), 0);
    assert_eq!(cpu.read16(0xEC8C), 0);
    assert_eq!(cpu.read16(0xEC8E), 1);
    assert_eq!(cpu.read8(0xEC90), 2);
}
