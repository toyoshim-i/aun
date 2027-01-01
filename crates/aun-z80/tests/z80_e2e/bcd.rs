//! Packed BCD arithmetic, conversion and digit access.

use super::*;

#[test]
fn z80_e2e_bcd_odd_even_arithmetic_and_decimal_shifts() {
    for digits in [1u8, 2, 3, 4, 15, 16] {
        let src = format!(
            r#"
            static mut A:bcd<{digits}>;static mut B:bcd<{digits}>;
            static mut SUM:bcd<{digits}>;static mut DIFF:bcd<{digits}>;
            static mut SAT:bcd<{digits}>;static mut LEFT:bcd<{digits}>;static mut RIGHT:bcd<{digits}>;
            static mut TEXT:[u8;{digits}];
            pub fn main(){{SUM=A+%B;DIFF=A-%B;SAT=A+|B;LEFT=A<<1u8;RIGHT=A>>1u8;A.to_ascii(&mut TEXT);}}
        "#
        );
        let p = aun_front::compile_str(0, &src).unwrap_or_else(|e| panic!("{e:#?}"));
        let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
        assert!(out.asm_listing.contains("daa"));
        assert!(out.asm_listing.contains("rld"));
        if digits > 1 {
            assert!(out.asm_listing.contains("rrd"));
        }
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let modulus = aun_ir::bcd::modulus(digits);
        let n = usize::from(digits).div_ceil(2);
        for (a, b) in [
            (0, 1),
            (9, 1),
            (modulus - 1, 1),
            (modulus / 2, modulus / 2),
            (modulus - 1, modulus - 1),
            (modulus / 3, modulus / 7),
        ] {
            for (name, v) in [("A", a), ("B", b)] {
                for (i, byte) in aun_ir::bcd::pack(v as i64, digits).iter().enumerate() {
                    cpu.write8(addr(name) + i as u16, *byte);
                }
            }
            cpu.sp = 0xf000;
            cpu.write8(0xffff, 0x76);
            cpu.push16(0xffff);
            cpu.pc = out.symbols["main"];
            cpu.halted = false;
            let start = cpu.steps;
            let mut min_sp = cpu.sp;
            while !cpu.halted {
                assert!(cpu.steps - start < 200000);
                cpu.step(&mut hal);
                if !cpu.halted {
                    min_sp = min_sp.min(cpu.sp);
                }
            }
            assert_eq!(cpu.sp, 0xf000);
            assert!(
                0xf000 - min_sp
                    <= out
                        .max_stack_bytes
                        .expect("complete final-code stack bound"),
                "digits={digits}: used {}, bound {}",
                0xf000 - min_sp,
                out.max_stack_bytes
                    .expect("complete final-code stack bound")
            );
            for (name, v) in [
                ("SUM", (a + b) % modulus),
                ("DIFF", (a + modulus - b) % modulus),
                ("SAT", (a + b).min(modulus - 1)),
                ("LEFT", a * 10 % modulus),
                ("RIGHT", a / 10),
            ] {
                let got: Vec<_> = (0..n).map(|i| cpu.read8(addr(name) + i as u16)).collect();
                assert_eq!(
                    got,
                    aun_ir::bcd::pack(v as i64, digits),
                    "{name} digits={digits} a={a} b={b}"
                );
            }
            let got: Vec<_> = (0..digits)
                .map(|i| cpu.read8(addr("TEXT") + u16::from(i)))
                .collect();
            assert_eq!(
                got,
                format!("{a:0width$}", width = usize::from(digits)).as_bytes()
            );
        }
    }
}

#[test]
fn z80_e2e_bcd_decimal_byte_carry_and_borrow_exhaustive() {
    let src = "static mut A:u8;static mut B:u8;static mut C:u8;static mut R:u16;pub fn add(){R=__aun_bcd_byte_add(A,B,C);}pub fn sub(){R=__aun_bcd_byte_sub(A,B,C);}";
    let p = aun_front::compile_str(0, src).unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for a in 0..100 {
        for b in 0..100 {
            for c in 0..=1 {
                for subtract in [false, true] {
                    let a = aun_ir::bcd::pack(a, 2)[0];
                    let b = aun_ir::bcd::pack(b, 2)[0];
                    cpu.write8(addr("A"), a);
                    cpu.write8(addr("B"), b);
                    cpu.write8(addr("C"), c);
                    cpu.call(
                        &mut hal,
                        out.symbols[if subtract { "sub" } else { "add" }],
                        0,
                        2000,
                    );
                    let got = u16::from_le_bytes([cpu.read8(addr("R")), cpu.read8(addr("R") + 1)]);
                    assert_eq!(
                        got,
                        aun_ir::bcd::byte_arithmetic(a, b, c, subtract).unwrap(),
                        "{a:02x} {b:02x} {c} subtract={subtract}"
                    );
                }
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_runtime_integer_conversion_and_checks() {
    let source = r#"
        static mut INPUT:u32;static mut SIGNED:i16;static mut VALUE:bcd<16>;static mut NEG:bcd<5>;
        static mut RESULT:u32;static mut SHIFT:u8;static mut PACKED:[u8;8] @ 0x9400;
        pub fn convert(){VALUE=INPUT as bcd<16>;RESULT=VALUE as u32;NEG=SIGNED as bcd<5>;}
        pub fn checked(){let a:bcd<3>=999;let b:bcd<3>=1;let c:bcd<3>=a+b;RESULT=c as u32;}
        pub fn invalid(){let value:bcd<16>=bcd<16>::from(&PACKED);RESULT=value as u32;}
        pub fn shift(){VALUE=VALUE>>SHIFT;RESULT=VALUE as u32;}
    "#;
    let p = aun_front::compile_str(0, source).unwrap();
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let release = opts.release;
        let out = aun_z80::compile_z80_with_options(&p, &[], opts).unwrap();
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for value in [0u32, 1, 255, 65535, 123456789, u32::MAX] {
            for (i, byte) in value.to_le_bytes().iter().enumerate() {
                cpu.write8(addr("INPUT") + i as u16, *byte);
            }
            cpu.write8(addr("SIGNED"), 0);
            cpu.write8(addr("SIGNED") + 1, 0x80);
            cpu.call(&mut hal, out.symbols["convert"], 0, 500000);
            let got: u32 = u32::from_le_bytes(std::array::from_fn(|i| {
                cpu.read8(addr("RESULT") + i as u16)
            }));
            assert_eq!(got, value, "release={release}");
            let neg: Vec<_> = (0..3).map(|i| cpu.read8(addr("NEG") + i)).collect();
            assert_eq!(neg, aun_ir::bcd::pack(-32768, 5));
        }
        for count in [0u8, 1, 2, 15, 16, 255] {
            let value = 9_876_543_210_123_456u64;
            for (i, byte) in aun_ir::bcd::pack(value as i64, 16).iter().enumerate() {
                cpu.write8(addr("VALUE") + i as u16, *byte);
            }
            cpu.write8(addr("SHIFT"), count);
            cpu.call(&mut hal, out.symbols["shift"], 0, 500000);
            let got = u32::from_le_bytes(std::array::from_fn(|i| {
                cpu.read8(addr("RESULT") + i as u16)
            }));
            let want = if count >= 16 {
                0
            } else {
                value / 10u64.pow(u32::from(count))
            };
            assert_eq!(got, want as u32, "dynamic count={count} release={release}");
        }
        for (entry, expected) in [
            (
                "checked",
                if release {
                    None
                } else {
                    Some(aun_ir::PanicCode::Overflow)
                },
            ),
            ("invalid", Some(aun_ir::PanicCode::InvalidBcd)),
        ] {
            cpu.write8(addr("PACKED"), 0xfa);
            cpu.sp = 0xf000;
            cpu.push16(0xffff);
            cpu.pc = out.symbols[entry];
            cpu.halted = false;
            let start = cpu.steps;
            while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                assert!(cpu.steps - start < 100000);
                cpu.step(&mut hal);
            }
            if let Some(code) = expected {
                assert_eq!(cpu.pc, out.symbols["__aun_panic"]);
                assert_eq!(cpu.a, code as u8);
                let site = p.sites[usize::from(cpu.hl())];
                assert_eq!(site.file_id, 0, "trap must report the caller source");
            } else {
                assert!(cpu.halted);
                assert_eq!(cpu.read8(addr("RESULT")), 0);
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_digit_traversal_cost_and_directions() {
    for n in [3u8, 8] {
        let source = format!(
            r#"
            static mut VALUE:bcd<{n}>;static mut OUT:[u8;{n}] @ 0x9000;static mut COUNT:u8 @ 0x9100;
            pub fn sig_lsd(){{let mut i:u8=0u8;for d in VALUE.digits_lsd(){{OUT[i]=d;i=i+%1u8;}}COUNT=i;}}
            pub fn sig_msd(){{let mut i:u8=0u8;for d in VALUE.digits_msd(){{OUT[i]=d;i=i+%1u8;}}COUNT=i;}}
            pub fn baseline(){{let mut i:u8=0u8;while i<{n}u8{{OUT[i]=VALUE.digit(i);i=i+%1u8;}}}}
            pub fn lsd(){{let mut i:u8=0u8;for d in VALUE.digits_lsd_padded(){{OUT[i]=d;i=i+%1u8;}}}}
            pub fn msd(){{let mut i:u8=0u8;for d in VALUE.digits_msd_padded(){{OUT[i]=d;i=i+%1u8;}}}}
        "#
        );
        let p = aun_front::compile_str(0, &source).unwrap();
        for opts in [CompileOptions::debug(), CompileOptions::release()] {
            let release = opts.release;
            let out = aun_z80::compile_z80_with_options(&p, &[], opts).unwrap();
            let addr = out.globals.iter().find(|g| g.name == "VALUE").unwrap().addr;
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let value = 12345678u64 % aun_ir::bcd::modulus(n);
            for (i, byte) in aun_ir::bcd::pack(value as i64, n).iter().enumerate() {
                cpu.write8(addr + i as u16, *byte);
            }
            let baseline = cpu.call(&mut hal, out.symbols["baseline"], 0, 200000);
            let expected: Vec<_> = (0..n).map(|i| cpu.read8(0x9000 + u16::from(i))).collect();
            let lsd = cpu.call(&mut hal, out.symbols["lsd"], 0, 200000);
            assert_eq!(
                (0..n)
                    .map(|i| cpu.read8(0x9000 + u16::from(i)))
                    .collect::<Vec<_>>(),
                expected
            );
            let msd = cpu.call(&mut hal, out.symbols["msd"], 0, 200000);
            assert_eq!(
                (0..n)
                    .rev()
                    .map(|i| cpu.read8(0x9000 + u16::from(i)))
                    .collect::<Vec<_>>(),
                expected
            );
            eprintln!(
                "digits={n}: baseline={baseline}, lsd={lsd}, msd={msd}, bytes={}",
                out.resident_bin.len()
            );
            // Both paths improved when implicit validity checks were removed.
            // Keep absolute ceilings as well as requiring a win over current digit().
            assert!(lsd <= baseline && msd <= baseline);
            let budget = match (n, release) {
                (3, false) => 1100,
                (3, true) => 800,
                (8, false) => 2800,
                _ => 1900,
            };
            assert!(lsd <= budget, "LSD {lsd} exceeds {budget}");
            assert!(msd <= budget, "MSD {msd} exceeds {budget}");
            assert!(out.resident_bin.len() <= 900);
            assert!(
                out.max_stack_bytes
                    .expect("complete final-code stack bound")
                    <= 32
            );
            for value in [0u64, 12, 123] {
                for (i, byte) in aun_ir::bcd::pack(value as i64, n).iter().enumerate() {
                    cpu.write8(addr + i as u16, *byte);
                }
                for (entry, reverse) in [("sig_msd", false), ("sig_lsd", true)] {
                    cpu.call(&mut hal, out.symbols[entry], 0, 200000);
                    let mut expected: Vec<_> =
                        value.to_string().bytes().map(|b| b - b'0').collect();
                    if reverse {
                        expected.reverse();
                    }
                    assert_eq!(cpu.read8(0x9100) as usize, expected.len());
                    assert_eq!(
                        (0..expected.len())
                            .map(|i| cpu.read8(0x9000 + i as u16))
                            .collect::<Vec<_>>(),
                        expected
                    );
                }
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_add_chain_costs() {
    for n in [3u8, 8, 16] {
        for op in ["+%", "-%", "+|", "-|"] {
            let source = format!(
                "static mut A:bcd<{n}>;static mut B:bcd<{n}>;static mut R:bcd<{n}>;pub fn main(){{R=A{op}B;}}"
            );
            let p = aun_front::compile_str(0, &source).unwrap();
            let out =
                aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            let modulus = aun_ir::bcd::modulus(n);
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let mut pairs = vec![
                (12, 3),
                (modulus - 1, 1),
                (0, 1),
                (modulus - 1, modulus - 1),
            ];
            let mut seed = 0x13ab_1247_90ff_0021u64;
            for _ in 0..32 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let a = seed % modulus;
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                pairs.push((a, seed % modulus));
            }
            for (case, (a, b)) in pairs.into_iter().enumerate() {
                for (name, value) in [("A", a), ("B", b)] {
                    for (i, byte) in aun_ir::bcd::pack(value as i64, n).iter().enumerate() {
                        cpu.write8(addr(name) + i as u16, *byte);
                    }
                }
                cpu.sp = 0xf000;
                cpu.write8(0xffff, 0x76);
                cpu.push16(0xffff);
                cpu.set_hl(0);
                cpu.pc = out.symbols["main"];
                cpu.halted = false;
                let start = cpu.tstates;
                let start_steps = cpu.steps;
                let mut min_sp = cpu.sp;
                while !cpu.halted {
                    assert!(cpu.steps - start_steps < 100000);
                    cpu.step(&mut hal);
                    if !cpu.halted {
                        min_sp = min_sp.min(cpu.sp);
                    }
                    if n % 2 == 1 {
                        assert!(
                            cpu.read8(addr("R") + u16::from(n / 2)) <= 9,
                            "odd padding must remain canonical at every visible store"
                        );
                    }
                }
                assert_eq!(cpu.sp, 0xf000);
                assert!(
                    0xf000 - min_sp
                        <= out
                            .max_stack_bytes
                            .expect("complete final-code stack bound")
                );
                let cycles = cpu.tstates - start;
                let budget = match (n, op.contains('|')) {
                    (3, false) => 1150,
                    (3, true) => 1300,
                    (8, false) => 2900,
                    (8, true) => 3000,
                    (_, false) => 5800,
                    _ => 6000,
                };
                assert!(
                    cycles <= budget,
                    "n={n} op={op} cycles={cycles}, budget={budget}"
                );
                assert!(
                    out.resident_bin.len()
                        <= match n {
                            3 => 330,
                            8 => 500,
                            _ => 920,
                        }
                );
                assert!(
                    out.max_stack_bytes
                        .expect("complete final-code stack bound")
                        <= 12
                );
                let expected = match op {
                    "+%" => (a + b) % modulus,
                    "-%" => (a + modulus - b) % modulus,
                    "+|" => (a + b).min(modulus - 1),
                    _ => (a as i64 - b as i64).max(0) as u64,
                };
                let actual: Vec<_> = (0..n.div_ceil(2))
                    .map(|i| cpu.read8(addr("R") + u16::from(i)))
                    .collect();
                assert_eq!(actual, aun_ir::bcd::pack(expected as i64, n));
                if case < 4 {
                    eprintln!(
                        "BCD n={n} op={op} a={a} b={b}: cycles={cycles} bytes={} stack={}",
                        out.resident_bin.len(),
                        out.max_stack_bytes
                            .expect("complete final-code stack bound")
                    );
                }
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_chain_preserves_checked_failures_and_aliases() {
    for n in [3u8, 8] {
        let src = format!(
            r#"
            static mut A:bcd<{n}>;static mut B:bcd<{n}>;static mut R:bcd<{n}>;static mut RAW:[u8;{bytes}] @ 0x9400;
            pub fn checked(){{R=A+B;}}
            pub fn sat(){{let a:bcd<{n}>=bcd<{n}>::from(&RAW);R=a+|B;}}
            fn mutate()->bcd<{n}>{{R=2;3 as bcd<{n}>}}
            pub fn alias(){{R=R+%mutate();}}
        "#,
            bytes = n.div_ceil(2)
        );
        let p = aun_front::compile_str(0, &src).unwrap();
        for opts in [CompileOptions::debug(), CompileOptions::release()] {
            let release = opts.release;
            let out = aun_z80::compile_z80_with_options(&p, &[], opts).unwrap();
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let write = |cpu: &mut Z80, name: &str, value: u64| {
                for (i, b) in aun_ir::bcd::pack(value as i64, n).iter().enumerate() {
                    cpu.write8(addr(name) + i as u16, *b);
                }
            };
            write(&mut cpu, "R", 1);
            cpu.call(&mut hal, out.symbols["alias"], 0, 100000);
            assert_eq!(cpu.read8(addr("R")), 4);
            for (entry, bad) in [("checked", false), ("sat", true)] {
                write(&mut cpu, "A", aun_ir::bcd::modulus(n) - 1);
                write(&mut cpu, "B", 1);
                write(&mut cpu, "R", 42);
                if bad {
                    cpu.write8(addr("RAW"), 0xfa);
                }
                cpu.sp = 0xf000;
                cpu.write8(0xffff, 0x76);
                cpu.push16(0xffff);
                cpu.pc = out.symbols[entry];
                cpu.halted = false;
                let start = cpu.steps;
                while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                    assert!(cpu.steps - start < 100000);
                    cpu.step(&mut hal);
                }
                if bad || !release {
                    assert_eq!(cpu.pc, out.symbols["__aun_panic"]);
                    assert_eq!(
                        cpu.a,
                        if bad {
                            aun_ir::PanicCode::InvalidBcd
                        } else {
                            aun_ir::PanicCode::Overflow
                        } as u8
                    );
                    let got: Vec<_> = (0..n.div_ceil(2))
                        .map(|i| cpu.read8(addr("R") + u16::from(i)))
                        .collect();
                    assert_eq!(
                        got,
                        aun_ir::bcd::pack(42, n),
                        "destination changed before a failed check"
                    );
                } else {
                    assert!(cpu.halted);
                    assert_eq!(cpu.read8(addr("R")), 0);
                }
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_fast_integer_conversion_all_widths() {
    for n in [1u8, 2, 3, 4, 5, 8, 9, 10, 15, 16] {
        let mut src = format!("static mut R:bcd<{n}>;");
        for ty in ["i8", "u8", "i16", "u16", "i32", "u32"] {
            src.push_str(&format!(
                "static mut V{ty}:{ty};pub fn cv{ty}(){{R=V{ty} as bcd<{n}>;}}"
            ));
        }
        let p = aun_front::compile_str(0, &src).unwrap();
        let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for ty in ["i8", "u8", "i16", "u16", "i32", "u32"] {
            let len = if ty.ends_with('8') {
                1
            } else if ty.ends_with("16") {
                2
            } else {
                4
            };
            let mut values = vec![
                0u32,
                1,
                9,
                10,
                99,
                100,
                255,
                256,
                32767,
                32768,
                65535,
                65536,
                0x7fff_ffff,
                0x8000_0000,
                u32::MAX,
            ];
            if len == 1 {
                values = (0..=255).collect();
            } else {
                let mut seed = 0x9876ab12u32;
                for _ in 0..32 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    values.push(seed);
                }
            }
            for bits in values {
                for (i, b) in bits.to_le_bytes().iter().take(len).enumerate() {
                    cpu.write8(addr(&format!("V{ty}")) + i as u16, *b);
                }
                cpu.sp = 0xf000;
                cpu.write8(0xffff, 0x76);
                cpu.push16(0xffff);
                cpu.pc = out.symbols[&format!("cv{ty}")];
                cpu.halted = false;
                let start = cpu.steps;
                let mut min = cpu.sp;
                while !cpu.halted {
                    assert!(cpu.steps - start < 100000);
                    cpu.step(&mut hal);
                    if !cpu.halted {
                        min = min.min(cpu.sp);
                    }
                }
                assert_eq!(cpu.sp, 0xf000);
                assert!(
                    0xf000 - min
                        <= out
                            .max_stack_bytes
                            .expect("complete final-code stack bound"),
                    "{ty} n={n}: used {}, bound {}",
                    0xf000 - min,
                    out.max_stack_bytes
                        .expect("complete final-code stack bound")
                );
                let value = match ty {
                    "i8" => bits as i8 as i64,
                    "u8" => bits as u8 as i64,
                    "i16" => bits as i16 as i64,
                    "u16" => bits as u16 as i64,
                    "i32" => bits as i32 as i64,
                    _ => i64::from(bits),
                };
                let got: Vec<_> = (0..n.div_ceil(2))
                    .map(|i| cpu.read8(addr("R") + u16::from(i)))
                    .collect();
                assert_eq!(got, aun_ir::bcd::pack(value, n), "{ty} n={n} bits={bits:x}");
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_issue121_whole_score_path() {
    let source = r#"
        static mut BASE:u16;static mut MULT:u16;static mut BUFF:u16;static mut LIL:u8;
        static mut SCORE:u32;static mut PEAK:u32;static mut BSCORE:bcd<10>;static mut BPEAK:bcd<10>;
        static mut LINE:[u8;9] @ 0x9000;
        const POW:[u32;9]=[100000000u32,10000000u32,1000000u32,100000u32,10000u32,1000u32,100u32,10u32,1u32];
        fn pts_u32()->u32{
            let mut pts:u32=((BASE as u32)*(MULT as u32)+5u32)/10u32;
            if BUFF>10u16{pts=(pts*(BUFF as u32)+5u32)/10u32;}
            if LIL>0u8{pts=(pts*7u32)/10u32;}pts
        }
        pub fn cur_add(){SCORE=SCORE+pts_u32();if SCORE>PEAK{PEAK=SCORE;}}
        pub fn bcd_add(){let pts:u32=pts_u32();BSCORE=BSCORE+|(pts as bcd<10>);if BSCORE>BPEAK{BPEAK=BSCORE;}}
        pub fn cur_hud(){
            let mut value:u32=SCORE;let mut seen:bool=false;
            for i in 0u8..9u8{
                let pow:u32=POW[i];let mut digit:u8=0u8;
                #[max_iters(9)] while value>=pow{value=value-%pow;digit=digit+%1u8;}
                if digit!=0u8||seen||i==8u8{LINE[i]=b'0'+%digit;seen=true;}else{LINE[i]=b' ';}
            }
        }
        pub fn bcd_hud(){let mut k:u8=8u8;for digit in BSCORE.digits_lsd(){LINE[k]=b'0'+%digit;k=k-%1u8;}while k!=255u8{LINE[k]=b' ';k=k-%1u8;}}
    "#;
    let p = aun_front::compile_str(0, source).unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let mut total_old = 0;
    let mut total_bcd = 0;
    for (base, mult, buff, lil) in [
        (1200u16, 10u16, 10u16, 0u8),
        (1200, 10, 25, 0),
        (1200, 25, 35, 1),
        (0, 10, 10, 0),
        (65535, 65535, 10, 0),
    ] {
        for score in [123456u32, 98765432] {
            for (name, v, len) in [
                ("BASE", u32::from(base), 2),
                ("MULT", u32::from(mult), 2),
                ("BUFF", u32::from(buff), 2),
                ("LIL", u32::from(lil), 1),
                ("SCORE", score, 4),
                ("PEAK", score + 500, 4),
            ] {
                for (i, b) in v.to_le_bytes().iter().take(len).enumerate() {
                    cpu.write8(addr(name) + i as u16, *b);
                }
            }
            for (name, v) in [("BSCORE", score), ("BPEAK", score + 500)] {
                for (i, b) in aun_ir::bcd::pack(i64::from(v), 10).iter().enumerate() {
                    cpu.write8(addr(name) + i as u16, *b);
                }
            }
            let add_old = cpu.call(&mut hal, out.symbols["cur_add"], 0, 1_000_000);
            let hud_old = cpu.call(&mut hal, out.symbols["cur_hud"], 0, 1_000_000);
            let old_line: Vec<_> = (0..9).map(|i| cpu.read8(0x9000 + i)).collect();
            let add_bcd = cpu.call(&mut hal, out.symbols["bcd_add"], 0, 1_000_000);
            let hud_bcd = cpu.call(&mut hal, out.symbols["bcd_hud"], 0, 1_000_000);
            let bcd_line: Vec<_> = (0..9).map(|i| cpu.read8(0x9000 + i)).collect();
            assert_eq!(bcd_line, old_line);
            for (binary, decimal) in [("SCORE", "BSCORE"), ("PEAK", "BPEAK")] {
                let value =
                    u32::from_le_bytes(std::array::from_fn(|i| cpu.read8(addr(binary) + i as u16)));
                let packed: Vec<_> = (0..5).map(|i| cpu.read8(addr(decimal) + i)).collect();
                assert_eq!(aun_ir::bcd::unpack(&packed, 10), Some(u64::from(value)));
                if binary == "SCORE" {
                    assert_eq!(old_line, format!("{value:>9}").as_bytes());
                }
            }
            let old = add_old + hud_old;
            let new = add_bcd + hud_bcd;
            total_old += old;
            total_bcd += new;
            eprintln!(
                "SCOREPATH base={base} mult={mult} buff={buff} lil={lil} score={score}: u32={add_old}+{hud_old}={old}, bcd={add_bcd}+{hud_bcd}={new}"
            );
            assert!(new < old, "whole path regressed: {new} >= {old}");
        }
    }
    eprintln!(
        "SCOREPATH total: u32={total_old} bcd={total_bcd}, code={} stack={}",
        out.resident_bin.len(),
        out.max_stack_bytes
            .expect("complete final-code stack bound")
    );
}

#[test]
fn z80_e2e_bcd_fast_comparison_all_relations() {
    for n in [1u8, 2, 3, 8, 16] {
        let src = format!(
            r#"static mut A:bcd<{n}>;static mut B:bcd<{n}>;static mut R:u8;
        pub fn main(){{let mut r:u8=0u8;if A==B{{r=r|1u8;}}if A!=B{{r=r|2u8;}}if A<B{{r=r|4u8;}}if A<=B{{r=r|8u8;}}if A>B{{r=r|16u8;}}if A>=B{{r=r|32u8;}}R=r;}}"#
        );
        let p = aun_front::compile_str(0, &src).unwrap();
        let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let modulus = aun_ir::bcd::modulus(n);
        let mut values = vec![0, 1, modulus - 1, modulus / 2];
        for x in [9, 10, 99, 100, 999, 1000] {
            if x < modulus {
                values.push(x);
            }
        }
        for &a in &values {
            for &b in &values {
                for (name, value) in [("A", a), ("B", b)] {
                    for (i, byte) in aun_ir::bcd::pack(value as i64, n).iter().enumerate() {
                        cpu.write8(addr(name) + i as u16, *byte);
                    }
                }
                cpu.call(&mut hal, out.symbols["main"], 0, 100000);
                let expected = if a == b {
                    1 | 8 | 32
                } else if a < b {
                    2 | 4 | 8
                } else {
                    2 | 16 | 32
                };
                assert_eq!(cpu.read8(addr("R")), expected, "n={n}: {a} vs {b}");
            }
        }
    }
}

#[test]
fn z80_e2e_bcd_issue139_to_ascii_and_digits_lsd() {
    let src = r#"
        static mut BSCORE10: bcd<10> = 0;
        static mut DIG: [u8; 10] = [0u8; 10];
        static mut LINE: [u8; 16] @ 0x9000;
        pub fn d10_native_lsd() {
            let mut k: u8 = 9u8;
            for d in BSCORE10.digits_lsd() {
                LINE[k as u16] = b'0' +% d;
                k = k -% 1u8;
            }
            while k != 0xFFu8 {
                LINE[k as u16] = b' ';
                k = k -% 1u8;
            }
        }
        pub fn d10_to_ascii() {
            BSCORE10.to_ascii(&mut DIG);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile");
    let code_asm = out
        .asm_listing
        .split("__aun_startup_init:")
        .next()
        .unwrap_or(&out.asm_listing);
    assert!(
        !code_asm.contains("ldir"),
        "neither d10_to_ascii nor d10_native_lsd should emit ldir operand snapshots:\n{}",
        out.asm_listing
    );
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for &val in &[0u64, 123456, 98765432, 9_999_999_999] {
        for (i, b) in aun_ir::bcd::pack(val as i64, 10).iter().enumerate() {
            cpu.write8(addr("BSCORE10") + i as u16, *b);
        }
        let t_ascii = cpu.call(&mut hal, out.symbols["d10_to_ascii"], 0, 100_000);
        let got_ascii: Vec<u8> = (0..10).map(|i| cpu.read8(addr("DIG") + i)).collect();
        assert_eq!(got_ascii, format!("{val:010}").as_bytes());
        assert!(
            t_ascii <= 620,
            "bcd<10> to_ascii should be ~570 T (was 1,137 T), got {t_ascii} T"
        );

        let t_lsd = cpu.call(&mut hal, out.symbols["d10_native_lsd"], 0, 100_000);
        let got_line: Vec<u8> = (0..10).map(|i| cpu.read8(0x9000 + i)).collect();
        assert_eq!(got_line, format!("{val:>10}").as_bytes());
        eprintln!("issue139 val={val}: to_ascii={t_ascii} T, digits_lsd={t_lsd} T");
    }
}

#[test]
fn z80_e2e_issue120_bcd_small_const_updates_and_checked_direct_dest() {
    // 1. Small constant updates: in-place (+% 1, -% 1, += 1) and out-of-place (R = A +% 1)
    //    across odd (3) and even (8) digit widths.
    for n in [3u8, 8u8] {
        let modulus = aun_ir::bcd::modulus(n);
        let src = format!(
            r#"
            static mut A: bcd<{n}>;
            static mut R: bcd<{n}>;
            pub fn inc_in_place() {{ A = A +% 1; }}
            pub fn dec_in_place() {{ A = A -% 1; }}
            pub fn inc_out_of_place() {{ R = A +% 1; }}
            pub fn checked_add_assign_1() {{ A += 1; }}
            pub fn main() {{ inc_in_place(); }}
            "#
        );
        let prog = aun_front::compile_str(0, &src).expect("front");
        let out =
            aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80");
        assert!(
            !out.asm_listing.contains("__aun_bcd_add_"),
            "n={n} small const updates should lower to BcdChainConst without calling helper:\n{}",
            out.asm_listing
        );
        let code_asm = out
            .asm_listing
            .split("__aun_startup_init:")
            .next()
            .unwrap_or(&out.asm_listing);
        assert!(
            !code_asm.contains("ldir"),
            "n={n} release `A += 1` must eliminate staging MemCopy:\n{}",
            out.asm_listing
        );
        let addr_a = out.globals.iter().find(|g| g.name == "A").unwrap().addr;
        let addr_r = out.globals.iter().find(|g| g.name == "R").unwrap().addr;
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let run_fn =
            |cpu: &mut Z80, hal: &mut MockHal, sym: &str, init_a: u64| -> (u64, u64, u64) {
                for (i, b) in aun_ir::bcd::pack(init_a as i64, n).iter().enumerate() {
                    cpu.write8(addr_a + i as u16, *b);
                }
                for i in 0..u16::from(n.div_ceil(2)) {
                    cpu.write8(addr_r + i, 0);
                }
                cpu.sp = 0xF000;
                cpu.write8(0xFFFF, 0x76);
                cpu.push16(0xFFFF);
                cpu.pc = out.symbols[sym];
                cpu.halted = false;
                let start = cpu.tstates;
                while !cpu.halted {
                    assert!(cpu.steps < 50_000);
                    cpu.step(hal);
                    if n % 2 == 1 {
                        assert!(cpu.read8(addr_a + u16::from(n / 2)) <= 9);
                        assert!(cpu.read8(addr_r + u16::from(n / 2)) <= 9);
                    }
                }
                let cycles = cpu.tstates - start;
                let a_bytes: Vec<u8> = (0..u16::from(n.div_ceil(2)))
                    .map(|i| cpu.read8(addr_a + i))
                    .collect();
                let r_bytes: Vec<u8> = (0..u16::from(n.div_ceil(2)))
                    .map(|i| cpu.read8(addr_r + i))
                    .collect();
                (
                    aun_ir::bcd::unpack(&a_bytes, n).unwrap(),
                    aun_ir::bcd::unpack(&r_bytes, n).unwrap(),
                    cycles,
                )
            };
        // Ordinary case vs all-nine worst case for in-place +1
        let (a1, _, cyc_ord) = run_fn(&mut cpu, &mut hal, "inc_in_place", 123);
        assert_eq!(a1, 124);
        let (a2, _, cyc_nine) = run_fn(&mut cpu, &mut hal, "inc_in_place", modulus - 1);
        assert_eq!(a2, 0);
        assert!(
            cyc_ord < cyc_nine,
            "n={n}: expected early exit on ordinary +1 ({cyc_ord}T) < all-nine ({cyc_nine}T)\n{}",
            out.asm_listing
        );
        // In-place -1: ordinary and full-borrow (0 -> modulus - 1)
        let (a3, _, _) = run_fn(&mut cpu, &mut hal, "dec_in_place", 120);
        assert_eq!(a3, 119);
        let (a4, _, _) = run_fn(&mut cpu, &mut hal, "dec_in_place", 0);
        assert_eq!(a4, modulus - 1);
        // Out-of-place R = A +% 1: upper bytes must be copied accurately!
        let (a5, r5, _) = run_fn(&mut cpu, &mut hal, "inc_out_of_place", modulus - 10);
        assert_eq!(a5, modulus - 10);
        assert_eq!(r5, modulus - 9);
        // Release `A += 1`: works in-place!
        let (a6, _, _) = run_fn(&mut cpu, &mut hal, "checked_add_assign_1", 99);
        assert_eq!(a6, 100);
    }

    // 2. Checked `R = A + B` and `A += B`:
    //    - release (`check_overflow = false`) elides staging `MemCopy`
    //    - debug (`check_overflow = true`) retains staging so overflow trap leaves `A` untouched!
    let checked_src = r#"
        static mut A: bcd<4>;
        static mut B: bcd<4>;
        static mut R: bcd<4>;
        pub fn add_checked() { R = A + B; }
        pub fn add_assign_checked() { A += B; }
        pub fn main() { add_assign_checked(); }
    "#;
    let prog_c = aun_front::compile_str(0, checked_src).expect("front");
    let out_rel = aun_z80::compile_z80_with_options(&prog_c, &[], CompileOptions::release())
        .expect("z80 release");
    let rel_code = out_rel
        .asm_listing
        .split("__aun_startup_init:")
        .next()
        .unwrap_or(&out_rel.asm_listing);
    assert!(
        !rel_code.contains("ldir"),
        "release checked BCD add / += must elide staging ldir:\n{}",
        out_rel.asm_listing
    );
    let out_dbg = aun_z80::compile_z80_with_options(&prog_c, &[], CompileOptions::debug())
        .expect("z80 debug");
    let addr_a_dbg = out_dbg.globals.iter().find(|g| g.name == "A").unwrap().addr;
    let addr_b_dbg = out_dbg.globals.iter().find(|g| g.name == "B").unwrap().addr;
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram
        [out_dbg.code_origin as usize..out_dbg.code_origin as usize + out_dbg.resident_bin.len()]
        .copy_from_slice(&out_dbg.resident_bin);
    // Set A = 9999, B = 1 -> overflow trap in debug mode MUST leave A == 9999!
    for (i, b) in aun_ir::bcd::pack(9999, 4).iter().enumerate() {
        cpu.write8(addr_a_dbg + i as u16, *b);
    }
    for (i, b) in aun_ir::bcd::pack(1, 4).iter().enumerate() {
        cpu.write8(addr_b_dbg + i as u16, *b);
    }
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out_dbg.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000);
        cpu.step(&mut hal);
    }
    assert_ne!(cpu.pc, 0x0000, "debug overflow should trap in __aun_panic");
    let a_after: Vec<u8> = (0..2).map(|i| cpu.read8(addr_a_dbg + i)).collect();
    assert_eq!(
        aun_ir::bcd::unpack(&a_after, 4),
        Some(9999),
        "debug overflow trap must preserve original destination A"
    );
}

#[test]
fn issue247_bcd8_digits_msd_padded_elides_snapshot_and_add_sat_fast() {
    let src = r#"
        static mut OUT: [u8; 48] = [0u8; 48];
        static mut S_SCORE: bcd<8> = 0;
        static mut S_DELTA: bcd<8> = 0;
        static mut S_ODD_A: bcd<5> = 0;
        static mut S_ODD_B: bcd<5> = 0;

        #[inline(never)]
        fn append_bcd8(pos_in: u8, val: bcd<8>) -> u8 {
            let mut pos: u8 = pos_in;
            if pos >= 48u8 {
                return pos;
            }
            for d in val.digits_msd_padded() {
                if pos < 48u8 {
                    OUT[pos] = d +% 48u8;
                    pos = pos +% 1u8;
                }
            }
            pos
        }

        #[inline(never)]
        fn add_score(d: bcd<8>) {
            S_SCORE = S_SCORE +| d;
        }

        #[inline(never)]
        fn sub_score(d: bcd<8>) {
            S_SCORE = S_SCORE -| d;
        }

        #[inline(never)]
        fn add_odd() {
            S_ODD_A = S_ODD_A +| S_ODD_B;
        }

        #[inline(never)]
        fn sub_odd() {
            S_ODD_A = S_ODD_A -| S_ODD_B;
        }

        pub fn main() -> u8 {
            S_SCORE = 12345678;
            S_DELTA = 1000000;
            add_score(S_DELTA);
            let p: u8 = append_bcd8(0u8, S_SCORE);
            if p != 8u8 { return 1u8; }
            if OUT[0] != 49u8 || OUT[1] != 51u8 || OUT[7] != 56u8 { return 2u8; }

            // Saturate add to 99999999
            S_DELTA = 99000000;
            add_score(S_DELTA);
            let _p2: u8 = append_bcd8(8u8, S_SCORE);
            if OUT[8] != 57u8 || OUT[15] != 57u8 { return 3u8; }

            // Normal sub: 99999999 - 12345678 = 87654321
            S_DELTA = 12345678;
            sub_score(S_DELTA);
            let _p3: u8 = append_bcd8(16u8, S_SCORE);
            if OUT[16] != 56u8 || OUT[17] != 55u8 || OUT[23] != 49u8 { return 4u8; }

            // Saturate sub to 00000000
            S_DELTA = 90000000;
            sub_score(S_DELTA);
            let _p4: u8 = append_bcd8(24u8, S_SCORE);
            if OUT[24] != 48u8 || OUT[31] != 48u8 { return 5u8; }

            // Odd-digit bcd<5> saturate add and sub
            S_ODD_A = 95000;
            S_ODD_B = 10000;
            add_odd();
            if (S_ODD_A as u32) != 99999u32 { return 6u8; }
            S_ODD_B = 50000;
            sub_odd();
            if (S_ODD_A as u32) != 49999u32 { return 7u8; }
            S_ODD_B = 60000;
            sub_odd();
            if (S_ODD_A as u32) != 0u32 { return 8u8; }

            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();

    // 1. append_bcd8 must NOT emit a second `ldir` snapshot copy for `digits_msd_padded()`.
    let append_start = out
        .asm_listing
        .find("append_bcd8:")
        .expect("append_bcd8 label");
    let append_tail = &out.asm_listing[append_start..];
    let append_end = append_tail[1..]
        .find("\n__aun_")
        .or_else(|| append_tail[1..].find("\nadd_score:"))
        .map(|i| i + 1)
        .unwrap_or(append_tail.len());
    let append_body = &append_tail[..append_end];
    let ldir_count = append_body.matches("ldir").count();
    assert!(
        ldir_count <= 1,
        "issue #247: append_bcd8 should elide redundant digits_msd_padded() snapshot ldir (got {ldir_count}):\n{append_body}"
    );

    // 2. __aun_bcd_add_8_sat must use `ret nc` with no `rl a` and no `push`/`pop` shuffling.
    let add8_start = out
        .asm_listing
        .find("__aun_bcd_add_8_sat:")
        .expect("__aun_bcd_add_8_sat label");
    let add8_tail = &out.asm_listing[add8_start..];
    let add8_end = add8_tail[1..]
        .find("\n__aun_")
        .map(|i| i + 1)
        .unwrap_or(add8_tail.len());
    let add8_body = &add8_tail[..add8_end];
    assert!(
        add8_body.contains("ret nc"),
        "issue #247: __aun_bcd_add_8_sat must use 1-byte `ret nc`:\n{add8_body}"
    );
    assert!(
        !add8_body.contains("rl a") && !add8_body.contains("push "),
        "issue #247: __aun_bcd_add_8_sat must not emit `rl a` or stack push/pop shuffling:\n{add8_body}"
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
        assert!(cpu.steps < 200_000, "Z80 timeout on #247");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #247 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue545_bcd_snapshot_and_const_elision() {
    // Issue #545: Under `--release` + `OptGoal::Size`, verify all three BCD codegen patterns:
    // 1. Immutable local BCD constant (`let zero: bcd<10> = 0;`) references ROM directly (0 ldir, 0 stores).
    // 2. `&bcd<10>` deref comparisons (`*score >= CONST`) elide snapshot copies and compare against ROM constants.
    // 3. In-place self-updates in a loop (`min_loss = min_loss +| 300000;`) elide the per-iteration
    //    self-snapshot `ldir` and per-iteration constant byte stores.
    let src = r#"
        struct Campaign {
            score: bcd<10>,
        }
        static mut G_CAMPAIGN: Campaign = Campaign { score: 0 };
        static mut G_RANK_SCORE: bcd<10> = 0;
        static mut G_MIN_LOSS: bcd<10> = 0;
        static mut G_ALIAS: bcd<10> = 0;

        #[inline(never)]
        fn check_score_nz() -> u8 {
            let zero: bcd<10> = 0;
            let was_nz: bool = G_CAMPAIGN.score > zero;
            if was_nz { 1u8 } else { 0u8 }
        }

        #[inline(never)]
        fn ct_put_rank(pos: u8, score: &bcd<10>) -> u8 {
            if *score >= 250000000 {
                pos +% 5u8
            } else if *score >= 110000000 {
                pos +% 4u8
            } else if *score >= 45000000 {
                pos +% 3u8
            } else if *score >= 15000000 {
                pos +% 2u8
            } else if *score >= 4000000 {
                pos +% 1u8
            } else {
                pos
            }
        }

        #[inline(never)]
        fn loop_min_loss(stage: u8) {
            let mut min_loss: bcd<10> = 300000;
            let mut s: u8 = stage;
            while s > 1u8 {
                min_loss = min_loss +| 300000;
                s = s -% 1u8;
            }
            G_MIN_LOSS = min_loss;
        }

        #[inline(never)]
        fn bump_alias() -> bcd<10> {
            G_ALIAS = G_ALIAS +| 100;
            10
        }

        #[inline(never)]
        fn check_alias_order() -> u8 {
            G_ALIAS = 50;
            // LHS `G_ALIAS` must be snapshotted (50) BEFORE `bump_alias()` mutates it to 150.
            // Result must be 50 + 10 = 60, not 150 + 10 = 160.
            let r: bcd<10> = G_ALIAS +| bump_alias();
            if r == 60 { 1u8 } else { 0u8 }
        }

        pub fn main() -> u8 {
            // 1. Local zero comparison
            G_CAMPAIGN.score = 0;
            if check_score_nz() != 0u8 { return 1u8; }
            G_CAMPAIGN.score = 1;
            if check_score_nz() != 1u8 { return 2u8; }

            // 2. &bcd<10> rank ladder (all 6 tiers)
            G_RANK_SCORE = 3999999;
            if ct_put_rank(10u8, &G_RANK_SCORE) != 10u8 { return 3u8; }
            G_RANK_SCORE = 4000000;
            if ct_put_rank(10u8, &G_RANK_SCORE) != 11u8 { return 4u8; }
            G_RANK_SCORE = 15000000;
            if ct_put_rank(10u8, &G_RANK_SCORE) != 12u8 { return 5u8; }
            G_RANK_SCORE = 45000000;
            if ct_put_rank(10u8, &G_RANK_SCORE) != 13u8 { return 6u8; }
            G_RANK_SCORE = 110000000;
            if ct_put_rank(10u8, &G_RANK_SCORE) != 14u8 { return 7u8; }
            G_RANK_SCORE = 250000000;
            if ct_put_rank(10u8, &G_RANK_SCORE) != 15u8 { return 8u8; }

            // 3. Loop self-update: stage=1 -> 300000, stage=4 -> 1200000
            loop_min_loss(1u8);
            if G_MIN_LOSS != 300000 { return 9u8; }
            loop_min_loss(4u8);
            if G_MIN_LOSS != 1200000 { return 10u8; }

            // 4. Soundness: mutating call in RHS preserves LHS snapshot
            if check_alias_order() != 1u8 { return 11u8; }

            0u8
        }
    "#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).unwrap();
        prog.opt_goal = goal;
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();

        let extract_fn = |label: &str| -> &str {
            let needle = format!("{label}:");
            let start = out
                .asm_listing
                .find(&needle)
                .unwrap_or_else(|| panic!("missing label {needle} ({goal:?})"));
            let tail = &out.asm_listing[start..];
            let mut end = tail.len();
            for (idx, line) in tail.lines().enumerate().skip(1) {
                let trimmed = line.trim();
                if !trimmed.is_empty()
                    && !trimmed.starts_with('.')
                    && !trimmed.starts_with(';')
                    && !line.starts_with(' ')
                    && !line.starts_with('\t')
                    && trimmed.ends_with(':')
                    && !trimmed.starts_with(&format!("{label}_"))
                {
                    let byte_off = tail.lines().take(idx).map(|l| l.len() + 1).sum::<usize>();
                    end = byte_off.min(tail.len());
                    break;
                }
            }
            &tail[..end]
        };

        // Pattern 1: `check_score_nz` must not emit `ldir` or byte stores for `zero`.
        let check_nz_asm = extract_fn("check_score_nz");
        assert!(
            !check_nz_asm.contains("ldir"),
            "issue #545 ({goal:?}): check_score_nz should elide local zero copy:\n{check_nz_asm}"
        );
        assert!(
            check_nz_asm.contains("__aun_bcd_lit_"),
            "issue #545 ({goal:?}): check_score_nz should compare directly against a ROM BCD literal:\n{check_nz_asm}"
        );

        // Pattern 2: `ct_put_rank` must not emit any `ldir` snapshot copies or RAM literal setups.
        let rank_asm = extract_fn("ct_put_rank");
        assert!(
            !rank_asm.contains("ldir"),
            "issue #545 ({goal:?}): ct_put_rank must not snapshot *score with ldir:\n{rank_asm}"
        );
        assert!(
            rank_asm.contains("__aun_bcd_lit_"),
            "issue #545 ({goal:?}): ct_put_rank must compare directly against ROM BCD literals:\n{rank_asm}"
        );

        // Pattern 3: `loop_min_loss` has at most 2 `ldir` total (init + final store) and 0 inside
        // the loop body containing `call __aun_bcd_add_10_sat`.
        let loop_asm = extract_fn("loop_min_loss");
        let loop_ldir_cnt = loop_asm.matches("ldir").count();
        assert!(
            loop_ldir_cnt <= 2,
            "issue #545 ({goal:?}): loop_min_loss should elide per-iteration self-snapshot ldir (got {loop_ldir_cnt}):\n{loop_asm}"
        );
        let add_call_pos = loop_asm
            .find("call __aun_bcd_add_10_sat")
            .unwrap_or_else(|| panic!("missing add call in loop_min_loss ({goal:?}):\n{loop_asm}"));
        let loop_bb_start = loop_asm[..add_call_pos]
            .rfind("loop_min_loss_bb")
            .unwrap_or(0);
        let loop_bb_end = loop_asm[add_call_pos..]
            .find("\nloop_min_loss_bb")
            .map(|o| add_call_pos + o)
            .unwrap_or(loop_asm.len());
        let loop_body = &loop_asm[loop_bb_start..loop_bb_end];
        assert!(
            !loop_body.contains("ldir"),
            "issue #545 ({goal:?}): loop body must not contain self-snapshot ldir:\n{loop_body}"
        );
        assert!(
            loop_asm.contains("__aun_bcd_lit_"),
            "issue #545 ({goal:?}): loop_min_loss should reference ROM constant 300000:\n{loop_asm}"
        );

        // Execute on Z80 emulator to verify all runtime behavior and evaluation-order soundness.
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
            assert!(cpu.steps < 200_000, "Z80 timeout on #545 ({goal:?})");
            cpu.step(&mut hal);
        }
        assert_eq!(
            cpu.a, 0,
            "issue #545 ({goal:?}) runtime failed at step {}",
            cpu.a
        );
    }
}

#[test]
fn z80_e2e_issue587_shared_bcd_from_int_helpers() {
    // #587: u8/u16 -> bcd<10> under OptGoal::Size share `__aun_bcd_from_10_u32` via a 10B thunk.
    let src = r#"
static mut G_SCORE: bcd<10> = 0;
#[inline(never)] pub fn add_u32(v: u32) { G_SCORE = G_SCORE +| (v as bcd<10>); }
#[inline(never)] pub fn add_u16(v: u16) { G_SCORE = G_SCORE +| (v as bcd<10>); }
#[inline(never)] pub fn add_u8(v: u8) { G_SCORE = G_SCORE +| (v as bcd<10>); }
pub fn main() -> u8 {
    G_SCORE = 0;
    add_u32(123456789u32);
    add_u16(65432u16);
    add_u8(255u8);
    if (G_SCORE as u32) != 123522476u32 { return 1u8; }
    G_SCORE = 0;
    add_u16(0u16);
    add_u8(0u8);
    if (G_SCORE as u32) != 0u32 { return 2u8; }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #587");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let cfg = aun_ir::opt::OptConfig::z80();
    aun_ir::opt::optimize_program_with_config(&mut prog, &cfg);
    aun_ir::opt::strip_disabled_asserts(&mut prog, &cfg, |_| false);
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #587");
    let thunk_start = out
        .asm_listing
        .find("__aun_bcd_from_10_u8:")
        .expect("expected __aun_bcd_from_10_u8 label");
    let u32_start = out
        .asm_listing
        .find("__aun_bcd_from_10_u32:")
        .expect("expected __aun_bcd_from_10_u32 label");
    let thunk = &out.asm_listing[thunk_start..u32_start];
    assert!(
        thunk.contains("call __aun_bcd_from_10_u32") && !thunk.contains("daa"),
        "issue #587: u8/u16 thunk must delegate to __aun_bcd_from_10_u32 without daa:\n{thunk}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
    assert_eq!(cpu.a, 0, "issue #587 Z80 runtime failed at check {}", cpu.a);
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
fn z80_e2e_issue566_bcd_dead_site_store_and_static_msb_fold() {
    let src = r#"
        struct Campaign {
            score: bcd<10>,
            pad: [u8; 13],
            peak_score: bcd<10>,
        }
        static mut G_CAMPAIGN: Campaign @ 0xF050 = Campaign {
            score: 0,
            pad: [0u8; 13],
            peak_score: 0,
        };

        #[inline(never)]
        pub fn add_score_raw(pts: u16) -> u8 {
            let mut delta: bcd<10> = pts as bcd<10>;
            delta = delta << 1u8;
            G_CAMPAIGN.score = G_CAMPAIGN.score +| delta;
            if G_CAMPAIGN.score > G_CAMPAIGN.peak_score {
                G_CAMPAIGN.peak_score = G_CAMPAIGN.score;
                return 1u8;
            }
            0u8
        }

        pub fn main() -> u8 {
            G_CAMPAIGN.score = 100;
            G_CAMPAIGN.peak_score = 250;
            // 100 + (50 << 1) = 100 + 500 = 600 > 250 -> returns 1, peak = 600
            if add_score_raw(50u16) != 1u8 { return 1; }
            if G_CAMPAIGN.score != (600u16 as bcd<10>) { return 2; }
            if G_CAMPAIGN.peak_score != (600u16 as bcd<10>) { return 3; }
            // Reset score below peak, add small delta -> no new peak
            G_CAMPAIGN.score = 10;
            if add_score_raw(5u16) != 0u8 { return 4; }
            if G_CAMPAIGN.score != (60u16 as bcd<10>) { return 5; }
            if G_CAMPAIGN.peak_score != (600u16 as bcd<10>) { return 6; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #566");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #566");

    let fn_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "add_score_raw:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("add_score_raw_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    // Static bcd<10> MSB comparison must fold 0xF050 + 4 = 0xF054 and 0xF062 + 4 = 0xF066
    // directly into immediate loads (no runtime `ld bc, 0x0004; add hl, bc`).
    assert!(
        fn_asm.contains("0xF054") && fn_asm.contains("0xF066") && !fn_asm.contains("ld bc, 0x0004"),
        "issue #566: expected folded static BCD MSB addresses 0xF054 and 0xF066:\n{fn_asm}"
    );
    // Dead `site: u16` stores into callee param slot before `__aun_bcd_add_10_sat` /
    // `__aun_bcd_shl_10_1` must be elided (no `ld hl, 0x00..; ld (__aun_ram + ...), hl` right before call).
    let lines: Vec<&str> = fn_asm.lines().map(|l| l.trim()).collect();
    for (idx, &line) in lines.iter().enumerate() {
        if line.starts_with("call __aun_bcd_add_10_sat")
            || line.starts_with("call __aun_bcd_shl_10_1")
        {
            let window = &lines[idx.saturating_sub(6)..idx];
            assert!(
                !window
                    .windows(2)
                    .any(|w| w[0].starts_with("ld hl, 0x") && w[1].starts_with("ld (__aun_ram +")),
                "issue #566: unexpected dead RAM param store before {line}:\n{fn_asm}"
            );
        }
    }

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
    assert_eq!(cpu.a, 0, "issue #566 Z80 runtime failed at check {}", cpu.a);
}
