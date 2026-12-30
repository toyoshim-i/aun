use super::*;

#[test]
fn z80_e2e_issue132_multi_space_respills_after_resident_growth() {
    // Issue #132: With `overlay_load_align = 256`, if Resident grows slightly between the
    // initial probe (Pass 1) and the final layout (Pass 3), a multi-space state's usable
    // primary window `floor(budget / 256) * 256` can drop by a full 256 B step.
    // The linker must re-run multi-space spilling with the final Resident window whenever
    // secondary spaces still have room, rather than failing with E006.
    let ext_asm = aun_z80::ExternalAsm {
        name: "stub.s".to_string(),
        source: r#"
.area _CODE
copy_blob_stub::
    ld a, b
    or c
    ret z
    ldir
    ret
"#
        .to_string(),
        is_startup: false,
        owner_state: None,
    };

    let build_src = |main_ram_end: u16| -> String {
        format!(
            r#"
        target pc88_respill : z80 {{
            space MainRam : flat @ 0x0100..0x{main_ram_end:04X};
            space SecHigh : flat @ 0xD600..0xDDFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => copy_swap(ops);
        }}

        extern "asm" {{
            fn copy_blob_stub(src: u16 in HL, dst: u16 in DE, len: u16 in BC);
        }}

        fn copy_swap(ops: &const [LoadOp]) {{
            let n: u16 = ops.len();
            let mut i: u16 = 0u16;
            while i < n {{
                let op: LoadOp = ops[i];
                let src: u16 = 0x7000u16 +% ((op.blob_id as u16) << 10u16);
                copy_blob_stub(src, op.dst, op.size);
                i = i +% 1u16;
            }}
        }}

        const LUT_A: [u8; 200] = [1u8; 200];
        const LUT_B: [u8; 200] = [2u8; 200];
        const LUT_C: [u8; 200] = [3u8; 200];
        const LUT_D: [u8; 200] = [4u8; 200];

        #[cold]
        fn work_a(k: u8) -> u8 {{ LUT_A[k as u16] +% LUT_B[k as u16] }}

        #[cold]
        fn work_b(k: u8) -> u8 {{ LUT_C[k as u16] +% LUT_D[k as u16] }}

        #[dispatch(patchable)]
        machine App {{
            initial Boot;
            state Boot;
            #[swap_boundary(MainRam, SecHigh)]
            state S1;
            #[swap_boundary(MainRam, SecHigh)]
            state S2;

            transitions {{
                Boot -> S1;
                Boot -> S2;
                S1 -> S2;
                S2 -> S1;
                S1 -> Boot;
                S2 -> Boot;
            }}

            on Boot {{
                fn step(&mut self, k: u8) -> u8 {{ k }}
                fn aux(&mut self, k: u8) -> u8 {{ k +% 1u8 }}
            }}

            on S1 {{
                fn step(&mut self, k: u8) -> u8 {{ work_a(k) }}
                fn aux(&mut self, k: u8) -> u8 {{ work_a(k +% 1u8) ^ 0x5Au8 }}
            }}

            on S2 {{
                fn step(&mut self, k: u8) -> u8 {{ work_b(k) }}
                fn aux(&mut self, k: u8) -> u8 {{ work_b(k +% 1u8) ^ 0xA5u8 }}
            }}
        }}

        static mut G_APP: App;

        pub fn main(sel: u8) -> u8 {{
            G_APP = App::new();
            if sel == 0u8 {{
                G_APP.transit(S1);
            }} else {{
                G_APP.transit(S2);
            }}
            G_APP.step(4u8) +% G_APP.aux(5u8)
        }}
    "#
        )
    };

    // First measure Resident end with plenty of room, then sweep `MainRam` end right across
    // the 256 B alignment boundary where Resident growth shrinks the primary window by 256 B.
    let probe_src = build_src(0x2FFF);
    let probe_prog = aun_front::compile_str(0, &probe_src).expect("probe compile");
    let probe_out = aun_z80::compile_z80_with_external_asms(
        &probe_prog,
        std::slice::from_ref(&ext_asm),
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x6000,
            overlay_load_align: 256,
            ..CompileOptions::release()
        },
    )
    .expect("probe link");
    let res_end = 0x0100u16 + probe_out.resident_bin.len() as u16;
    // Place MainRam end so primary budget is around 512 B (2 * 256 B), straddling the
    // 256 B alignment step across +/- 24 B in 4 B increments.
    let boundary_end = res_end + 511;
    for delta in (-24i32..=24i32).step_by(4) {
        let end_addr = (boundary_end as i32 + delta) as u16;
        let src = build_src(end_addr);
        let prog = aun_front::compile_str(0, &src).expect("issue #132 source should compile");
        let out = aun_z80::compile_z80_with_external_asms(
            &prog,
            std::slice::from_ref(&ext_asm),
            CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x6000,
                overlay_load_align: 256,
                ..CompileOptions::release()
            },
        )
        .unwrap_or_else(|e| {
            panic!("issue #132 failed at MainRam end 0x{end_addr:04X} (delta={delta}):\n{e}")
        });
        for ovl in &out.overlays {
            assert!(
                ovl.origin <= ovl.budget_end
                    && ovl.aligned_size <= (ovl.budget_end - ovl.origin) as usize + 1,
                "overlay {} in {} exceeded budget at MainRam end 0x{end_addr:04X}",
                ovl.state_name,
                ovl.space_name
            );
        }
    }
}

/// Cross-checks the superoptimizer's instruction semantics (`aun_z80::superopt::exec`), which its
/// exhaustive equivalence proofs rely on, against this file's reference Z80 emulator for every
/// modeled instruction form on random register/flag states (documented flag bits only).
#[test]
fn z80_e2e_superopt_semantics_match_reference_emulator() {
    use aun_z80::lir::{LirItem, parse_zilog_to_lir};
    use aun_z80::superopt::{F_DOCUMENTED, State, exec, is_supported};

    let regs = ["a", "b", "c", "d", "e", "h", "l"];
    let imms = ["0x00", "0x01", "0x0F", "0x7F", "0x80", "0xFF", "0x3C"];
    let mut texts: Vec<String> = Vec::new();
    for d in regs {
        for s in regs {
            texts.push(format!("ld {d}, {s}"));
        }
        for n in imms {
            texts.push(format!("ld {d}, {n}"));
        }
        for op in ["inc", "dec", "sla", "sra", "srl", "rl", "rr"] {
            texts.push(format!("{op} {d}"));
        }
        for b in [0, 3, 7] {
            texts.push(format!("set {b}, {d}"));
            texts.push(format!("res {b}, {d}"));
        }
    }
    for op in [
        "add a,", "adc a,", "sub", "sbc a,", "and", "xor", "or", "cp",
    ] {
        for s in regs.iter().chain(imms.iter()) {
            texts.push(format!("{op} {s}"));
        }
    }
    for t in [
        "neg",
        "cpl",
        "rla",
        "rra",
        "rlca",
        "rrca",
        "scf",
        "ccf",
        "nop",
        "ex de, hl",
    ] {
        texts.push(t.to_string());
    }
    for rr in ["bc", "de", "hl"] {
        texts.push(format!("add hl, {rr}"));
        texts.push(format!("adc hl, {rr}"));
        texts.push(format!("sbc hl, {rr}"));
        texts.push(format!("inc {rr}"));
        texts.push(format!("dec {rr}"));
        texts.push(format!("ld {rr}, 0x8001"));
    }

    let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut checked = 0usize;
    for text in &texts {
        let inst = parse_zilog_to_lir(&format!("    {text}\n"))
            .into_iter()
            .find_map(|it| match it {
                LirItem::Inst(i) => Some(i),
                _ => None,
            })
            .unwrap_or_else(|| panic!("`{text}` did not parse"));
        assert!(is_supported(&inst), "`{text}` should be modeled");
        let effects = inst.effects();
        let code =
            aun_z80::asm::assemble_z80(&format!("    {}\n    halt\n", inst.format_zilog()), 0)
                .unwrap_or_else(|e| panic!("assemble `{text}`: {e}"));
        for _ in 0..400 {
            let r = next().to_le_bytes();
            let init = State { r };
            let mut model = init;
            assert!(exec(&inst, &mut model), "`{text}`");

            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[..code.bytes.len()].copy_from_slice(&code.bytes);
            [cpu.a, cpu.f, cpu.b, cpu.c, cpu.d, cpu.e, cpu.h, cpu.l] = r;
            cpu.pc = 0;
            while !cpu.halted {
                cpu.step(&mut hal);
            }
            let got = [cpu.a, cpu.f, cpu.b, cpu.c, cpu.d, cpu.e, cpu.h, cpu.l];
            // Verify the shared effect description against actual machine-code
            // execution, independently of the instruction match in effects().
            for i in 0..8 {
                let written = if i == 1 {
                    effects.flags_written.bits()
                } else if effects.writes.bits() & (1 << i) != 0 {
                    0xff
                } else {
                    0
                };
                let relevant = if i == 1 { F_DOCUMENTED } else { 0xff };
                assert_eq!(
                    (r[i] ^ got[i]) & relevant & !written,
                    0,
                    "undeclared write by `{text}` to register {i}"
                );
                // A non-input bit must not influence any declared output.
                // exec's semantics are cross-checked against the emulator below.
                for bit in 0..8 {
                    let read = if i == 1 {
                        effects.flags_read.bits() & (1 << bit) != 0
                    } else {
                        effects.reads.bits() & (1 << i) != 0
                    };
                    if read || (i == 1 && F_DOCUMENTED & (1 << bit) == 0) {
                        continue;
                    }
                    let mut alternate = init;
                    alternate.r[i] ^= 1 << bit;
                    assert!(exec(&inst, &mut alternate));
                    for j in 0..8 {
                        let output = if j == 1 {
                            effects.flags_written.bits()
                        } else if effects.writes.bits() & (1 << j) != 0 {
                            0xff
                        } else {
                            0
                        };
                        assert_eq!(
                            (alternate.r[j] ^ model.r[j]) & output,
                            0,
                            "undeclared input to `{text}`: register {i}, bit {bit}, output {j}"
                        );
                    }
                }
            }
            for i in 0..8 {
                let mask = if i == 1 { F_DOCUMENTED } else { 0xFF };
                assert_eq!(
                    model.r[i] & mask,
                    got[i] & mask,
                    "`{text}` reg #{i} from {init:?}: model {:?} vs emulator {got:?}",
                    model.r
                );
            }
            checked += 1;
        }
    }
    assert!(checked > 100_000, "checked {checked} cases");
}

#[test]
fn z80_e2e_issue76_saturating_ops_clamp_on_every_width() {
    // (aun type, zero literal, bytes, signed, fraction bits)
    const TYPES: &[(&str, &str, usize, bool, u32)] = &[
        ("u8", "0u8", 1, false, 0),
        ("i8", "0i8", 1, true, 0),
        ("u16", "0u16", 2, false, 0),
        ("i16", "0i16", 2, true, 0),
        ("u32", "0u32", 4, false, 0),
        ("i32", "0i32", 4, true, 0),
        ("fixed<u8, 4>", "0.0", 1, false, 4),
        ("fixed<i8, 4>", "0.0", 1, true, 4),
        ("fixed<u16, 8>", "0.0", 2, false, 8),
        ("q8_8", "0.0q8_8", 2, true, 8),
        ("q10_6", "0.0q10_6", 2, true, 6),
        ("fixed<u32, 16>", "0.0", 4, false, 16),
        ("fixed<i32, 16>", "0.0", 4, true, 16),
    ];
    const OPS: &[&str] = &["+|", "-|", "*|"];

    // Constant right-hand sides: (type index, literal, raw value)
    const CONSTS: &[(usize, &str, i64)] = &[
        (0, "1u8", 1),
        (0, "7u8", 7),
        (1, "3i8", 3),
        (1, "-5i8", -5),
        (2, "1u16", 1),
        (2, "1000u16", 1000),
        (3, "3i16", 3),
        (3, "-300i16", -300),
        (4, "300u32", 300),
        (4, "100000u32", 100_000),
        (5, "300i32", 300),
        (5, "-100000i32", -100_000),
        (9, "1.5q8_8", 384),
        (9, "-3.0q8_8", -768),
        (10, "4.0q10_6", 256),
    ];

    let expected = |ti: usize, op: &str, a: i64, b: i64| -> i64 {
        let (_, _, bytes, signed, frac) = TYPES[ti];
        let bits = 8 * bytes as u32;
        let (min, max) = if signed {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        } else {
            (0, (1i128 << bits) - 1)
        };
        let raw = match op {
            "+|" => a as i128 + b as i128,
            "-|" => a as i128 - b as i128,
            _ => (a as i128 * b as i128) >> frac,
        };
        raw.clamp(min, max) as i64
    };

    let mut src = String::new();
    let mut main_body = String::new();
    // (function name, type index, op, constant rhs)
    let mut cases: Vec<(String, usize, &str, Option<i64>)> = Vec::new();
    for (ti, &(ty, zero, ..)) in TYPES.iter().enumerate() {
        for g in ["A", "B", "R", "R2", "RA", "RB"] {
            src.push_str(&format!("static mut {g}{ti}: {ty} = {zero};\n"));
        }
        for (oi, &op) in OPS.iter().enumerate() {
            // Nonzero-fraction fixed32 multiplication is explicitly unsupported on Z80.
            if op == "*|" && TYPES[ti].2 == 4 && TYPES[ti].4 > 0 {
                continue;
            }
            let name = format!("op{ti}_{oi}");
            src.push_str(&format!(
                "pub fn {name}() {{ R{ti} = A{ti} {op} B{ti}; }}\n"
            ));
            main_body.push_str(&format!("{name}();\n"));
            cases.push((name, ti, op, None));

            // Operands stay live across the operation and a surrounding loop counter.
            let name = format!("live{ti}_{oi}");
            src.push_str(&format!(
                "pub fn {name}() {{ let a: {ty} = A{ti}; let b: {ty} = B{ti}; \
                 for _i in 0u8..3u8 {{ R{ti} = a {op} b; R2{ti} = a {op} b; }} \
                 RA{ti} = a; RB{ti} = b; }}\n"
            ));
            main_body.push_str(&format!("{name}();\n"));
            cases.push((name, ti, op, None));
        }
    }
    for (ci, &(ti, lit, raw)) in CONSTS.iter().enumerate() {
        for (oi, &op) in OPS.iter().enumerate() {
            let name = format!("k{ci}_{oi}");
            src.push_str(&format!(
                "pub fn {name}() {{ R{ti} = A{ti} {op} {lit}; }}\n"
            ));
            main_body.push_str(&format!("{name}();\n"));
            cases.push((name, ti, op, Some(raw)));
        }
    }
    src.push_str(&format!("pub fn main() {{\n{main_body}}}\n"));

    let prog = aun_front::compile_str(0, &src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    let values = |ti: usize| -> Vec<i64> {
        let (_, _, bytes, signed, _) = TYPES[ti];
        let bits = 8 * bytes as u32;
        let mask = (1u64 << bits) - 1;
        let mut raw: Vec<u64> = vec![
            0,
            1,
            2,
            3,
            15,
            16,
            100,
            127,
            128,
            181,
            182,
            255,
            256,
            300,
            0x7FFF,
            0x8000,
            0xFFFF,
            0x1_0000,
            100_000,
            46_340,
            46_341,
            0x7FFF_FFFF,
            0x8000_0000,
            0x8000_0001,
            0xFFFF_0000,
            0xFFFF_FFFF,
        ];
        raw.extend([1u64, 3, 300, 100_000].map(|v| 0u64.wrapping_sub(v)));
        raw.push(1u64 << (bits - 1));
        raw.push((1u64 << (bits - 1)) - 1);
        let mut out: Vec<i64> = raw
            .into_iter()
            .map(|v| {
                let v = v & mask;
                if signed && (v >> (bits - 1)) != 0 {
                    v as i64 - (1i64 << bits)
                } else {
                    v as i64
                }
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    };

    for (label, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        let addr_of = |name: String| -> u16 {
            out.globals
                .iter()
                .find(|g| g.name == name)
                .unwrap_or_else(|| panic!("missing global {name}"))
                .addr
        };
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);

        let mut failures: Vec<String> = Vec::new();
        for (name, ti, op, konst) in &cases {
            let (ty, _, bytes, signed, _) = TYPES[*ti];
            let entry = *out
                .symbols
                .get(name.as_str())
                .unwrap_or_else(|| panic!("missing {name}"));
            let write = |cpu: &mut Z80, addr: u16, v: i64| {
                for i in 0..bytes {
                    cpu.write8(addr + i as u16, (v >> (8 * i)) as u8);
                }
            };
            let read = |cpu: &Z80, addr: u16| -> i64 {
                let mut v = 0i64;
                for i in 0..bytes {
                    v |= (cpu.ram[addr as usize + i] as i64) << (8 * i);
                }
                if signed && (v >> (8 * bytes - 1)) != 0 {
                    v -= 1i64 << (8 * bytes);
                }
                v
            };
            let rhs_values = konst.map_or_else(|| values(*ti), |k| vec![k]);
            'pairs: for a in values(*ti) {
                for &b in &rhs_values {
                    write(&mut cpu, addr_of(format!("A{ti}")), a);
                    write(&mut cpu, addr_of(format!("B{ti}")), b);
                    cpu.sp = 0xF000;
                    cpu.write8(0xFFFF, 0x76);
                    cpu.push16(0xFFFF);
                    cpu.pc = entry;
                    cpu.halted = false;
                    cpu.steps = 0;
                    while !cpu.halted {
                        assert!(cpu.steps < 100_000, "timeout in {name}");
                        cpu.step(&mut hal);
                    }
                    assert_eq!(cpu.sp, 0xF000, "stack imbalance in {name}");
                    let want = expected(*ti, op, a, b);
                    let mut got = vec![("R", read(&cpu, addr_of(format!("R{ti}"))), want)];
                    if name.starts_with("live") {
                        got.push(("R2", read(&cpu, addr_of(format!("R2{ti}"))), want));
                        got.push(("RA", read(&cpu, addr_of(format!("RA{ti}"))), a));
                        got.push(("RB", read(&cpu, addr_of(format!("RB{ti}"))), b));
                    }
                    if let Some((which, g, w)) = got.into_iter().find(|(_, g, w)| g != w) {
                        failures.push(format!(
                            "{name} [{ty}] {a} {op} {b}: {which} = {g}, want {w}"
                        ));
                        break 'pairs;
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{label} mismatches:\n{}",
            failures.join("\n")
        );
    }
}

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
fn z80_e2e_issue151_u16_div_rem_fuses_to_single_udivmod16() {
    // #151: `x / k` and `x % k` on the same u16 operands (even across an intervening call)
    // must fuse into a single `__aun_udivmod16` call instead of calling `__aun_udiv16` + `__aun_urem16`.
    let src = r#"
        static mut T: u16 = 0u16;
        static mut LINE: [u8; 4] = [0u8; 4];

        #[inline(never)]
        fn put(pos: u8, v: u8) {
            LINE[pos] = v;
        }

        pub fn show(secs: u16) -> u16 {
            T = secs;
            let s: u16 = T;
            put(0u8, (s / 60u16) as u8);
            put(1u8, (s % 60u16) as u8);
            ((LINE[0u8] as u16) << 8u16) | (LINE[1u8] as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            let body = out
                .asm_listing
                .split("show:\n")
                .nth(1)
                .expect("show")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                body.contains("call __aun_udivmod16")
                    && !body.contains("call __aun_udiv16")
                    && !body.contains("call __aun_urem16"),
                "expected single __aun_udivmod16 call in show:\n{body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        for secs in [0u16, 59, 60, 125, 3599, 5999] {
            cpu.call(&mut hal, out.symbols["show"], secs, 100_000);
            let want = (((secs / 60) as u8 as u16) << 8) | ((secs % 60) as u8 as u16);
            assert_eq!(cpu.hl(), want, "[{mode}] show({secs})");
        }
    }
}

#[test]
fn z80_e2e_issue158_size_goal_keeps_16bit_shift_and_cmp_helpers_out_of_line() {
    let src = r#"
        struct Spring { dx: i16, dy: i16, vx: i16, vy: i16 }
        static mut S: Spring = Spring { dx: 0i16, dy: 0i16, vx: 0i16, vy: 0i16 };

        fn step_v(d: i16, v: i16) -> i16 {
            let nv: i16 = v -% (d >> 2i16);
            nv -% (nv >> 3i16)
        }

        fn clamp_d(d: i16) -> i16 {
            if d > 1024i16 { 1024i16 } else if d < -1024i16 { -1024i16 } else { d }
        }

        fn step(sp: &mut Spring) {
            let nvx: i16 = step_v(sp.dx, sp.vx);
            let ndx: i16 = clamp_d(sp.dx +% nvx);
            let nvy: i16 = step_v(sp.dy, sp.vy);
            let ndy: i16 = clamp_d(sp.dy +% nvy);
            sp.dx = ndx; sp.dy = ndy; sp.vx = nvx; sp.vy = nvy;
        }

        pub fn main() {
            step(&mut S);
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");
    assert!(
        out.symbols.contains_key("step_v") && out.symbols.contains_key("clamp_d"),
        "step_v and clamp_d should remain out-of-line under OptGoal::Size:\n{}",
        out.asm_listing
    );
    assert!(
        out.resident_bin.len() <= 160,
        "expected compact size <= 160 B, got {} B:\n{}",
        out.resident_bin.len(),
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue160_saturating_clamp_single_branch_and_both_bounds() {
    let as_sat_src = r#"
        static mut S_LEN: u8 = 0u8;
        pub fn clamp_u8() -> u8 {
            let n: u8 = S_LEN as| u8 in 0..=8;
            n
        }
        pub fn clamp_i16(x: i16) -> i16 {
            x as| i16 in -100..=100
        }
    "#;
    let manual_if_src = r#"
        static mut S_LEN: u8 = 0u8;
        pub fn clamp_u8() -> u8 {
            let n: u8 = if S_LEN < 8u8 { S_LEN } else { 8u8 };
            n
        }
        pub fn clamp_i16(x: i16) -> i16 {
            if x < -100i16 { -100i16 } else if x > 100i16 { 100i16 } else { x }
        }
    "#;
    let mut p_sat = aun_front::compile_str(0, as_sat_src).expect("front sat");
    p_sat.opt_goal = aun_ir::OptGoal::Size;
    let out_sat =
        aun_z80::compile_z80_with_options(&p_sat, &[], CompileOptions::release()).expect("z80 sat");

    let mut p_if = aun_front::compile_str(0, manual_if_src).expect("front if");
    p_if.opt_goal = aun_ir::OptGoal::Size;
    let out_if =
        aun_z80::compile_z80_with_options(&p_if, &[], CompileOptions::release()).expect("z80 if");

    assert!(
        out_sat.resident_bin.len() <= out_if.resident_bin.len(),
        "as| clamp ({} B) should be <= manual if clamp ({} B)\n--- as| ---\n{}\n--- if ---\n{}",
        out_sat.resident_bin.len(),
        out_if.resident_bin.len(),
        out_sat.asm_listing,
        out_if.asm_listing
    );

    // Execute boundary inputs on Z80 emulator to verify exact semantics.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram
        [out_sat.code_origin as usize..out_sat.code_origin as usize + out_sat.resident_bin.len()]
        .copy_from_slice(&out_sat.resident_bin);
    let len_addr = out_sat.symbols["S_LEN"] as usize;
    let fn_u8 = out_sat.symbols["clamp_u8"];
    let fn_i16 = out_sat.symbols["clamp_i16"];

    for (inp, exp) in [(0u8, 0u8), (5, 5), (8, 8), (9, 8), (255, 8)] {
        cpu.ram[len_addr] = inp;
        cpu.call(&mut hal, fn_u8, 0, 10_000);
        assert_eq!(cpu.a, exp, "clamp_u8({inp})");
    }
    for (inp, exp) in [
        (-500i16, -100i16),
        (-100, -100),
        (0, 0),
        (100, 100),
        (500, 100),
    ] {
        cpu.call(&mut hal, fn_i16, inp as u16, 10_000);
        assert_eq!(cpu.hl() as i16, exp, "clamp_i16({inp})");
    }
}

#[test]
fn z80_e2e_issue138_disjoint_if_else_bools_not_bitpacked_and_keep_u8_in_reg() {
    let src = r#"
        struct Capsule {
            active: u8,
            cat: u8,
            sub_id: u8,
        }
        static mut CAPS: [Capsule; 4];
        static mut HAND_ID: [u8; 4] = [0xFFu8; 4];
        static mut HAND_TIER: [u8; 4] = [0u8; 4];
        static mut SCORE: u16 = 0u16;
        static mut LOG: u8 = 0u8;

        #[inline(never)]
        fn fx_a(x: u8) { LOG = LOG +% x; }
        #[inline(never)]
        fn fx_b(x: u8) { LOG = LOG ^ x; }

        #[inline(never)]
        pub fn collect_capsule(slot: u8) {
            let cat: u8 = CAPS[slot as u16].cat;
            let sub_id: u8 = CAPS[slot as u16].sub_id;
            CAPS[slot as u16].active = 0u8;
            fx_a(1u8);
            fx_b(2u8);
            if cat == 0u8 {
                let mut applied: bool = false;
                if sub_id == 1u8 {
                    SCORE = SCORE +% 10u16;
                    applied = true;
                } else if sub_id == 2u8 {
                    SCORE = SCORE +% 20u16;
                    applied = true;
                }
                if !applied {
                    SCORE = SCORE +% 50u16;
                }
            } else {
                let mut done: bool = false;
                for k in 0u8..4u8 {
                    let ki: u16 = k as u16;
                    if HAND_ID[ki] == sub_id && HAND_TIER[ki] < 3u8 {
                        HAND_TIER[ki] = HAND_TIER[ki] +% 1u8;
                        done = true;
                        break;
                    }
                }
                if !done {
                    for k in 0u8..4u8 {
                        let ki: u16 = k as u16;
                        if HAND_ID[ki] == 0xFFu8 {
                            HAND_ID[ki] = sub_id;
                            HAND_TIER[ki] = 1u8;
                            done = true;
                            break;
                        }
                    }
                }
            }
        }

        pub fn main() -> u16 {
            CAPS[0] = Capsule { active: 1u8, cat: 0u8, sub_id: 2u8 };
            CAPS[1] = Capsule { active: 1u8, cat: 1u8, sub_id: 7u8 };
            CAPS[2] = Capsule { active: 1u8, cat: 1u8, sub_id: 7u8 };
            collect_capsule(0u8);
            collect_capsule(1u8);
            collect_capsule(2u8);
            // SCORE = 20, HAND_ID[0] = 7, HAND_TIER[0] = 2 -> 20 + 7 + 2 = 29 (0x001D)
            SCORE +% (HAND_ID[0] as u16) +% (HAND_TIER[0] as u16)
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::opt::optimize_program(&mut prog);
    let cc = prog
        .functions
        .iter()
        .find(|f| f.name == "collect_capsule")
        .unwrap();
    assert!(
        !cc.locals
            .iter()
            .any(|l| l.name.starts_with("__aun_bool_pack_")),
        "disjoint `applied` and `done` bools in `collect_capsule` must not be bit-packed"
    );

    let prog2 = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog2,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80");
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
            "Z80 timeout on #138:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x001D,
        "Z80 mismatch on #138:\n{}",
        out.asm_listing
    );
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
fn z80_e2e_issue198_abs_i16_leaf_preserves_bc_and_uses_hl_directly() {
    let src = r#"
        static mut OUT: [i16; 4] = [0i16, 0i16, 0i16, 0i16];

        #[inline(never)]
        fn abs_i16(v: i16) -> i16 {
            if v < 0i16 { 0i16 -% v } else { v }
        }

        #[inline(never)]
        pub fn dists(ax: i16, ay: i16, n: u8) {
            for i in 0u8..n {
                OUT[i] = abs_i16(ax -% (i as i16)) +% abs_i16(ay);
            }
        }

        pub fn main() -> u8 {
            dists(1i16, -10i16, 4u8);
            // i=0: |1|+|-10|=11, i=1: |0|+10=10, i=2: |-1|+10=11, i=3: |-2|+10=12
            if OUT[0] != 11i16 { return 1u8; }
            if OUT[1] != 10i16 { return 2u8; }
            if OUT[2] != 11i16 { return 3u8; }
            if OUT[3] != 12i16 { return 4u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #198");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #198");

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

    let abs_asm = extract_fn("abs_i16");
    assert!(
        abs_asm.contains("bit 7, h")
            && abs_asm.contains("ret z")
            && !abs_asm.contains("ld b, h")
            && !abs_asm.contains("ld c, l"),
        "issue #198: abs_i16 must operate directly on HL without copying through BC:\n{abs_asm}"
    );
    let dists_asm = extract_fn("dists");
    assert!(
        !dists_asm.contains("push bc"),
        "issue #198: caller dists must not push/pop BC around abs_i16:\n{dists_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #198");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #198 runtime failed at step {}", cpu.a);
}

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
fn z80_e2e_issue206_signed_pow2_div_and_rem() {
    let src = r#"
        #[inline(never)] fn q2(n: i16) -> i16 { n / 2i16 }
        #[inline(never)] fn r2(n: i16) -> i16 { n % 2i16 }
        #[inline(never)] fn q8(n: i16) -> i16 { n / 8i16 }
        #[inline(never)] fn r8(n: i16) -> i16 { n % 8i16 }
        #[inline(never)] fn q256(n: i16) -> i16 { n / 256i16 }
        #[inline(never)] fn r256(n: i16) -> i16 { n % 256i16 }
        #[inline(never)] fn q512(n: i16) -> i16 { n / 512i16 }
        #[inline(never)] fn r512(n: i16) -> i16 { n % 512i16 }
        #[inline(never)] fn q16384(n: i16) -> i16 { n / 16384i16 }
        #[inline(never)] fn r16384(n: i16) -> i16 { n % 16384i16 }

        pub fn main() -> u8 {
            let min_i16: i16 = -32767i16 -% 1i16;
            if q2(min_i16) != -16384i16 || r2(min_i16) != 0i16 { return 1u8; }
            if q2(-3i16) != -1i16 || r2(-3i16) != -1i16 { return 2u8; }
            if q2(-1i16) != 0i16 || r2(-1i16) != -1i16 { return 3u8; }
            if q2(3i16) != 1i16 || r2(3i16) != 1i16 { return 4u8; }

            if q8(min_i16) != -4096i16 || r8(min_i16) != 0i16 { return 5u8; }
            if q8(-9i16) != -1i16 || r8(-9i16) != -1i16 { return 6u8; }
            if q8(-8i16) != -1i16 || r8(-8i16) != 0i16 { return 7u8; }
            if q8(-7i16) != 0i16 || r8(-7i16) != -7i16 { return 8u8; }
            if q8(-1i16) != 0i16 || r8(-1i16) != -1i16 { return 9u8; }
            if q8(0i16) != 0i16 || r8(0i16) != 0i16 { return 10u8; }
            if q8(9i16) != 1i16 || r8(9i16) != 1i16 { return 11u8; }
            if q8(32767i16) != 4095i16 || r8(32767i16) != 7i16 { return 12u8; }

            if q256(min_i16) != -128i16 || r256(min_i16) != 0i16 { return 13u8; }
            if q256(-257i16) != -1i16 || r256(-257i16) != -1i16 { return 14u8; }
            if q256(-256i16) != -1i16 || r256(-256i16) != 0i16 { return 15u8; }
            if q256(-1i16) != 0i16 || r256(-1i16) != -1i16 { return 16u8; }
            if q256(257i16) != 1i16 || r256(257i16) != 1i16 { return 17u8; }

            if q512(min_i16) != -64i16 || r512(min_i16) != 0i16 { return 18u8; }
            if q512(-513i16) != -1i16 || r512(-513i16) != -1i16 { return 19u8; }
            if q512(-512i16) != -1i16 || r512(-512i16) != 0i16 { return 20u8; }
            if q512(-1i16) != 0i16 || r512(-1i16) != -1i16 { return 21u8; }
            if q512(513i16) != 1i16 || r512(513i16) != 1i16 { return 22u8; }

            if q16384(min_i16) != -2i16 || r16384(min_i16) != 0i16 { return 23u8; }
            if q16384(-16385i16) != -1i16 || r16384(-16385i16) != -1i16 { return 24u8; }
            if q16384(-16384i16) != -1i16 || r16384(-16384i16) != 0i16 { return 25u8; }
            if q16384(-1i16) != 0i16 || r16384(-1i16) != -1i16 { return 26u8; }
            if q16384(32767i16) != 1i16 || r16384(32767i16) != 16383i16 { return 27u8; }
            0u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Speed;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
    assert!(
        !out.asm_listing.contains("__aun_sdiv16") && !out.asm_listing.contains("__aun_srem16"),
        "issue #206: speed mode must not call generic divider for signed pow2:\n{}",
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #206");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #206 runtime failed at step {}", cpu.a);

    // Size mode: small pow2-only program avoids pulling in __aun_sdiv16 runtime.
    let small_src = r#"
        #[inline(never)] pub fn quotient(n: i16) -> i16 { n / 8i16 }
        #[inline(never)] pub fn remainder(n: i16) -> i16 { n % 8i16 }
    "#;
    let mut small_prog = aun_front::compile_str(0, small_src).unwrap();
    small_prog.opt_goal = aun_ir::OptGoal::Size;
    let (small_sdas, _, _) =
        aun_z80::compile_z80_sdasz80("divpow", &small_prog, CompileOptions::release()).unwrap();
    assert!(
        !small_sdas.contains("__aun_sdiv16") && !small_sdas.contains("__aun_srem16"),
        "issue #206: size mode without general sdiv16 should omit divider runtime:\n{small_sdas}"
    );

    // Size mode: when a general signed divider is already required, reuse the 6 B call.
    let mixed_src = r#"
        #[inline(never)] pub fn general(n: i16, d: i16) -> i16 { n / d }
        #[inline(never)] pub fn quotient(n: i16) -> i16 { n / 8i16 }
    "#;
    let mut mixed_prog = aun_front::compile_str(0, mixed_src).unwrap();
    mixed_prog.opt_goal = aun_ir::OptGoal::Size;
    let (mixed_sdas, _, _) =
        aun_z80::compile_z80_sdasz80("divmix", &mixed_prog, CompileOptions::release()).unwrap();
    assert!(
        mixed_sdas.contains("jp __aun_sdiv16") || mixed_sdas.contains("call __aun_sdiv16"),
        "issue #206: size mode with general sdiv16 should share runtime:\n{mixed_sdas}"
    );
}

#[test]
fn z80_e2e_issue202_narrow_byte_product_multiplies() {
    let src = r#"
        #[inline(never)] fn mul8wide(a: u8, b: u8) -> u16 { (a as u16) *% (b as u16) }
        #[inline(never)] fn mul16x8_r(a: u16, b: u8) -> u16 { a *% (b as u16) }
        #[inline(never)] fn mul16x8_l(a: u8, b: u16) -> u16 { (a as u16) *% b }
        #[inline(never)] fn lowmul(a: u16, b: u16) -> u8 { (a *% b) as u8 }
        #[inline(never)] fn sat_lowmul(a: u16, b: u16) -> u8 { (a *| b) as u8 }

        pub fn main() -> u8 {
            if mul8wide(0u8, 255u8) != 0u16 { return 1u8; }
            if mul8wide(255u8, 255u8) != 65025u16 { return 2u8; }
            if mul8wide(17u8, 19u8) != 323u16 { return 3u8; }

            if mul16x8_r(0x1234u16, 0x56u8) != (0x1234u16 *% 0x0056u16) { return 4u8; }
            if mul16x8_l(0x56u8, 0x1234u16) != (0x0056u16 *% 0x1234u16) { return 5u8; }
            if mul16x8_r(0xFFFFu16, 0xFFu8) != 0xFF01u16 { return 6u8; }
            if mul16x8_l(0xFFu8, 0xFFFFu16) != 0xFF01u16 { return 7u8; }

            if lowmul(0xA503u16, 0x5A07u16) != 21u8 { return 8u8; }
            if lowmul(0xA5FFu16, 0x5AFFu16) != 1u8 { return 9u8; }
            if lowmul(0x1234u16, 0x5678u16) != ((0x34u8) *% (0x78u8)) { return 10u8; }

            // Saturating multiply must NOT be narrowed to u8: 300 *| 300 = 65535, low byte 0xFF
            // (whereas (300 as u8) *% (300 as u8) = 44 * 44 = 1936 -> 0x90).
            if sat_lowmul(300u16, 300u16) != 0xFFu8 { return 11u8; }
            0u8
        }
    "#;
    // #429 shares __aun_mul16 even in speed mode for cold functions.
    // Exercise both the original cold calls and the hot inline path.
    let hot_src = src.replace("#[inline(never)]", "#[hot] #[inline(never)]");
    for (source, hot) in [(src, false), (hot_src.as_str(), true)] {
        let mut prog = aun_front::compile_str(0, source).unwrap();
        prog.opt_goal = aun_ir::OptGoal::Speed;
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
        if hot {
            assert!(
                out.asm_listing.contains("mul16x8_lp"),
                "issue #202: mul8wide/mul16x8 must use 8-iteration mul16x8 loop:\n{}",
                out.asm_listing
            );
            assert!(
                !out.asm_listing.contains("mul8wide_mul16_lp")
                    && !out.asm_listing.contains("mul16x8_r_mul16_lp")
                    && !out.asm_listing.contains("mul16x8_l_mul16_lp")
                    && !out.asm_listing.contains("lowmul_mul16_lp"),
                "issue #202: byte-product multiplies must not emit 16-iteration mul16_lp:\n{}",
                out.asm_listing
            );
        } else {
            assert!(
                out.asm_listing.contains("__aun_mul16x8:"),
                "issue #429 / #933: cold narrow multiplies should share __aun_mul16x8:\n{}",
                out.asm_listing
            );
        }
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
            assert!(cpu.steps < 50_000, "Z80 timeout on #202");
            cpu.step(&mut hal);
        }
        assert_eq!(
            cpu.a, 0,
            "issue #202 runtime failed (hot={hot}) at step {}",
            cpu.a
        );
    }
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
