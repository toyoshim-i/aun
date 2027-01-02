//! Fixed-point multiplication and constants.

use super::*;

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
        ("q8_8", true, 8, "0.1875q8_8", 48),
        ("q8_8", true, 8, "-0.01953125q8_8", -5),
        ("q8_8", true, 8, "9.0q8_8", 2304),
        ("fixed<u16, 8>", false, 8, "0.4375", 112),
        ("fixed<u16, 8>", false, 8, "0.01171875", 3),
    ];
    let inputs: &[u16] = &[
        0x0000, 0x0001, 0x0002, 0x007F, 0x0080, 0x00FF, 0x0100, 0x0180, 0x1234, 0x7FFF, 0x8000,
        0x8001, 0xFE80, 0xFF00, 0xFF80, 0xFFFE, 0xFFFF,
    ];
    for (i, &(ty, signed, frac, lit, raw_c)) in cases.iter().enumerate() {
        let src = format!(
            "const K: {ty} = {lit};\nstatic mut X: {ty};\nstatic mut R: {ty};\n\
             pub fn main() {{ R = X *% K; }}\n"
        );
        let p = aun_front::compile_str(0, &src).expect("front");
        for vmir_only in [false, true] {
            let opts = CompileOptions {
                vmir_only,
                ..CompileOptions::release()
            };
            let out = aun_z80::compile_z80_with_options(&p, &[], opts).expect("z80");
            // Direct codegen covers fewer constants.
            assert!(
                !out.asm_listing.contains("__aun_mulfix_") || (!vmir_only && i >= 16),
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
fn issue866_omit_dead_mulfix_s16_when_only_trunc_used() {
    let src = r#"
        #[fixed_rounding(trunc)]
        #[inline(never)]
        fn qmul(a: q8_8, b: q8_8) -> q8_8 {
            a * b
        }

        static mut G_A: q8_8;
        static mut G_B: q8_8;

        pub fn main() -> u8 {
            G_A = q8_8::from_raw(-384i16); // -1.5
            G_B = q8_8::from_raw(512i16);  //  2.0
            let r: q8_8 = qmul(G_A, G_B);  // -3.0 = -768
            if r.raw() == -768i16 { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #866");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #866");
    assert!(
        out.asm_listing.contains("__aun_mulfix_s16_trunc:"),
        "issue #866: expected __aun_mulfix_s16_trunc helper:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("__aun_mulfix_u16:"),
        "issue #866: expected __aun_mulfix_u16 core helper:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("__aun_mulfix_s16:"),
        "issue #866: dead __aun_mulfix_s16 must not be emitted when only trunc is called:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #866: Z80 VM execution must return 1");
}
