//! Saturating arithmetic, saturating casts and clamps.

use super::*;

#[test]
fn z80_e2e_issue153_two_consecutive_clamps_on_extern_return() {
    // #153: VRP must not drop the second of two consecutive clamps on an extern "asm"
    // return value (whose SSA value has TOP/unknown interval before the Phi).
    let src = r#"
        static mut OUT_I: i16 = 0i16;
        static mut OUT_U: u16 = 0u16;
        #[no_callback]
        extern "asm" {
            fn ext_i(a: i16 in HL) -> i16 in DE clobbers(A, B, C, D, E, H, L, F);
            fn ext_u(a: u16 in HL) -> u16 in DE clobbers(A, B, C, D, E, H, L, F);
        }
        pub fn run_i(a: i16) {
            let mut x: i16 = ext_i(a);
            if x > 100i16 { x = 100i16; }
            if x < -100i16 { x = -100i16; }
            OUT_I = x;
        }
        pub fn run_u(a: u16) {
            let mut x: u16 = ext_u(a);
            if x < 10u16 { x = 10u16; }
            if x > 200u16 { x = 200u16; }
            OUT_U = x;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let ext_asm = "ext_i:\n    ex de, hl\n    ret\next_u:\n    ex de, hl\n    ret\n";
    let out = aun_z80::compile_z80_with_options(&prog, &[ext_asm], CompileOptions::release())
        .expect("compile_z80");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }

    let out_i_addr = out.symbols["OUT_I"] as usize;
    for &(input, expected) in &[
        (250i16, 100i16),
        (42i16, 42i16),
        (-42i16, -42i16),
        (-250i16, -100i16),
    ] {
        cpu.call(&mut hal, out.symbols["run_i"], input as u16, 50_000);
        let got = i16::from_le_bytes([cpu.ram[out_i_addr], cpu.ram[out_i_addr + 1]]);
        assert_eq!(got, expected, "run_i({input})\n{}", out.asm_listing);
    }

    let out_u_addr = out.symbols["OUT_U"] as usize;
    for &(input, expected) in &[(0u16, 10u16), (50u16, 50u16), (500u16, 200u16)] {
        cpu.call(&mut hal, out.symbols["run_u"], input, 50_000);
        let got = u16::from_le_bytes([cpu.ram[out_u_addr], cpu.ram[out_u_addr + 1]]);
        assert_eq!(got, expected, "run_u({input})\n{}", out.asm_listing);
    }
}

#[test]
fn z80_e2e_issue609_clamp16_to_u8_uses_h_zero_fast_path() {
    let src = r#"
#[inline(never)]
pub fn clamp_i16_mid(v: i16) -> u8 {
    v as| u8 in 20..=224
}

#[inline(never)]
pub fn clamp_i16_full(v: i16) -> u8 {
    v as| u8 in 0..=255
}

#[inline(never)]
pub fn clamp_i16_lo_only(v: i16) -> u8 {
    v as| u8 in 10..=255
}

#[inline(never)]
pub fn clamp_i16_hi_only(v: i16) -> u8 {
    v as| u8 in 0..=200
}

#[inline(never)]
pub fn clamp_u16_mid(v: u16) -> u8 {
    v as| u8 in 10..=200
}

#[inline(never)]
pub fn clamp_u16_hi_only(v: u16) -> u8 {
    v as| u8 in 0..=200
}

static mut G_OUT: u8 = 0u8;

#[inline(never)]
pub fn clamp_i16_store_mid(v: i16) -> u8 {
    let x: u8 = (v >> 6i16) as| u8 in 24..=248;
    G_OUT = x;
    x +% 1u8
}

pub fn main() -> u8 {
    if clamp_i16_mid(-32767i16 -% 1i16) != 20u8 { return 1u8; }
    if clamp_i16_mid(-1i16) != 20u8 { return 2u8; }
    if clamp_i16_mid(0i16) != 20u8 { return 3u8; }
    if clamp_i16_mid(19i16) != 20u8 { return 4u8; }
    if clamp_i16_mid(20i16) != 20u8 { return 5u8; }
    if clamp_i16_mid(100i16) != 100u8 { return 6u8; }
    if clamp_i16_mid(224i16) != 224u8 { return 7u8; }
    if clamp_i16_mid(225i16) != 224u8 { return 8u8; }
    if clamp_i16_mid(255i16) != 224u8 { return 9u8; }
    if clamp_i16_mid(256i16) != 224u8 { return 10u8; }
    if clamp_i16_mid(32767i16) != 224u8 { return 11u8; }

    if clamp_i16_full(-100i16) != 0u8 { return 12u8; }
    if clamp_i16_full(0i16) != 0u8 { return 13u8; }
    if clamp_i16_full(123i16) != 123u8 { return 14u8; }
    if clamp_i16_full(255i16) != 255u8 { return 15u8; }
    if clamp_i16_full(256i16) != 255u8 { return 16u8; }

    if clamp_i16_lo_only(-1i16) != 10u8 { return 17u8; }
    if clamp_i16_lo_only(9i16) != 10u8 { return 18u8; }
    if clamp_i16_lo_only(10i16) != 10u8 { return 19u8; }
    if clamp_i16_lo_only(255i16) != 255u8 { return 20u8; }
    if clamp_i16_lo_only(500i16) != 255u8 { return 21u8; }

    if clamp_i16_hi_only(-1i16) != 0u8 { return 22u8; }
    if clamp_i16_hi_only(0i16) != 0u8 { return 23u8; }
    if clamp_i16_hi_only(200i16) != 200u8 { return 24u8; }
    if clamp_i16_hi_only(201i16) != 200u8 { return 25u8; }
    if clamp_i16_hi_only(300i16) != 200u8 { return 26u8; }

    if clamp_u16_mid(0u16) != 10u8 { return 27u8; }
    if clamp_u16_mid(9u16) != 10u8 { return 28u8; }
    if clamp_u16_mid(10u16) != 10u8 { return 29u8; }
    if clamp_u16_mid(200u16) != 200u8 { return 30u8; }
    if clamp_u16_mid(201u16) != 200u8 { return 31u8; }
    if clamp_u16_mid(256u16) != 200u8 { return 32u8; }
    if clamp_u16_mid(65535u16) != 200u8 { return 33u8; }

    if clamp_u16_hi_only(0u16) != 0u8 { return 34u8; }
    if clamp_u16_hi_only(200u16) != 200u8 { return 35u8; }
    if clamp_u16_hi_only(201u16) != 200u8 { return 36u8; }
    if clamp_u16_hi_only(65535u16) != 200u8 { return 37u8; }

    if clamp_i16_store_mid(-640i16) != 25u8 || G_OUT != 24u8 { return 38u8; }
    if clamp_i16_store_mid(6400i16) != 101u8 || G_OUT != 100u8 { return 39u8; }
    if clamp_i16_store_mid(20000i16) != 249u8 || G_OUT != 248u8 { return 40u8; }
    0u8
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #609");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #609");
    let fn_body = |name: &str| {
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != format!("{name}:"))
            .skip(1)
            .take_while(|l| !l.trim().ends_with(':') || l.trim().starts_with(&format!("{name}_")))
            .collect::<Vec<_>>()
            .join("\n")
    };
    for name in [
        "clamp_i16_mid",
        "clamp_i16_full",
        "clamp_i16_lo_only",
        "clamp_i16_hi_only",
        "clamp_u16_mid",
        "clamp_u16_hi_only",
        "clamp_i16_store_mid",
    ] {
        let body = fn_body(name);
        assert!(
            !body.contains("__aun_cmp_s16"),
            "issue #609: {name} must not call __aun_cmp_s16:\n{body}"
        );
        assert!(
            !body.contains("sbc hl, de"),
            "issue #609: {name} must not emit 16-bit sbc hl, de compare:\n{body}"
        );
    }
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.a, 0, "issue #609 runtime failed at check {}", cpu.a);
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
fn issue711_clamp_store_reuses_de_and_sub_const16_uses_add_hl_neg_k() {
    let src = r#"
pub struct Ball { active: bool, pad0: [u8; 2], y: i16, vx: i16, vy: i16, pad1: [u8; 3], in_shooter: bool, pad2: [u8; 19], magnet_held: u8 }
static mut BALLS: [Ball; 3] @ 0xEC00;
static mut SEED: u16 = 1u16;

#[inline(never)]
fn rand16() -> u16 { SEED = SEED *% 75u16 +% 74u16; SEED }

#[inline(never)]
pub fn lift() {
    for i in 0u8..3u8 {
        let b: &mut Ball = &mut BALLS[i];
        if b.active && !b.in_shooter && b.magnet_held == 0u8 && b.y >= 6981i16 {
            if b.vy >= -796i16 {
                b.vy = -796i16;
            }
            b.vx = b.vx +% (((rand16() & 0x00FFu16) as i16) -% 128i16);
        }
    }
}

#[export("_main")]
pub fn main() { lift(); }
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let (asm, _, _) = aun_z80::compile_z80_sdasz80(
        "issue711",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    let start = asm.find("lift:").expect("lift");
    let end = asm[start + 1..]
        .find("\n_main:")
        .map_or(asm.len(), |o| start + 1 + o);
    let body = &asm[start..end];
    assert!(
        (body.contains("ld 7(ix), e") && body.contains("ld 8(ix), d"))
            || ((body.contains("ld 7(ix), #0xE4") || body.contains("ld 7(ix), e"))
                && body.contains("ld 8(ix), #0xFC")),
        "issue #711: clamp store should reuse DE or emit immediate byte stores:\n{body}"
    );
    let bb13 = &body[body.find("call rand16").expect("call rand16")..];
    assert!(
        !bb13.contains("sbc hl, de") && bb13.contains("ld de, #0xFF80"),
        "issue #711: x - 128 should lower to ld de, #0xFF80; add hl, de instead of sbc hl, de:\n{bb13}"
    );
}

#[test]
fn issue721_u16_sat_dec_skips_store_on_zero_path_and_folds_ret_z() {
    let src = r#"
static mut T: u16 = 0u16;
static mut OUT: u16 = 0u16;

#[inline(never)]
fn tick() -> u16 {
    T = T -| 1u16;
    T
}

pub fn main() {
    OUT = tick();
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let (asm, _, _) = aun_z80::compile_z80_sdasz80(
        "issue721",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    let start = asm.find("\ntick:\n").expect("tick");
    let end = asm[start + 1..]
        .find("\nmain:")
        .map_or(asm.len(), |o| start + 1 + o);
    let body = &asm[start..end];
    assert!(
        body.contains("ret z") && !body.contains("jr z,"),
        "issue #721: saturated u16 -| 1 should skip store on zero path and fold to `ret z`:\n{body}"
    );
}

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
fn z80_e2e_issue67_2_saturating_u8_imm_no_reg_hop() {
    let src = r#"
        static mut COMBO: u8 = 254u8;
        static mut TIMER: u8 = 1u8;
        static mut SVAL: i8 = 126i8;

        pub fn step_sat() -> u8 {
            COMBO = COMBO +| 1u8;
            TIMER = TIMER -| 1u8;
            SVAL = SVAL +| 3i8;
            COMBO ^ TIMER ^ (SVAL as u8)
        }

        pub fn main() -> u16 {
            let a: u8 = step_sat();
            let b: u8 = step_sat();
            ((a as u16) << 8) | (b as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let start = out.asm_listing.find("step_sat:").expect("missing step_sat");
    let rest = &out.asm_listing[start..];
    let end = rest.find("\nmain:").unwrap_or(rest.len());
    let body = &rest[..end];
    // The signed `+| 3i8` still branches; the unsigned steps by one before it do not.
    let sat_part = &body[..body.find("step_sat_sat_0:").expect("missing sat_0")];
    assert!(
        sat_part.contains("add a, 0x01")
            && sat_part.contains("sub 0x01")
            && sat_part.contains("add a, 0x03"),
        "expected direct immediate saturating ALU ops in step_sat:\n{sat_part}"
    );
    assert!(
        !sat_part.contains("ld e, a"),
        "expected zero `ld e, a` reg hops for immediate saturating u8/i8 ops:\n{sat_part}"
    );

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
        assert!(cpu.steps < 50_000, "Z80 timeout on #67-2");
        cpu.step(&mut hal);
    }
    // 1st call: COMBO=255, TIMER=0, SVAL=127 => 255 ^ 0 ^ 127 = 128 (0x80)
    // 2nd call: COMBO=255, TIMER=0, SVAL=127 => 255 ^ 0 ^ 127 = 128 (0x80)
    assert_eq!(cpu.hl(), 0x8080);
}

#[test]
fn z80_e2e_issue79_saturating_steps_by_one() {
    let src = r#"
        static mut A8: u8;
        static mut A16: u16;
        static mut I8: u8;
        static mut D8: u8;
        static mut I16: u16;
        static mut D16: u16;
        static mut C8: u8;
        static mut C16: u16;
        static mut CD: [u8; 4];
        pub fn values() {
            I8 = A8 +| 1u8;
            D8 = A8 -| 1u8;
            I16 = A16 +| 1u16;
            D16 = A16 -| 1u16;
        }
        pub fn commuted() {
            I8 = 1u8 +| A8;
            I16 = 1u16 +| A16;
        }
        pub fn in_place() {
            C8 = C8 -| 1u8;
            C16 = C16 -| 1u16;
        }
        pub fn arr_sat() {
            for i in 0u8..4u8 {
                CD[i as u16] = CD[i as u16] -| 1u8;
            }
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            assert!(
                out.asm_listing.contains("adc a, 0x00"),
                "branchless u8 decrement"
            );
            assert!(
                !out.asm_listing.contains("ld de, 0x0001"),
                "u16 step loads no constant"
            );
            let arr_asm = out
                .asm_listing
                .split("arr_sat:\n")
                .nth(1)
                .expect("arr_sat")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                (arr_asm.contains("ld a, (hl)") || arr_asm.contains("ld a, (ix + 0)"))
                    && !arr_asm.contains("ld e, (ix + 0)")
                    && !arr_asm.contains("ld e, (hl)"),
                "arr_sat should load element directly into A without hopping through E:\n{arr_asm}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let read16 = |cpu: &Z80, a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
        let write16 = |cpu: &mut Z80, a: u16, v: u16| {
            cpu.write8(a, v as u8);
            cpu.write8(a + 1, (v >> 8) as u8);
        };
        let mut run = |cpu: &mut Z80, name: &str| {
            cpu.halted = false;
            cpu.call(&mut hal, out.symbols[name], 0, 10_000);
        };
        let wide = [
            0u16, 1, 2, 0x00FF, 0x0100, 0x0101, 0x7FFF, 0x8000, 0xFF00, 0xFFFE, 0xFFFF,
        ];
        for v in 0u16..=255 {
            let a8 = v as u8;
            let a16 = wide[usize::from(v) % wide.len()];
            cpu.write8(addr("A8"), a8);
            write16(&mut cpu, addr("A16"), a16);
            run(&mut cpu, "values");
            assert_eq!(
                cpu.read8(addr("I8")),
                a8.saturating_add(1),
                "[{mode}] {a8} +| 1"
            );
            assert_eq!(
                cpu.read8(addr("D8")),
                a8.saturating_sub(1),
                "[{mode}] {a8} -| 1"
            );
            assert_eq!(
                read16(&cpu, addr("I16")),
                a16.saturating_add(1),
                "[{mode}] {a16} +| 1"
            );
            assert_eq!(
                read16(&cpu, addr("D16")),
                a16.saturating_sub(1),
                "[{mode}] {a16} -| 1"
            );
            cpu.write8(addr("I8"), 0);
            write16(&mut cpu, addr("I16"), 0);
            run(&mut cpu, "commuted");
            assert_eq!(
                cpu.read8(addr("I8")),
                a8.saturating_add(1),
                "[{mode}] 1 +| {a8}"
            );
            assert_eq!(
                read16(&cpu, addr("I16")),
                a16.saturating_add(1),
                "[{mode}] 1 +| {a16}"
            );
            cpu.write8(addr("C8"), a8);
            write16(&mut cpu, addr("C16"), a16);
            run(&mut cpu, "in_place");
            assert_eq!(cpu.read8(addr("C8")), a8.saturating_sub(1), "[{mode}]");
            assert_eq!(read16(&cpu, addr("C16")), a16.saturating_sub(1), "[{mode}]");
        }
    }
}

#[test]
fn z80_e2e_issue571_compact_a_u8_clamp_and_dead_ld_c_a() {
    let src = r#"
        static mut G_OUT: u8 = 0u8;

        #[inline(never)]
        fn sink_u8(v: u8) {
            G_OUT = v;
        }

        #[inline(never)]
        pub fn draw_clamp(x: u8) {
            let cx: u8 = x as| u8 in 16u8..=238u8;
            sink_u8(cx);
        }

        #[inline(never)]
        pub fn return_clamp(x: u8) -> u8 {
            let sx: u8 = x +% 16u8;
            return sx as| u8 in 22u8..=252u8;
        }

        pub fn main() -> u8 {
            let mut i: u8 = 0u8;
            loop {
                draw_clamp(i);
                let exp_d: u8 = if i < 16u8 { 16u8 } else if i > 238u8 { 238u8 } else { i };
                if G_OUT != exp_d { return 1u8; }

                let sx: u8 = i +% 16u8;
                let exp_r: u8 = if sx < 22u8 { 22u8 } else if sx > 252u8 { 252u8 } else { sx };
                if return_clamp(i) != exp_r { return 2u8; }

                if i == 255u8 { break; }
                i = i +% 1u8;
            }
            0u8
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #571");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #571");

    let extract = |name: &str| -> String {
        let lbl = format!("{name}:");
        let pfx = format!("{name}_");
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != lbl)
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with(&pfx)
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let draw_asm = extract("draw_clamp");
    assert!(
        !draw_asm.contains("ld c, a") && !draw_asm.contains("ld a, c"),
        "issue #571: draw_clamp should emit compact A-register clamp without C bounce:\n{draw_asm}"
    );
    let ret_asm = extract("return_clamp");
    assert!(
        !ret_asm.contains("ld c, a"),
        "issue #571: return_clamp must eliminate dead ld c, a before cp:\n{ret_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.a, 0, "issue #571 Z80 runtime failed at check {}", cpu.a);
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
