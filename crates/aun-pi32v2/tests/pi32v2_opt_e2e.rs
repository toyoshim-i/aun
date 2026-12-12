mod support;

use aun_pi32v2::{CompileOptions, StateModel, compile_pi32v2};
use support::pi32v2_vm::Pi32v2Vm;

fn compile(src: &str, state_model: StateModel, release: bool) -> aun_pi32v2::Pi32v2Output {
    let prog = aun_front::compile_str(0, src).expect("frontend compile failed");
    let mut opts = if release {
        CompileOptions::release()
    } else {
        CompileOptions::debug()
    };
    opts.state_model = state_model;
    opts.module_name = "test_mod".to_string();
    compile_pi32v2(&prog, opts).expect("pi32v2 codegen failed")
}

#[test]
fn pi32v2_issue522_exact_hw_64_by_32_division() {
    let src = r#"
type UQ20 = fixed<u32, 20>;
type Q28 = fixed<i32, 28>;

pub fn test_udiv64(hi: u32, lo: u32, d: u32) -> u32 {
    udiv_u64_u32(hi, lo, d)
}

pub fn test_sdiv64(hi: i32, lo: u32, d: i32) -> i32 {
    sdiv_i64_i32(hi, lo, d)
}

pub fn test_div_uq20(num: u32, den: u32) -> u32 {
    (UQ20::from_raw(num) / UQ20::from_raw(den)).raw()
}

pub fn test_div_q28(num: i32, den: i32) -> i32 {
    (Q28::from_raw(num) / Q28::from_raw(den)).raw()
}
"#;
    let out = compile(src, StateModel::Context, true);
    let fixed_helper = out
        .asm_listing
        .split("__aun_div_fixed_u32:\n")
        .nth(1)
        .expect("__aun_div_fixed_u32")
        .split(".size\t__aun_div_fixed_u32")
        .next()
        .unwrap();
    assert!(
        !fixed_helper.contains("if (--r2 != 0)"),
        "issue #522: __aun_div_fixed_u32 must not use a 32-iteration restoring loop:\n{fixed_helper}"
    );
    assert!(
        fixed_helper.matches("/ r").count() >= 4,
        "issue #522: expected hardware divides in __aun_div_fixed_u32:\n{fixed_helper}"
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);

    // Exhaustive corner cases for udiv_u64_u32 (all 3 paths + clz shifts 0..=15 + Knuth qhat-2 cases).
    let udiv_cases: &[(u32, u32, u32)] = &[
        (0, 0, 1),
        (0, 123456789, 1),
        (0, 0xFFFF_FFFF, 0xFFFF_FFFF),
        (0, 0xFFFF_FFFF, 7),
        (1, 0, 2),
        (3, 0xFFFF_FFFF, 4),
        (65534, 0xFFFF_FFFF, 65535),
        (48000 >> 12, 48000 << 20, 48000),
        (12345, 0x89AB_CDEF, 32768),
        (0x0000_FFFF, 0xFFFF_FFFF, 0x0001_0000),
        (0x0001_0000, 0x0000_0000, 0x0001_0001),
        (0x00FF_FFFF, 0xFFFF_FFFF, 0x0100_0001),
        (0x0100_0000, 0x0000_0000, 0x1000_0000),
        (0x0100_0000, 0x0000_0000, 0x1000_0001),
        (0x7FFF_FFFF, 0xFFFF_FFFF, 0x8000_0000),
        (0x7FFF_FFFF, 0xFFFF_FFFF, 0x8000_0001),
        (0x8000_FFFE, 0xFFFF_FFFF, 0x8000_FFFF),
        (0xFFFF_FFFE, 0xFFFF_FFFF, 0xFFFF_FFFF),
        (0x1234_5678, 0x9ABC_DEF0, 0x2345_6789),
        (0x0000_0001, 0x0000_0000, 4_129_024),
        (0x001F_FFFF, 0xFFFF_FFFF, 4_129_024),
    ];
    for &(hi, lo, d) in udiv_cases {
        let num = ((hi as u64) << 32) | (lo as u64);
        let expected = (num / (d as u64)) as u32;
        let got = vm.call("test_udiv64", &[ctx, hi, lo, d]);
        assert_eq!(got, expected, "udiv_u64_u32({hi:#x}, {lo:#x}, {d:#x})");
    }

    // Deterministic PRNG sweep across all shift amounts & divisor magnitudes.
    let mut rng: u64 = 0xDEAD_BEEF_CAFE_BABE;
    let mut next_u32 = || -> u32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (rng >> 32) as u32
    };
    for _ in 0..256 {
        let shift = next_u32() & 31;
        let d = (next_u32() >> shift).max(1);
        let hi = next_u32() % d;
        let lo = next_u32();
        let num = ((hi as u64) << 32) | (lo as u64);
        let expected = (num / (d as u64)) as u32;
        let got = vm.call("test_udiv64", &[ctx, hi, lo, d]);
        assert_eq!(got, expected, "fuzz udiv_u64_u32({hi:#x}, {lo:#x}, {d:#x})");
    }

    // Signed 64/32 truncating division cases.
    let sdiv_cases: &[(i64, i32)] = &[
        (0, 1),
        (7, 2),
        (-7, 2),
        (7, -2),
        (-7, -2),
        (-1, 1),
        (-1, -1),
        (-(1i64 << 32), 2),
        (-(1i64 << 32) - 1, 2),
        (-(1i64 << 32) + 1, 2),
        ((1i64 << 40) + 12345, 4_129_024),
        (-((1i64 << 40) + 12345), 4_129_024),
        (-((1i64 << 40) + 12345), -4_129_024),
        (1i64 << 60, i32::MIN),
        (-(1i64 << 60), i32::MIN),
        (-(1i64 << 50) + 999, 0x1000_0001),
    ];
    for &(n, d) in sdiv_cases {
        let hi = (n >> 32) as i32;
        let lo = n as u32;
        let expected = (n / (d as i64)) as i32;
        let got = vm.call("test_sdiv64", &[ctx, hi as u32, lo, d as u32]) as i32;
        assert_eq!(got, expected, "sdiv_i64_i32({n}, {d})");
    }

    // Fixed-point 64/32 division helpers (__aun_div_fixed_u32 / __aun_div_fixed_s32).
    for &(num, den) in &[
        (0u32, 1u32),
        (1, 2),
        (48000, 48000),
        (44100, 48000),
        (100_000, 3),
        (0x00FF_FFFF, 0x0001_0001),
        (0x7FFF_FFFF, 0x8000_0001),
        (0xFFFF_FFFF, 0xFFFF_FFFF),
    ] {
        let expected = (((num as u64) << 20) / (den as u64)) as u32;
        let got = vm.call("test_div_uq20", &[ctx, num, den]);
        assert_eq!(got, expected, "UQ20 div({num:#x}, {den:#x})");
    }
    for &(num, den) in &[
        (1i32 << 28, 1i32 << 28),
        (-(1 << 28), 1 << 28),
        (1 << 28, -(1 << 28)),
        (-(1 << 28), -(1 << 28)),
        (123_456_789, 0x1000_0001),
        (-123_456_789, 0x1000_0001),
        (500_000, -33_333),
    ] {
        let expected = (((num as i64) << 28) / (den as i64)) as i32;
        let got = vm.call("test_div_q28", &[ctx, num as u32, den as u32]) as i32;
        assert_eq!(got, expected, "Q28 div({num}, {den})");
    }
}
