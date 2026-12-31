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

#[test]
fn pi32v2_issue523_fully_unrolls_iv_branching_hot_loop_and_sroas_local_array() {
    let src = r#"
static TAPS: [i32; 8] = [3i32, -5i32, 7i32, 11i32, -13i32, 17i32, 19i32, -23i32];
static mut LP: [i32; 8] = [0i32; 8];
static mut POS: [u16; 8] = [0u16; 8];
static mut NEG: [u16; 8] = [0u16; 8];
static mut BIG: [i32; 8] = [0i32; 8];
static mut ODD: i32 = 0i32;

#[hot]
pub fn fdn(seed: i32, g: i32) -> i32 {
    let mut sum_l: i32 = 0i32;
    let mut sum_r: i32 = 0i32;
    let mut h: [i32; 8] = [0i32; 8];
    for j in 0u8..8u8 {
        let oj: i32 = if j == 0u8 || j == 4u8 {
            let mut p: u16 = POS[j] +% 3u16;
            if p >= 13u16 { p = p -% 13u16; }
            POS[j] = p;
            let q: u16 = if p == 0u16 { 12u16 } else { p -% 1u16 };
            ((TAPS[j] *% seed) >> 2i32) +% (p as i32) -% (q as i32)
        } else {
            let mut w: u16 = POS[j] +% 1u16;
            if w >= 11u16 { w = 0u16; }
            POS[j] = w;
            let r: u16 = if w < 5u16 { w +% 6u16 } else { w -% 5u16 };
            (TAPS[j] +% seed) ^ (r as i32)
        };
        if (j & 1u8) == 0u8 {
            sum_l = sum_l +% oj;
        } else {
            sum_r = sum_r +% oj;
        }
        if oj < 0i32 { NEG[j] = NEG[j] +% 1u16; }
        let m0: i32 = (oj *% 37i32) ^ (oj >> 3i32);
        let m1: i32 = (m0 +% g) *% (m0 -% 11i32);
        let m2: i32 = (m1 >> 5i32) ^ (m1 << 2i32);
        let m3: i32 = (m2 *% 13i32) +% (oj & 255i32);
        BIG[j] = BIG[j] ^ m3;
        let lp: i32 = LP[j] +% (((oj -% LP[j]) *% g) >> 4i32);
        LP[j] = lp;
        h[j] = lp >> 1i32;
    }
    let t0: i32 = h[0u8] +% h[1u8];
    let t1: i32 = h[2u8] -% h[3u8];
    let t2: i32 = h[4u8] +% h[5u8];
    let t3: i32 = h[6u8] -% h[7u8];
    (sum_l -% sum_r) +% ((t0 -% t1) ^ (t2 +% t3)) +% ODD +% BIG[3u8] +% (NEG[5u8] as i32)
}
"#;
    fn model(st: &mut St, seed: i32, g: i32) -> i32 {
        let St {
            lp,
            pos,
            neg,
            big,
            odd,
        } = st;
        const TAPS: [i32; 8] = [3, -5, 7, 11, -13, 17, 19, -23];
        let (mut sl, mut sr) = (0i32, 0i32);
        let mut h = [0i32; 8];
        for j in 0..8 {
            let oj = if j == 0 || j == 4 {
                let mut p = pos[j].wrapping_add(3);
                if p >= 13 {
                    p -= 13;
                }
                pos[j] = p;
                let q = if p == 0 { 12 } else { p - 1 };
                (TAPS[j].wrapping_mul(seed) >> 2)
                    .wrapping_add(p as i32)
                    .wrapping_sub(q as i32)
            } else {
                let mut w = pos[j].wrapping_add(1);
                if w >= 11 {
                    w = 0;
                }
                pos[j] = w;
                let r = if w < 5 { w + 6 } else { w - 5 };
                TAPS[j].wrapping_add(seed) ^ (r as i32)
            };
            if j & 1 == 0 {
                sl = sl.wrapping_add(oj);
            } else {
                sr = sr.wrapping_add(oj);
            }
            if oj < 0 {
                neg[j] = neg[j].wrapping_add(1);
            }

            let m0 = oj.wrapping_mul(37) ^ (oj >> 3);
            let m1 = m0.wrapping_add(g).wrapping_mul(m0.wrapping_sub(11));
            let m2 = (m1 >> 5) ^ (m1 << 2);
            let m3 = m2.wrapping_mul(13).wrapping_add(oj & 255);
            big[j] ^= m3;
            let v = lp[j].wrapping_add((oj.wrapping_sub(lp[j])).wrapping_mul(g) >> 4);
            lp[j] = v;
            h[j] = v >> 1;
        }
        let t0 = h[0].wrapping_add(h[1]);
        let t1 = h[2].wrapping_sub(h[3]);
        let t2 = h[4].wrapping_add(h[5]);
        let t3 = h[6].wrapping_sub(h[7]);
        sl.wrapping_sub(sr)
            .wrapping_add(t0.wrapping_sub(t1) ^ t2.wrapping_add(t3))
            .wrapping_add(*odd)
            .wrapping_add(big[3])
            .wrapping_add(neg[5] as i32)
    }
    #[derive(Default)]
    struct St {
        lp: [i32; 8],
        pos: [u16; 8],
        neg: [u16; 8],
        big: [i32; 8],
        odd: i32,
    }

    let out = compile(src, StateModel::Context, true);
    let body = out
        .asm_listing
        .split("_fdn:\n")
        .nth(1)
        .expect("__aun_fn_*_fdn")
        .split(".size")
        .next()
        .unwrap();
    // The 8-trip loop branches on `j` (`j == 0 || j == 4`, `j & 1`): full unrolling makes
    // those branches static, so no back-edge remains and the `u8` counter is gone.
    let mut seen_labels: Vec<&str> = Vec::new();
    for line in body.lines() {
        let t = line.trim();
        if let Some(lbl) = t.strip_suffix(':') {
            seen_labels.push(lbl);
        } else if t.starts_with("if")
            && let Some((_, target)) = t.split_once("goto ")
        {
            // A conditional backward branch is a loop latch; cold blocks placed after the
            // straight-line body return with an unconditional `transit`.
            assert!(
                !seen_labels.contains(&target.trim()),
                "issue #523: expected a fully unrolled FDN loop (no back-edge):\n{body}"
            );
        }
    }
    assert!(
        !body.contains(".b0 (u)"),
        "issue #523: expected no `u8` induction-variable extension:\n{body}"
    );

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    vm.call("aun_state_init", &[ctx]);
    let mut st = St::default();
    for (seed, g) in [
        (1, 3),
        (-7, 5),
        (1000, -9),
        (i32::MAX, 7),
        (i32::MIN, -1),
        (12345, 15),
    ] {
        let want = model(&mut st, seed, g);
        let got = vm.call("fdn", &[ctx, seed as u32, g as u32]) as i32;
        assert_eq!(got, want, "issue #523: fdn({seed}, {g})");
    }
}

#[test]
fn pi32v2_issue521_unswitches_hot_loop_on_invariant_flag() {
    let src = r#"
static mut BL: [i32; 32] = [0i32; 32];
static mut BR: [i32; 32] = [0i32; 32];
static mut PY: [i32; 32] = [0i32; 32];

#[hot]
pub fn mix(len: u32 in 0..=32, is_mod: bool, p: i32, d: i32, x: i32) -> i32 {
    for n in 0u32..len {
        let n1: i32 = (n +% 1u32) as i32;
        let g: i32 = p +% ((d *% n1) >> 5i32);
        let f: i32 = x ^ ((n as i32) *% 40503i32);
        if is_mod {
            PY[n] = (f *% g) >> 4i32;
        } else {
            BL[n] = BL[n] +% ((f *% g) >> 8i32);
            BR[n] = BR[n] -% (f ^ g);
        }
    }
    let mut s: i32 = 0i32;
    for n in 0u32..32u32 {
        s = (s *% 31i32) +% (BL[n] ^ BR[n]) +% PY[n];
    }
    s
}
"#;
    #[derive(Default)]
    struct St {
        bl: [i32; 32],
        br: [i32; 32],
        py: [i32; 32],
    }
    fn model(st: &mut St, len: u32, is_mod: bool, p: i32, d: i32, x: i32) -> i32 {
        for n in 0..len as usize {
            let n1 = (n as i32).wrapping_add(1);
            let g = p.wrapping_add(d.wrapping_mul(n1) >> 5);
            let f = x ^ (n as i32).wrapping_mul(40503);
            if is_mod {
                st.py[n] = f.wrapping_mul(g) >> 4;
            } else {
                st.bl[n] = st.bl[n].wrapping_add(f.wrapping_mul(g) >> 8);
                st.br[n] = st.br[n].wrapping_sub(f ^ g);
            }
        }
        let mut s = 0i32;
        for n in 0..32 {
            s = s
                .wrapping_mul(31)
                .wrapping_add(st.bl[n] ^ st.br[n])
                .wrapping_add(st.py[n]);
        }
        s
    }

    let out = compile(src, StateModel::Context, true);
    let body = out
        .asm_listing
        .split("_mix:\n")
        .nth(1)
        .expect("__aun_fn_*_mix")
        .split(".size")
        .next()
        .unwrap();
    // No loop (backward branch to label L) may test a flag (`== 0` / `!= 0`) between L
    // and its back-edge: the `is_mod` test is hoisted in front of two loop copies.
    let lines: Vec<&str> = body.lines().map(str::trim).collect();
    for (i, t) in lines.iter().enumerate() {
        let Some((_, target)) = t.split_once("goto ") else {
            continue;
        };
        let label = format!("{}:", target.trim());
        if let Some(start) = lines[..i].iter().position(|l| *l == label) {
            assert!(
                !lines[start..i]
                    .iter()
                    .any(|l| l.contains("== 0) goto") || l.contains("!= 0) goto")),
                "issue #521: expected the loop to be unswitched on `is_mod`:\n{body}"
            );
        }
    }

    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    vm.call("aun_state_init", &[ctx]);
    let mut st = St::default();
    for (len, is_mod, p, d, x) in [
        (32u32, false, 1000, -77, 12345),
        (32, true, -5, 1 << 20, -1),
        (0, false, 7, 7, 7),
        (1, true, i32::MAX, i32::MIN, 3),
        (17, false, 65536, -65536, 0x5a5a),
        (31, true, 123, 456, -789),
        (32, false, -1, -1, i32::MIN),
    ] {
        let want = model(&mut st, len, is_mod, p, d, x);
        let got = vm.call(
            "mix",
            &[ctx, len, is_mod as u32, p as u32, d as u32, x as u32],
        ) as i32;
        assert_eq!(got, want, "issue #521: mix({len}, {is_mod}, {p}, {d}, {x})");
    }
}

#[test]
fn issue530_shared_loads_preserve_wrapping_indices() {
    let values = (1..=256)
        .map(|n| n.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let src = format!(
        r#"
pub const T: [i16; 256] = [{values}];

#[inline(never)]
pub fn next(i: u32) -> i32 {{
    let idx: u8 = ((i >> 2u32) & 255u32) as u8;
    (T[idx +% 1u8] as i32) *% 1000i32 +% (T[idx] as i32)
}}
"#
    );
    let out = compile(&src, StateModel::Context, true);
    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0; out.state_size_bytes as usize]);
    for idx in 0..=255u32 {
        assert_eq!(
            vm.call("next", &[ctx, idx << 2]),
            ((idx + 1) % 256 + 1) * 1000 + idx + 1,
            "idx={idx}"
        );
    }
}

#[test]
fn issue530_wrapping_byte_pair_is_not_contiguous() {
    let out = compile(
        r#"
pub fn pair(p: &[u8; 256], idx: u8) -> u16 {
    (p[idx] as u16) | ((p[idx +% 1u8] as u16) << 8)
}
"#,
        StateModel::Context,
        true,
    );
    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0; out.state_size_bytes as usize]);
    let mut bytes = [0; 256];
    bytes[0] = 0x12;
    bytes[255] = 0x34;
    let ptr = vm.alloc_host_buf(&bytes);
    assert_eq!(vm.call("pair", &[ctx, ptr, 255]), 0x1234);
}

#[test]
fn issue521_four_bus_cluster_uses_immediate_addresses() {
    let out = compile(
        r#"
static mut L: [i32; 32];
static mut R: [i32; 32];
static mut M: [i32; 32];
static mut S: [i32; 32];
#[hot]
pub fn ramp(len: u32 in 0..=32, d: i32) -> i32 {
    for n in 0u32..len {
        let g = (n as i32) ^ d;
        L[n] = L[n] +% g;
        R[n] = R[n] +% (g >> 1i32);
        M[n] = M[n] +% (g >> 2i32);
        S[n] = S[n] +% (g >> 3i32);
    }
    L[31] +% R[31] +% M[31] +% S[31]
}
"#,
        StateModel::Context,
        true,
    );
    let asm = &out.asm_listing;
    // Wider displacements use a scratch address at the RMW itself,
    // never a live address spanning the gain computation.
    assert!(
        asm.lines()
            .zip(asm.lines().skip(1))
            .any(|(add, store)| add.trim().starts_with("r1 = ")
                && add.ends_with(" + 384")
                && store.trim().starts_with("[r1+0] += ")),
        "{asm}"
    );
    let mut vm = Pi32v2Vm::load(asm);
    let ctx = vm.alloc_host_buf(&vec![0; out.state_size_bytes as usize]);
    let mut expected = 0i32;
    for (len, d) in [(0, 3i32), (31, 88), (32, -37), (32, i32::MAX)] {
        if len == 32 {
            let g = 31i32 ^ d;
            for shift in 0..4 {
                expected = expected.wrapping_add(g >> shift);
            }
        }
        assert_eq!(vm.call("ramp", &[ctx, len, d as u32]) as i32, expected);
    }
}

#[test]
fn issue521_gain_ramp_strength_reduces_four_gains_without_iv_muls() {
    let out = compile(
        r#"
static mut OSC: [i16; 32];
static mut PREV_Y: [i16; 32];
static mut BUS_L: [i32; 32];
static mut BUS_R: [i32; 32];
static mut BUS_M: [i32; 32];
static mut BUS_S: [i32; 32];
static mut P: [i32; 4];
static mut T: [i32; 4];

pub fn setup(i: u32 in 0..=31, osc: i16) {
    OSC[i] = osc;
}

pub fn set_gains(idx: u32 in 0..=3, p: i32, t: i32) {
    P[idx] = p;
    T[idx] = t;
}

#[hot]
pub fn mix_ramp(len: u32 in 0..=32, is_mod: bool) -> i32 {
    let p_gl: i32 = P[0];
    let p_gr: i32 = P[1];
    let p_gm: i32 = P[2];
    let p_gs: i32 = P[3];
    let d_gl: i32 = T[0] -% p_gl;
    let d_gr: i32 = T[1] -% p_gr;
    let d_gm: i32 = T[2] -% p_gm;
    let d_gs: i32 = T[3] -% p_gs;
    for n in 0u32..len {
        let filt: i32 = OSC[n] as i32;
        let n1: i32 = (n +% 1u32) as i32;
        let gm_n: i32 = p_gm +% ((d_gm *% n1) >> 5i32);
        let y: i16 = ((filt *% gm_n) >> 16i32) as i16;
        if is_mod {
            PREV_Y[n] = y;
        } else {
            let gl_n: i32 = p_gl +% ((d_gl *% n1) >> 5i32);
            let gr_n: i32 = p_gr +% ((d_gr *% n1) >> 5i32);
            let gs_n: i32 = p_gs +% ((d_gs *% n1) >> 5i32);
            BUS_L[n] = BUS_L[n] +% ((filt *% gl_n) >> 16i32);
            BUS_R[n] = BUS_R[n] +% ((filt *% gr_n) >> 16i32);
            BUS_M[n] = BUS_M[n] +% (y as i32);
            BUS_S[n] = BUS_S[n] +% ((filt *% gs_n) >> 16i32);
        }
    }
    if is_mod {
        PREV_Y[31] as i32
    } else {
        BUS_L[31] +% BUS_R[31] +% BUS_M[31] +% BUS_S[31]
    }
}
"#,
        StateModel::Context,
        true,
    );
    let asm = &out.asm_listing;
    // Carrier ramp loop shares one bus pointer (+384), uses no IV multiplies (only the 4 sample
    // multiplies), and spills no accumulators to [r15+...].
    assert!(
        asm.lines()
            .any(|l| l.trim().starts_with("r1 = ") && l.ends_with(" + 384")),
        "expected shared 4-bus pointer in carrier ramp loop:\n{asm}"
    );
    // Find the carrier ramp loop block (contains `+ 384`) and verify <= 4 multiplies and 0 [r15] stores.
    let lines: Vec<&str> = asm.lines().collect();
    let idx384 = lines
        .iter()
        .position(|l| l.ends_with(" + 384"))
        .expect("carrier loop");
    let start = (0..=idx384)
        .rev()
        .find(|&i| lines[i].starts_with(".L_"))
        .unwrap();
    let end = (idx384..lines.len())
        .find(|&i| lines[i].trim().starts_with("if (") && lines[i].contains(" goto "))
        .unwrap();
    let body = &lines[start..=end];
    let muls = body.iter().filter(|l| l.contains(" * ")).count();
    let frame_stores = body
        .iter()
        .filter(|l| {
            let t = l.trim();
            t.starts_with("[r15") || t.starts_with("h[r15") || t.starts_with("b[r15")
        })
        .count();
    assert_eq!(
        muls,
        4,
        "expected only 4 sample multiplies:\n{}",
        body.join("\n")
    );
    assert_eq!(
        frame_stores,
        0,
        "expected no frame stores in carrier ramp loop:\n{}",
        body.join("\n")
    );

    // Bit-exact VM verification across edge lengths, signs, and modulator/carrier modes.
    let mut vm = Pi32v2Vm::load(asm);
    let ctx = vm.alloc_host_buf(&vec![0; out.state_size_bytes as usize]);
    let mut osc = [0i16; 32];
    for (i, slot) in osc.iter_mut().enumerate() {
        let v = ((i as i32 - 15) * 2047) as i16;
        *slot = v;
        vm.call("setup", &[ctx, i as u32, v as u16 as u32]);
    }
    let gains = [
        (12000i32, 65536i32),
        (60000, 1000),
        (32768, 0),
        (500, 48000),
    ];
    for (i, &(p, t)) in gains.iter().enumerate() {
        vm.call("set_gains", &[ctx, i as u32, p as u32, t as u32]);
    }
    let mut bl = [0i32; 32];
    let mut br = [0i32; 32];
    let mut bm = [0i32; 32];
    let mut bs = [0i32; 32];
    let mut prev_y = [0i16; 32];
    for (len, is_mod) in [
        (0u32, false),
        (1, false),
        (17, true),
        (32, false),
        (32, true),
    ] {
        for n in 0..len as usize {
            let filt = osc[n] as i32;
            let n1 = (n as i32).wrapping_add(1);
            let gm = gains[2]
                .0
                .wrapping_add(gains[2].1.wrapping_sub(gains[2].0).wrapping_mul(n1) >> 5);
            let y = (filt.wrapping_mul(gm) >> 16) as i16;
            if is_mod {
                prev_y[n] = y;
            } else {
                let gl = gains[0]
                    .0
                    .wrapping_add(gains[0].1.wrapping_sub(gains[0].0).wrapping_mul(n1) >> 5);
                let gr = gains[1]
                    .0
                    .wrapping_add(gains[1].1.wrapping_sub(gains[1].0).wrapping_mul(n1) >> 5);
                let gs = gains[3]
                    .0
                    .wrapping_add(gains[3].1.wrapping_sub(gains[3].0).wrapping_mul(n1) >> 5);
                bl[n] = bl[n].wrapping_add(filt.wrapping_mul(gl) >> 16);
                br[n] = br[n].wrapping_add(filt.wrapping_mul(gr) >> 16);
                bm[n] = bm[n].wrapping_add(y as i32);
                bs[n] = bs[n].wrapping_add(filt.wrapping_mul(gs) >> 16);
            }
        }
        let expected = if is_mod {
            prev_y[31] as i32
        } else {
            bl[31]
                .wrapping_add(br[31])
                .wrapping_add(bm[31])
                .wrapping_add(bs[31])
        };
        assert_eq!(
            vm.call("mix_ramp", &[ctx, len, u32::from(is_mod)]) as i32,
            expected,
            "mismatch for len={len}, is_mod={is_mod}"
        );
    }
}

#[test]
fn issue520_inline_interpolation_coefficients_and_loop_bound() {
    let out = compile(
        r#"
pub fn interpolate(a: i32, b: i32, n: u32) -> i32 {
    let c = a *% 5i32 -% 3i32 *% b;
    if n < 32u32 { c } else { c ^ a }
}
"#,
        StateModel::Context,
        true,
    );
    let asm = &out.asm_listing;
    assert!(asm.contains(" * 5\n") && asm.contains(" * 3\n"), "{asm}");
    let mut vm = Pi32v2Vm::load(asm);
    let ctx = vm.alloc_host_buf(&vec![0; out.state_size_bytes as usize]);
    for (a, b) in [(i32::MIN, i32::MAX), (-115, 256), (32767, -32768)] {
        let c = a.wrapping_mul(5).wrapping_sub(b.wrapping_mul(3));
        for n in [0, 31, 32, u32::MAX] {
            assert_eq!(
                vm.call("interpolate", &[ctx, a as u32, b as u32, n]) as i32,
                if n < 32 { c } else { c ^ a }
            );
        }
    }
}

#[test]
fn issue520_general_pcm_loop_unswitches_flags_and_avoids_catmull_spills() {
    let out = compile(
        r#"
static mut PCM16: [i16; 64];
static mut PCM8: [i8; 64];
static mut PREV_Y: [i16; 32];
static mut OUT: [i16; 32];
static mut ACTIVE: u8 = 1u8;

#[inline(never)]
fn boundary_tap(idx: i32, is_16: bool) -> i32 {
    let clamped: u32 = if idx < 0i32 {
        0u32
    } else if idx >= 64i32 {
        63u32
    } else {
        idx as u32
    };
    if is_16 {
        PCM16[clamped] as i32
    } else {
        (PCM8[clamped] as i32) << 8i32
    }
}

#[inline(never)]
fn fast_noop(pos_hi: &mut u32, pos_lo: &mut u32) {
    *pos_hi = *pos_hi +% 1u32;
    *pos_lo = *pos_lo +% 1u32;
}

pub fn init_tables() {
    for i in 0u32..64u32 {
        let v: i32 = ((i as i32) -% 32i32) *% 500i32;
        PCM16[i] = v as i16;
        PCM8[i] = ((i as i32) -% 32i32) as i8;
    }
    for i in 0u32..32u32 {
        PREV_Y[i] = ((i as i32) *% 64i32) as i16;
    }
    ACTIVE = 1u8;
}

#[hot]
pub fn render_gen(
    pos_hi_in: u32,
    pos_lo_in: u32,
    inc_lo: u32,
    inc_hi: u32,
    flags: u8,
) -> i32 {
    let mut pos_hi: u32 = pos_hi_in;
    let mut pos_lo: u32 = pos_lo_in;
    let is_16: bool = (flags & 1u8) != 0u8;
    let is_loop: bool = (flags & 2u8) != 0u8;
    let is_fm: bool = (flags & 4u8) != 0u8;
    let mut ended: bool = (flags & 8u8) != 0u8;
    let fast_lo: i32 = 1i32;
    let fast_hi: i32 = 62i32;
    let loop_limit: u32 = 60u32;
    let loop_period: u32 = 40u32;

    if likely(!ended && !is_fm && is_16 && pos_hi > 100u32) {
        fast_noop(&mut pos_hi, &mut pos_lo);
    } else {
        for n in 0u32..32u32 {
            if ACTIVE == 0u8 {
                break;
            }
            let fm_i: i32 = if is_fm { PREV_Y[n] as i32 } else { 0i32 };
            let osc: i16 = if ended {
                0i16
            } else {
                let mut j0: i32 = pos_hi as i32;
                let mut m_lo: u32 = pos_lo;
                if fm_i != 0i32 {
                    let fm_lo: u32 = (fm_i as u32) << 29u32;
                    let fm_hi: i32 = fm_i >> 3i32;
                    m_lo = pos_lo +% fm_lo;
                    let c: i32 = if m_lo < pos_lo { 1i32 } else { 0i32 };
                    j0 = j0 +% fm_hi +% c;
                }
                let t: i32 = (m_lo >> 17u32) as i32;
                let mut a: i32 = 0i32;
                let mut b: i32 = 0i32;
                let mut c: i32 = 0i32;
                let mut d: i32 = 0i32;
                if j0 > fast_lo && (j0 +% 2i32) < fast_hi {
                    if is_16 {
                        let idx: u32 = (j0 -% 1i32) as u32;
                        a = PCM16[idx] as i32;
                        b = PCM16[idx +% 1u32] as i32;
                        c = PCM16[idx +% 2u32] as i32;
                        d = PCM16[idx +% 3u32] as i32;
                    } else {
                        let idx: u32 = (j0 -% 1i32) as u32;
                        a = (PCM8[idx] as i32) << 8i32;
                        b = (PCM8[idx +% 1u32] as i32) << 8i32;
                        c = (PCM8[idx +% 2u32] as i32) << 8i32;
                        d = (PCM8[idx +% 3u32] as i32) << 8i32;
                    }
                } else {
                    a = boundary_tap(j0 -% 1i32, is_16);
                    b = boundary_tap(j0, is_16);
                    c = boundary_tap(j0 +% 1i32, is_16);
                    d = boundary_tap(j0 +% 2i32, is_16);
                }
                let c1: i32 = c -% a;
                let c2: i32 = (a *% 2i32) -% (b *% 5i32) +% (c *% 4i32) -% d;
                let c3: i32 = (d -% a) +% ((b -% c) *% 3i32);
                let u0: i32 = (c3 *% t) >> 15i32;
                let u1: i32 = ((u0 +% c2) *% t) >> 15i32;
                let out_s: i32 = b +% (((u1 +% c1) *% t) >> 16i32);
                let lo1: u32 = pos_lo +% inc_lo;
                let carry: u32 = if lo1 < pos_lo { 1u32 } else { 0u32 };
                let mut hi1: u32 = pos_hi +% inc_hi +% carry;
                if is_loop {
                    if hi1 >= loop_limit {
                        hi1 = hi1 -% loop_period;
                    }
                } else if hi1 >= loop_limit {
                    ended = true;
                }
                pos_lo = lo1;
                pos_hi = hi1;
                out_s as i16
            };
            OUT[n] = osc;
        }
    }
    let mut sum: i32 = 0i32;
    for n in 0u32..32u32 {
        sum = sum +% (OUT[n] as i32);
    }
    sum +% (pos_hi as i32)
}
"#,
        StateModel::Context,
        true,
    );
    let asm = &out.asm_listing;
    // Conjunctive unswitching should produce a specialized Catmull-Rom block (`* 5` and `* 3`)
    // that has zero `[r15]` frame stores inside the interpolation block itself.
    let mut found_zero_spill_catmull = false;
    let lines: Vec<&str> = asm.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        if line.contains(" * 5") {
            let start = (0..=i)
                .rev()
                .find(|&k| lines[k].starts_with(".L_"))
                .unwrap();
            let end = (i..lines.len())
                .find(|&k| {
                    k > start
                        && (lines[k].starts_with(".L_")
                            || lines[k].trim().starts_with("goto ")
                            || lines[k].trim().starts_with("if ("))
                })
                .unwrap_or(lines.len() - 1);
            let block = &lines[start..=end];
            if block.iter().any(|l| l.contains(" * 3"))
                && !block.iter().any(|l| {
                    let t = l.trim();
                    t.starts_with("[r15") || t.starts_with("h[r15") || t.starts_with("b[r15")
                })
            {
                found_zero_spill_catmull = true;
                break;
            }
        }
    }
    assert!(
        found_zero_spill_catmull,
        "expected specialized Catmull-Rom block with zero [r15] stores:\n{asm}"
    );

    // Bit-exact VM verification across all flag combinations (specialized fast + generic fallback).
    let mut vm = Pi32v2Vm::load(asm);
    let ctx = vm.alloc_host_buf(&vec![0; out.state_size_bytes as usize]);
    vm.call("aun_state_init", &[ctx]);
    vm.call("init_tables", &[ctx]);

    let ref_render = |pos_hi_in: u32, pos_lo_in: u32, inc_lo: u32, inc_hi: u32, flags: u8| -> i32 {
        let mut pcm16 = [0i16; 64];
        let mut pcm8 = [0i8; 64];
        let mut prev_y = [0i16; 32];
        for i in 0..64 {
            pcm16[i] = ((i as i32 - 32) * 500) as i16;
            pcm8[i] = (i as i32 - 32) as i8;
        }
        for (i, slot) in prev_y.iter_mut().enumerate() {
            *slot = (i as i32 * 64) as i16;
        }
        let is_16 = (flags & 1) != 0;
        let is_loop = (flags & 2) != 0;
        let is_fm = (flags & 4) != 0;
        let mut ended = (flags & 8) != 0;
        let mut pos_hi = pos_hi_in;
        let mut pos_lo = pos_lo_in;
        let mut out = [0i16; 32];
        let btap = |idx: i32| -> i32 {
            let c = idx.clamp(0, 63) as usize;
            if is_16 {
                pcm16[c] as i32
            } else {
                (pcm8[c] as i32) << 8
            }
        };
        for n in 0..32 {
            let fm_i = if is_fm { prev_y[n] as i32 } else { 0 };
            let osc = if ended {
                0i16
            } else {
                let mut j0 = pos_hi as i32;
                let mut m_lo = pos_lo;
                if fm_i != 0 {
                    let fm_lo = (fm_i as u32) << 29;
                    let fm_hi = fm_i >> 3;
                    m_lo = pos_lo.wrapping_add(fm_lo);
                    let c = i32::from(m_lo < pos_lo);
                    j0 = j0.wrapping_add(fm_hi).wrapping_add(c);
                }
                let t = (m_lo >> 17) as i32;
                let (a, b, c, d) = if j0 > 1 && j0 + 2 < 62 {
                    let idx = (j0 - 1) as usize;
                    if is_16 {
                        (
                            pcm16[idx] as i32,
                            pcm16[idx + 1] as i32,
                            pcm16[idx + 2] as i32,
                            pcm16[idx + 3] as i32,
                        )
                    } else {
                        (
                            (pcm8[idx] as i32) << 8,
                            (pcm8[idx + 1] as i32) << 8,
                            (pcm8[idx + 2] as i32) << 8,
                            (pcm8[idx + 3] as i32) << 8,
                        )
                    }
                } else {
                    (btap(j0 - 1), btap(j0), btap(j0 + 1), btap(j0 + 2))
                };
                let c1 = c.wrapping_sub(a);
                let c2 = a
                    .wrapping_mul(2)
                    .wrapping_sub(b.wrapping_mul(5))
                    .wrapping_add(c.wrapping_mul(4))
                    .wrapping_sub(d);
                let c3 = d
                    .wrapping_sub(a)
                    .wrapping_add(b.wrapping_sub(c).wrapping_mul(3));
                let u0 = c3.wrapping_mul(t) >> 15;
                let u1 = u0.wrapping_add(c2).wrapping_mul(t) >> 15;
                let out_s = b.wrapping_add(u1.wrapping_add(c1).wrapping_mul(t) >> 16);
                let lo1 = pos_lo.wrapping_add(inc_lo);
                let carry = u32::from(lo1 < pos_lo);
                let mut hi1 = pos_hi.wrapping_add(inc_hi).wrapping_add(carry);
                if is_loop {
                    if hi1 >= 60 {
                        hi1 = hi1.wrapping_sub(40);
                    }
                } else if hi1 >= 60 {
                    ended = true;
                }
                pos_lo = lo1;
                pos_hi = hi1;
                out_s as i16
            };
            out[n] = osc;
        }
        out.iter()
            .fold(0i32, |acc, &x| acc.wrapping_add(x as i32))
            .wrapping_add(pos_hi as i32)
    };

    for (pos_hi, pos_lo, inc_lo, inc_hi, flags) in [
        (50u32, 0x4000_0000u32, 0x6000_0000u32, 1u32, 3u8), // 16-bit looped (specialized!)
        (10, 0x2000_0000, 0x8000_0000, 1, 3),               // 16-bit looped contiguous
        (50, 0x4000_0000, 0x6000_0000, 1, 1),               // 16-bit one-shot (ends mid-block)
        (50, 0x4000_0000, 0x6000_0000, 1, 2),               // 8-bit looped
        (20, 0x1000_0000, 0x5000_0000, 1, 7),               // 16-bit looped + FM
        (20, 0, 0x4000_0000, 1, 11),                        // ended = true
    ] {
        let got = vm.call(
            "render_gen",
            &[ctx, pos_hi, pos_lo, inc_lo, inc_hi, u32::from(flags)],
        ) as i32;
        let expected = ref_render(pos_hi, pos_lo, inc_lo, inc_hi, flags);
        assert_eq!(got, expected, "mismatch for flags={flags} pos_hi={pos_hi}");
    }
}

/// Issue #538: Constant integer division and remainder lower to Granlund-Montgomery
/// multiply-high + shift sequences on pi32v2 with zero hardware `/` instructions,
/// using the shorter unsigned sequence when VRP proves `lhs >= 0` and reusing the
/// quotient for same-block `x % C`.
#[test]
fn issue538_constant_div_rem_lowers_to_mulhi_bit_exact() {
    let src = r#"
        pub fn slot_nonneg_16129(vc: i32 in 0..=32512, dc: i32 in 0..=127) -> i32 {
            4096i32 -% (vc *% dc *% 16i32) / 16129i32
        }

        pub fn signed_divs(x: i32) -> i32 {
            (x / 16129i32)
                +% (x / 32512i32)
                +% (x / 129032i32)
                +% (x / 3072i32)
                +% (x / 6i32)
                +% (x / -7i32)
                +% (x / 4i32)
                +% (x / -4i32)
                +% (x / 2i32)
        }

        pub fn signed_rems(x: i32) -> i32 {
            (x % 3072i32) +% (x % 6i32) +% (x % -7i32) +% (x % 4i32)
        }

        pub fn slot_scale_32767(ux: u32) -> u32 {
            let q: u32 = ux / 16129u32;
            let r: u32 = ux % 16129u32;
            (q *% 32767u32) +% ((r *% 32767u32) / 16129u32)
        }

        pub fn unsigned_add_ind_div_rem(ux: u32) -> u32 {
            let q: u32 = ux / 7u32;
            let r: u32 = ux % 7u32;
            (q << 3u32) +% r
        }

        pub fn floor_div_3072(d: i32) -> i32 {
            let q: i32 = d / 3072i32;
            let r: i32 = d % 3072i32;
            if r < 0i32 {
                q -% 1i32
            } else {
                q
            }
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front-end compile #538");
    let mut opts = CompileOptions::release();
    opts.state_model = StateModel::Context;
    let out = compile_pi32v2(&prog, opts).expect("compile_pi32v2 #538");
    let asm = &out.asm_listing;

    // Zero hardware `/` instructions should remain for any constant divisor.
    let div_lines: Vec<&str> = asm
        .lines()
        .filter(|l| {
            let t = l.trim();
            !t.starts_with(';') && t.contains(" / ")
        })
        .collect();
    assert!(
        div_lines.is_empty(),
        "#538: expected zero hardware `/` instructions, found:\n{div_lines:#?}\n\n{asm}"
    );

    // VRP proves `vc *% dc *% 16i32 >= 0`, so `slot_nonneg_16129` must use the unsigned mulhi `(u)`.
    let fn_body = |name: &str| -> String {
        let marker = format!("_{name}:");
        let start = asm.find(&marker).expect(name);
        let rest = &asm[start..];
        let end = rest.find("\n\t.size\t").unwrap_or(rest.len());
        rest[..end].to_string()
    };
    let nonneg_asm = fn_body("slot_nonneg_16129");
    assert!(
        nonneg_asm.contains("r1_r0 = ")
            && nonneg_asm.contains("(u)")
            && !nonneg_asm.contains("(s)"),
        "#538: expected unsigned mulhi `(u)` for VRP-proven non-negative i32 / 16129:\n{nonneg_asm}"
    );

    // `slot_scale_32767` has `q = ux / 16129`, `r = ux % 16129` (reusing q), and `(r * 32767) / 16129`:
    // should emit exactly 2 `r1_r0` multiplies (not 3).
    let scale_asm = fn_body("slot_scale_32767");
    let scale_mul64s = scale_asm
        .lines()
        .filter(|l| l.trim().starts_with("r1_r0 = "))
        .count();
    assert_eq!(
        scale_mul64s, 2,
        "#538: expected ux % 16129 to reuse q = ux / 16129 (2 mul64s total):\n{scale_asm}"
    );

    // `unsigned_add_ind_div_rem` has `q = ux / 7` and `r = ux % 7`: 1 mul64 total.
    let add7_asm = fn_body("unsigned_add_ind_div_rem");
    let add7_mul64s = add7_asm
        .lines()
        .filter(|l| l.trim().starts_with("r1_r0 = "))
        .count();
    assert_eq!(
        add7_mul64s, 1,
        "#538: expected ux % 7 to reuse q = ux / 7 (1 mul64 total):\n{add7_asm}"
    );

    let mut vm = Pi32v2Vm::load(asm);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes.max(16) as usize]);

    for (vc, dc) in [(0, 0), (1, 1), (1000, 50), (16129, 127), (32512, 127)] {
        let got = vm.call("slot_nonneg_16129", &[ctx, vc as u32, dc as u32]) as i32;
        let expected = 4096i32.wrapping_sub((vc * dc * 16) / 16129);
        assert_eq!(got, expected, "slot_nonneg_16129({vc}, {dc})");
    }

    for x in [
        0i32,
        1,
        -1,
        5,
        -5,
        6,
        -6,
        7,
        -7,
        -3071,
        -3072,
        -3073,
        3071,
        3072,
        16128,
        16129,
        -16129,
        32512,
        -32512,
        129032,
        -129032,
        1_000_000,
        -1_000_000,
        i32::MAX,
        i32::MIN,
        i32::MIN + 1,
    ] {
        let got_d = vm.call("signed_divs", &[ctx, x as u32]) as i32;
        let exp_d = (x / 16129)
            .wrapping_add(x / 32512)
            .wrapping_add(x / 129032)
            .wrapping_add(x / 3072)
            .wrapping_add(x / 6)
            .wrapping_add(x / -7)
            .wrapping_add(x / 4)
            .wrapping_add(x / -4)
            .wrapping_add(x / 2);
        assert_eq!(got_d, exp_d, "signed_divs({x})");

        let got_r = vm.call("signed_rems", &[ctx, x as u32]) as i32;
        let exp_r = (x % 3072)
            .wrapping_add(x % 6)
            .wrapping_add(x % -7)
            .wrapping_add(x % 4);
        assert_eq!(got_r, exp_r, "signed_rems({x})");

        let got_f = vm.call("floor_div_3072", &[ctx, x as u32]) as i32;
        let exp_f = x.div_euclid(3072);
        assert_eq!(got_f, exp_f, "floor_div_3072({x})");
    }

    for ux in [
        0u32,
        1,
        6,
        7,
        8,
        16128,
        16129,
        16130,
        32257,
        100_000,
        1_000_000,
        0x7FFF_FFFF,
        0x8000_0000,
        u32::MAX - 1,
        u32::MAX,
    ] {
        let got_s = vm.call("slot_scale_32767", &[ctx, ux]);
        let q = ux / 16129;
        let r = ux % 16129;
        let exp_s = q
            .wrapping_mul(32767)
            .wrapping_add(r.wrapping_mul(32767) / 16129);
        assert_eq!(got_s, exp_s, "slot_scale_32767({ux})");

        let got_7 = vm.call("unsigned_add_ind_div_rem", &[ctx, ux]);
        let exp_7 = (ux / 7).wrapping_shl(3).wrapping_add(ux % 7);
        assert_eq!(got_7, exp_7, "unsigned_add_ind_div_rem({ux})");
    }
}

#[test]
fn issue537_osc_fm_r16_and_osc_run_wrap_hot_loops() {
    let src = r#"
static mut PCM16: [i16; 256];
static mut PCM8: [i8; 256];
static mut PREV_Y: [i16; 32];
static mut VOICE_OSC: [i16; 64];

pub fn init_osc_tables() {
    for i in 0u32..256u32 {
        let v: i32 = (((i as i32) *% 251i32) -% 32000i32);
        PCM16[i] = v as i16;
        PCM8[i] = ((i as i32) -% 128i32) as i8;
    }
    for i in 0u32..32u32 {
        PREV_Y[i] = (((i as i32) -% 16i32) *% 180i32) as i16;
    }
}

#[inline(never)]
fn slow_fm_tap(base: u32, idx: i32, m: i32, l: i32) -> i32 {
    let mut k: i32 = idx -% m;
    while k < 0i32 {
        k = k +% l;
    }
    while k >= l {
        k = k -% l;
    }
    PCM16[(base +% ((m +% k) as u32)) & 255u32] as i32
}

#[hot]
pub fn osc_fm_r16(
    v_off: u32,
    pcm_base: u32,
    pos_hi_in: u32,
    pos_lo_in: u32,
    step: u32,
    inc_lo: u32,
    m: i32,
    l: i32,
    stop_at: u32,
) -> i32 {
    let mut p: u32 = pos_hi_in;
    let mut lo: u32 = pos_lo_in;
    let l2: i32 = m +% l;
    let mut acc: i32 = 0i32;
    for n in 0u32..32u32 {
        let fm_i: i32 = PREV_Y[n] as i32;
        let fm_lo: u32 = (fm_i as u32) << 29u32;
        let fm_hi: i32 = fm_i >> 3i32;
        let m_lo: u32 = lo +% fm_lo;
        let mc: i32 = if m_lo < lo { 1i32 } else { 0i32 };
        let mut j0: i32 = (p as i32) +% fm_hi +% mc;
        if j0 < m {
            j0 = j0 +% l;
        } else if j0 >= l2 {
            j0 = j0 -% l;
        }
        let t: i32 = (m_lo >> 17u32) as i32;
        let mut a: i32 = 0i32;
        let mut b: i32 = 0i32;
        let mut c: i32 = 0i32;
        let mut d: i32 = 0i32;
        if j0 >= m && j0 < l2 {
            let mut ia: i32 = j0 -% 1i32;
            if ia < m { ia = ia +% l; }
            let ib: i32 = j0;
            let mut ic: i32 = j0 +% 1i32;
            if ic >= l2 { ic = ic -% l; }
            let mut id: i32 = j0 +% 2i32;
            if id >= l2 { id = id -% l; }
            a = PCM16[pcm_base +% (ia as u32)] as i32;
            b = PCM16[pcm_base +% (ib as u32)] as i32;
            c = PCM16[pcm_base +% (ic as u32)] as i32;
            d = PCM16[pcm_base +% (id as u32)] as i32;
        } else {
            a = slow_fm_tap(pcm_base, j0 -% 1i32, m, l);
            b = slow_fm_tap(pcm_base, j0, m, l);
            c = slow_fm_tap(pcm_base, j0 +% 1i32, m, l);
            d = slow_fm_tap(pcm_base, j0 +% 2i32, m, l);
        }
        let c1: i32 = c -% a;
        let c2: i32 = (a *% 2i32) -% (b *% 5i32) +% (c *% 4i32) -% d;
        let c3: i32 = (d -% a) +% ((b -% c) *% 3i32);
        let u0: i32 = (c3 *% t) >> 15i32;
        let u1: i32 = ((u0 +% c2) *% t) >> 15i32;
        let out_s: i32 = b +% (((u1 +% c1) *% t) >> 16i32);
        let sat: i16 = out_s as| i16;
        VOICE_OSC[v_off +% n] = sat;
        acc = acc +% (sat as i32);
        let lo1: u32 = lo +% inc_lo;
        let carry: u32 = if lo1 < lo { 1u32 } else { 0u32 };
        let mut p1: u32 = p +% step +% carry;
        if p1 >= stop_at {
            p1 = p1 -% (l as u32);
        }
        lo = lo1;
        p = p1;
    }
    acc
}

fn loop_tap(
    pcm_base: u32,
    idx: i32,
    m: i32,
    l: i32,
    l2: i32,
    is_pp: bool,
    is_16: bool,
) -> i32 {
    let mut k: i32 = idx -% m;
    if k < 0i32 {
        k = k +% l2;
    } else if k >= l2 {
        k = k -% l2;
    }
    let pos: i32 = if is_pp && k >= l {
        l2 -% 1i32 -% k
    } else {
        k
    };
    let adr: u32 = pcm_base +% ((m +% pos) as u32);
    if is_16 {
        PCM16[adr] as i32
    } else {
        (PCM8[adr] as i32) << 8i32
    }
}

#[hot]
pub fn osc_run_wrap(
    v_off: u32,
    pcm_base: u32,
    pos_hi_in: u32,
    pos_lo_in: u32,
    step: u32,
    inc_lo: u32,
    m: i32,
    l: i32,
    l2: i32,
    is_pp: bool,
    is_16: bool,
) -> i32 {
    let mut p: u32 = pos_hi_in;
    let mut lo: u32 = pos_lo_in;
    let mut acc: i32 = 0i32;
    for n in 0u32..32u32 {
        let j0: i32 = p as i32;
        let t: i32 = (lo >> 17u32) as i32;
        let a: i32 = loop_tap(pcm_base, j0 -% 1i32, m, l, l2, is_pp, is_16);
        let b: i32 = loop_tap(pcm_base, j0, m, l, l2, is_pp, is_16);
        let c: i32 = loop_tap(pcm_base, j0 +% 1i32, m, l, l2, is_pp, is_16);
        let d: i32 = loop_tap(pcm_base, j0 +% 2i32, m, l, l2, is_pp, is_16);
        let c1: i32 = c -% a;
        let c2: i32 = (a *% 2i32) -% (b *% 5i32) +% (c *% 4i32) -% d;
        let c3: i32 = (d -% a) +% ((b -% c) *% 3i32);
        let u0: i32 = (c3 *% t) >> 15i32;
        let u1: i32 = ((u0 +% c2) *% t) >> 15i32;
        let out_s: i32 = b +% (((u1 +% c1) *% t) >> 16i32);
        let sat: i16 = out_s as| i16;
        VOICE_OSC[v_off +% n] = sat;
        acc = acc +% (sat as i32);
        let lo1: u32 = lo +% inc_lo;
        let carry: u32 = if lo1 < lo { 1u32 } else { 0u32 };
        let mut p1: u32 = p +% step +% carry;
        let end_p: u32 = (m +% l2) as u32;
        if p1 >= end_p {
            p1 = p1 -% (l2 as u32);
        }
        lo = lo1;
        p = p1;
    }
    acc
}
"#;

    let out = compile(src, StateModel::Context, true);
    let asm = &out.asm_listing;
    let fn_body = |name: &str| -> String {
        let marker = format!("_{name}:");
        let start = asm.find(&marker).expect(name);
        let rest = &asm[start..];
        let end = rest.find("\n\t.size\t").unwrap_or(rest.len());
        rest[..end].to_string()
    };
    let fm_asm = fn_body("osc_fm_r16");
    let wrap_asm = fn_body("osc_run_wrap");

    // #537 structural checks:
    // 1. Neither function emits branching `.L_sel_fl_` selects (all lowered via predicated ops).
    assert!(
        !fm_asm.contains(".L_sel_fl_") && !wrap_asm.contains(".L_sel_fl_"),
        "#537: expected zero branching `.L_sel_fl_` selects:\n{fm_asm}\n{wrap_asm}"
    );
    // 2. `osc_run_wrap` unswitches cleanly into all 4 `(is_pp, is_16)` specialized loops.
    let wrap_backedges = wrap_asm
        .lines()
        .filter(|l| {
            let t = l.trim();
            t.starts_with("if (") && t.contains("< 32) goto .L_f")
        })
        .count();
    assert_eq!(
        wrap_backedges, 4,
        "#537: expected 4 specialized `(is_pp, is_16)` loops in osc_run_wrap, got {wrap_backedges}:\n{wrap_asm}"
    );
    // 3. `osc_fm_r16` rematerializes `&PCM16` once (not 4 reloads) and avoids spilling taps
    //    on the inline 4-tap path (4 halfword loads in `.L_f2_bb14` with zero `[r15+` stores).
    let fm_inline_has_zero_tap_spills = fm_asm.split("\n.L_").any(|blk| {
        let h_loads = blk
            .lines()
            .filter(|l| l.trim().contains("= h[") && l.trim().contains("<<1] (s)"))
            .count();
        let frame_stores = blk
            .lines()
            .filter(|l| {
                let t = l.trim();
                t.starts_with("[r15+") || t.starts_with("h[r15+") || t.starts_with("b[r15+")
            })
            .count();
        h_loads == 4 && frame_stores == 0
    });
    assert!(
        fm_inline_has_zero_tap_spills,
        "#537: expected osc_fm_r16 inline 4-tap block to have zero [r15+] stores:\n{fm_asm}"
    );

    // Reference Rust models for bit-exact VM parity.
    let pcm16: [i16; 256] = std::array::from_fn(|i| ((i as i32 * 251) - 32000) as i16);
    let pcm8: [i8; 256] = std::array::from_fn(|i| (i as i32 - 128) as i8);
    let prev_y: [i16; 32] = std::array::from_fn(|i| ((i as i32 - 16) * 180) as i16);
    let ref_slow_fm_tap = |base: u32, idx: i32, m: i32, l: i32| -> i32 {
        let mut k = idx.wrapping_sub(m);
        while k < 0 {
            k = k.wrapping_add(l);
        }
        while k >= l {
            k = k.wrapping_sub(l);
        }
        pcm16[(base.wrapping_add((m.wrapping_add(k)) as u32) & 255) as usize] as i32
    };
    let ref_osc_fm_r16 = |pcm_base: u32,
                          pos_hi_in: u32,
                          pos_lo_in: u32,
                          step: u32,
                          inc_lo: u32,
                          m: i32,
                          l: i32,
                          stop_at: u32|
     -> i32 {
        let mut p = pos_hi_in;
        let mut lo = pos_lo_in;
        let l2 = m.wrapping_add(l);
        let mut acc = 0i32;
        for &fm_s in &prev_y {
            let fm_i = fm_s as i32;
            let fm_lo = (fm_i as u32) << 29;
            let fm_hi = fm_i >> 3;
            let m_lo = lo.wrapping_add(fm_lo);
            let mc = if m_lo < lo { 1i32 } else { 0i32 };
            let mut j0 = (p as i32).wrapping_add(fm_hi).wrapping_add(mc);
            if j0 < m {
                j0 = j0.wrapping_add(l);
            } else if j0 >= l2 {
                j0 = j0.wrapping_sub(l);
            }
            let t = (m_lo >> 17) as i32;
            let (a, b, c, d) = if j0 >= m && j0 < l2 {
                let mut ia = j0.wrapping_sub(1);
                if ia < m {
                    ia = ia.wrapping_add(l);
                }
                let ib = j0;
                let mut ic = j0.wrapping_add(1);
                if ic >= l2 {
                    ic = ic.wrapping_sub(l);
                }
                let mut id = j0.wrapping_add(2);
                if id >= l2 {
                    id = id.wrapping_sub(l);
                }
                (
                    pcm16[pcm_base.wrapping_add(ia as u32) as usize] as i32,
                    pcm16[pcm_base.wrapping_add(ib as u32) as usize] as i32,
                    pcm16[pcm_base.wrapping_add(ic as u32) as usize] as i32,
                    pcm16[pcm_base.wrapping_add(id as u32) as usize] as i32,
                )
            } else {
                (
                    ref_slow_fm_tap(pcm_base, j0.wrapping_sub(1), m, l),
                    ref_slow_fm_tap(pcm_base, j0, m, l),
                    ref_slow_fm_tap(pcm_base, j0.wrapping_add(1), m, l),
                    ref_slow_fm_tap(pcm_base, j0.wrapping_add(2), m, l),
                )
            };
            let c1 = c.wrapping_sub(a);
            let c2 = a
                .wrapping_mul(2)
                .wrapping_sub(b.wrapping_mul(5))
                .wrapping_add(c.wrapping_mul(4))
                .wrapping_sub(d);
            let c3 = d
                .wrapping_sub(a)
                .wrapping_add(b.wrapping_sub(c).wrapping_mul(3));
            let u0 = c3.wrapping_mul(t) >> 15;
            let u1 = u0.wrapping_add(c2).wrapping_mul(t) >> 15;
            let out_s = b.wrapping_add(u1.wrapping_add(c1).wrapping_mul(t) >> 16);
            let sat = out_s.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            acc = acc.wrapping_add(sat as i32);
            let lo1 = lo.wrapping_add(inc_lo);
            let carry = u32::from(lo1 < lo);
            let mut p1 = p.wrapping_add(step).wrapping_add(carry);
            if p1 >= stop_at {
                p1 = p1.wrapping_sub(l as u32);
            }
            lo = lo1;
            p = p1;
        }
        acc
    };
    let ref_loop_tap =
        |pcm_base: u32, idx: i32, m: i32, l: i32, l2: i32, is_pp: bool, is_16: bool| -> i32 {
            let mut k = idx.wrapping_sub(m);
            if k < 0 {
                k = k.wrapping_add(l2);
            } else if k >= l2 {
                k = k.wrapping_sub(l2);
            }
            let pos = if is_pp && k >= l {
                l2.wrapping_sub(1).wrapping_sub(k)
            } else {
                k
            };
            let adr = pcm_base.wrapping_add(m.wrapping_add(pos) as u32) as usize;
            if is_16 {
                pcm16[adr] as i32
            } else {
                (pcm8[adr] as i32) << 8
            }
        };
    let ref_osc_run_wrap = |pcm_base: u32,
                            pos_hi_in: u32,
                            pos_lo_in: u32,
                            step: u32,
                            inc_lo: u32,
                            m: i32,
                            l: i32,
                            l2: i32,
                            is_pp: bool,
                            is_16: bool|
     -> i32 {
        let mut p = pos_hi_in;
        let mut lo = pos_lo_in;
        let mut acc = 0i32;
        for _ in 0..32usize {
            let j0 = p as i32;
            let t = (lo >> 17) as i32;
            let a = ref_loop_tap(pcm_base, j0.wrapping_sub(1), m, l, l2, is_pp, is_16);
            let b = ref_loop_tap(pcm_base, j0, m, l, l2, is_pp, is_16);
            let c = ref_loop_tap(pcm_base, j0.wrapping_add(1), m, l, l2, is_pp, is_16);
            let d = ref_loop_tap(pcm_base, j0.wrapping_add(2), m, l, l2, is_pp, is_16);
            let c1 = c.wrapping_sub(a);
            let c2 = a
                .wrapping_mul(2)
                .wrapping_sub(b.wrapping_mul(5))
                .wrapping_add(c.wrapping_mul(4))
                .wrapping_sub(d);
            let c3 = d
                .wrapping_sub(a)
                .wrapping_add(b.wrapping_sub(c).wrapping_mul(3));
            let u0 = c3.wrapping_mul(t) >> 15;
            let u1 = u0.wrapping_add(c2).wrapping_mul(t) >> 15;
            let out_s = b.wrapping_add(u1.wrapping_add(c1).wrapping_mul(t) >> 16);
            let sat = out_s.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            acc = acc.wrapping_add(sat as i32);
            let lo1 = lo.wrapping_add(inc_lo);
            let carry = u32::from(lo1 < lo);
            let mut p1 = p.wrapping_add(step).wrapping_add(carry);
            let end_p = m.wrapping_add(l2) as u32;
            if p1 >= end_p {
                p1 = p1.wrapping_sub(l2 as u32);
            }
            lo = lo1;
            p = p1;
        }
        acc
    };

    let mut vm = Pi32v2Vm::load(asm);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    vm.call("aun_state_init", &[ctx]);
    vm.call("init_osc_tables", &[ctx]);

    // 1. `osc_fm_r16` with both boundary slow-path wraps and inline fast-path samples.
    let exp_fm = ref_osc_fm_r16(8, 40, 0x3000_0000, 1, 0x4000_0000, 20, 80, 100);
    let r_fm = vm.call(
        "osc_fm_r16",
        &[ctx, 0, 8, 40, 0x3000_0000, 1, 0x4000_0000, 20, 80, 100],
    ) as i32;
    assert_eq!(r_fm, exp_fm, "osc_fm_r16 bit-exact parity");
    assert!(
        vm.last_r15_accesses <= 560,
        "#537: expected reduced [r15+] accesses in osc_fm_r16, got {}",
        vm.last_r15_accesses
    );

    // 2. `osc_run_wrap` across all 4 `(is_pp, is_16)` configurations (bit-exact + bounded cost).
    for (is_pp, is_16) in [(0u32, 0u32), (0, 1), (1, 0), (1, 1)] {
        let l2 = if is_pp != 0 { 160 } else { 80 };
        let exp_wrap = ref_osc_run_wrap(
            8,
            95,
            0x3000_0000,
            1,
            0x4000_0000,
            20,
            80,
            l2,
            is_pp != 0,
            is_16 != 0,
        );
        let r_wrap = vm.call(
            "osc_run_wrap",
            &[
                ctx,
                0,
                8,
                95,
                0x3000_0000,
                1,
                0x4000_0000,
                20,
                80,
                l2 as u32,
                is_pp,
                is_16,
            ],
        ) as i32;
        assert_eq!(
            r_wrap, exp_wrap,
            "osc_run_wrap(pp={is_pp}, 16={is_16}) bit-exact parity"
        );
        assert!(
            vm.last_r15_accesses <= 640,
            "#537: expected reduced [r15+] accesses in osc_run_wrap(pp={is_pp}, 16={is_16}), got {}",
            vm.last_r15_accesses
        );
    }
}

/// Issue #539: 3-flag `osc_run_wrap` (`stop_clear`, `is_pp`, `is_16`) with byte-addressed
/// 16-bit LE PCM, large Uchiguri frame (> 255 byte offsets using `b[r15+r14]`), and
/// ping-pong seam reflection (`if k >= l { l2 - k } else { k }`) with `stop_clear = false`,
/// `is_pp = true`, `is_16 = true`, `l = 40`, `p = 80`, `step = 30`.
#[test]
fn issue539_osc_run_wrap_pp16_stop_clear_false_parity() {
    let src = r#"
static mut PCM: [u8; 320] = [0u8; 320];
static mut VOICE_OSC: [i16; 32] = [0i16; 32];

pub fn init_pcm() {
    let mut s: u32 = 0x1234_5678u32;
    for i in 0u32..320u32 {
        s = s *% 1664525u32 +% 1013904223u32;
        PCM[i] = (s >> 16u32) as u8;
    }
}

fn read_le16(byte_off: u32) -> i32 {
    let lo: u32 = PCM[byte_off] as u32;
    let hi: u32 = PCM[byte_off +% 1u32] as u32;
    ((lo | (hi << 8u32)) as i16) as i32
}

fn loop_tap(
    pcm_byte_base: u32,
    idx: i32,
    l: i32,
    l2: i32,
    p: i32,
    is_pp: bool,
    is_16: bool,
) -> i32 {
    let mut k: i32 = idx;
    if k < 0i32 {
        k = k +% p;
    } else if k >= p {
        k = k -% p;
    }
    let pos: i32 = if is_pp {
        if k >= l { l2 -% k } else { k }
    } else {
        k
    };
    if is_16 {
        read_le16(pcm_byte_base +% ((pos as u32) << 1u32))
    } else {
        ((PCM[pcm_byte_base +% (pos as u32)] as i8) as i32) << 8i32
    }
}

#[hot]
pub fn osc_run_wrap_3flag(
    v_off: u32,
    pcm_byte_base: u32,
    pos_hi_in: u32,
    pos_lo_in: u32,
    step: u32,
    inc_lo: u32,
    l: i32,
    l2: i32,
    p: i32,
    stop_clear: bool,
    is_pp: bool,
    is_16: bool,
) -> i32 {
    let mut pos: u32 = pos_hi_in;
    let mut lo: u32 = pos_lo_in;
    let mut n: u32 = 0u32;
    while n < 32u32 {
        let j0: i32 = pos as i32;
        if stop_clear {
            if j0 >= 1i32 && (j0 +% 2i32) < l {
                break;
            }
        }
        let t: i32 = (lo >> 17u32) as i32;
        let a: i32 = loop_tap(pcm_byte_base, j0 -% 1i32, l, l2, p, is_pp, is_16);
        let b: i32 = loop_tap(pcm_byte_base, j0, l, l2, p, is_pp, is_16);
        let c: i32 = loop_tap(pcm_byte_base, j0 +% 1i32, l, l2, p, is_pp, is_16);
        let d: i32 = loop_tap(pcm_byte_base, j0 +% 2i32, l, l2, p, is_pp, is_16);
        let c1: i32 = c -% a;
        let c2: i32 = (a *% 2i32) -% (b *% 5i32) +% (c *% 4i32) -% d;
        let c3: i32 = (d -% a) +% ((b -% c) *% 3i32);
        let u0: i32 = (c3 *% t) >> 15i32;
        let u1: i32 = ((u0 +% c2) *% t) >> 15i32;
        let out_s: i32 = b +% (((u1 +% c1) *% t) >> 16i32);
        VOICE_OSC[v_off +% n] = out_s as| i16;
        let lo1: u32 = lo +% inc_lo;
        let carry: u32 = if lo1 < lo { 1u32 } else { 0u32 };
        let mut p1: u32 = pos +% step +% carry;
        if p1 >= (p as u32) {
            p1 = p1 -% (p as u32);
        }
        lo = lo1;
        pos = p1;
        n = n +% 1u32;
    }
    let mut acc: i32 = 0i32;
    for i in 0u32..n {
        acc = acc +% ((VOICE_OSC[v_off +% i] as i32) *% ((i +% 1u32) as i32));
    }
    acc
}

pub fn get_sample(i: u32) -> i32 {
    VOICE_OSC[i] as i32
}
"#;

    let out = compile(src, StateModel::Context, true);
    let asm = &out.asm_listing;

    let mut pcm = [0u8; 320];
    let mut s = 0x1234_5678u32;
    for byte in &mut pcm {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *byte = (s >> 16) as u8;
    }
    let ref_tap = |pcm_base: u32, idx: i32, l: i32, l2: i32, p: i32, is_pp: bool, is_16: bool| {
        let mut k = idx;
        if k < 0 {
            k = k.wrapping_add(p);
        } else if k >= p {
            k = k.wrapping_sub(p);
        }
        let pos = if is_pp && k >= l {
            l2.wrapping_sub(k)
        } else {
            k
        };
        if is_16 {
            let off = pcm_base.wrapping_add((pos as u32) << 1) as usize;
            i16::from_le_bytes([pcm[off], pcm[off + 1]]) as i32
        } else {
            let off = pcm_base.wrapping_add(pos as u32) as usize;
            (pcm[off] as i8 as i32) << 8
        }
    };
    let ref_run = |pcm_base: u32,
                   pos_hi_in: u32,
                   pos_lo_in: u32,
                   step: u32,
                   inc_lo: u32,
                   l: i32,
                   l2: i32,
                   p: i32,
                   stop_clear: bool,
                   is_pp: bool,
                   is_16: bool|
     -> (i32, Vec<i16>) {
        let mut pos = pos_hi_in;
        let mut lo = pos_lo_in;
        let mut out_samps = Vec::new();
        for _ in 0..32u32 {
            let j0 = pos as i32;
            if stop_clear && j0 >= 1 && j0 + 2 < l {
                break;
            }
            let t = (lo >> 17) as i32;
            let a = ref_tap(pcm_base, j0 - 1, l, l2, p, is_pp, is_16);
            let b = ref_tap(pcm_base, j0, l, l2, p, is_pp, is_16);
            let c = ref_tap(pcm_base, j0 + 1, l, l2, p, is_pp, is_16);
            let d = ref_tap(pcm_base, j0 + 2, l, l2, p, is_pp, is_16);
            let c1 = c.wrapping_sub(a);
            let c2 = a
                .wrapping_mul(2)
                .wrapping_sub(b.wrapping_mul(5))
                .wrapping_add(c.wrapping_mul(4))
                .wrapping_sub(d);
            let c3 = d
                .wrapping_sub(a)
                .wrapping_add(b.wrapping_sub(c).wrapping_mul(3));
            let u0 = c3.wrapping_mul(t) >> 15;
            let u1 = u0.wrapping_add(c2).wrapping_mul(t) >> 15;
            let out_s = b.wrapping_add(u1.wrapping_add(c1).wrapping_mul(t) >> 16);
            out_samps.push(out_s.clamp(i16::MIN as i32, i16::MAX as i32) as i16);
            let lo1 = lo.wrapping_add(inc_lo);
            let carry = u32::from(lo1 < lo);
            let mut p1 = pos.wrapping_add(step).wrapping_add(carry);
            while p1 >= p as u32 {
                p1 = p1.wrapping_sub(p as u32);
            }
            lo = lo1;
            pos = p1;
        }
        let mut acc = 0i32;
        for (i, &v) in out_samps.iter().enumerate() {
            acc = acc.wrapping_add((v as i32).wrapping_mul((i + 1) as i32));
        }
        (acc, out_samps)
    };

    let mut vm = Pi32v2Vm::load(asm);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    vm.call("aun_state_init", &[ctx]);
    vm.call("init_pcm", &[ctx]);

    for (l, step, inc_lo, stop_clear, is_pp, is_16) in [
        (40i32, 30u32, 0x5555_0000u32, false, true, true),
        (40, 30, 0x0000_0000, false, true, true),
        (40, 30, 0x5555_0000, false, true, false),
        (40, 30, 0x5555_0000, false, false, true),
        (40, 30, 0x5555_0000, false, false, false),
        (64, 30, 0x5555_0000, true, true, true),
        (70, 30, 0x5555_0000, true, true, true),
        (40, 1, 0x4000_0000, true, true, true),
    ] {
        let p = if is_pp { l * 2 } else { l };
        let l2 = l * 2 - 1;
        let (exp_acc, exp_samps) = ref_run(
            20,
            0,
            0x2000_0000,
            step,
            inc_lo,
            l,
            l2,
            p,
            stop_clear,
            is_pp,
            is_16,
        );
        let got_acc = vm.call(
            "osc_run_wrap_3flag",
            &[
                ctx,
                0,
                20,
                0,
                0x2000_0000,
                step,
                inc_lo,
                l as u32,
                l2 as u32,
                p as u32,
                u32::from(stop_clear),
                u32::from(is_pp),
                u32::from(is_16),
            ],
        ) as i32;
        if got_acc != exp_acc {
            for (i, &exp_s) in exp_samps.iter().enumerate() {
                let got_s = vm.call("get_sample", &[ctx, i as u32]) as i32;
                if got_s != exp_s as i32 {
                    panic!(
                        "MISMATCH l={l} stop_clear={stop_clear} pp={is_pp} 16={is_16} at sample {i}: got={got_s} exp={exp_s}\n{asm}"
                    );
                }
            }
            panic!("ACC MISMATCH got={got_acc} exp={exp_acc}\n{asm}");
        }
    }
}

/// Regression test for #917: narrowing `i32 -> i16` and `i32 -> u8` casts feeding halfword/byte
/// stores must not emit redundant `.l (s)` / `.l (u)` / `.b0` extensions before `h[...]` / `b[...]`.
#[test]
fn issue917_drop_ext_before_halfword_and_byte_stores() {
    let src = r#"
static mut RV_H: [i32; 64] = [0i32; 64];
static mut REV_L: [i16; 64] = [0i16; 64];
static mut REV_B: [u8; 64] = [0u8; 64];

pub fn init_rv() {
    for i in 0u32..64u32 {
        RV_H[i] = (i as i32) *% 1000i32 -% 20000i32;
    }
}

pub fn copy_half(hb: u32, w1: u32) {
    for k in 0u32..8u32 {
        REV_L[w1 +% k] = RV_H[hb +% k] as i16;
    }
}

pub fn copy_byte(hb: u32, w1: u32) {
    for k in 0u32..8u32 {
        REV_B[w1 +% k] = RV_H[hb +% k] as u8;
    }
}

pub fn read_half(idx: u32) -> i32 {
    REV_L[idx] as i32
}

pub fn read_byte(idx: u32) -> u32 {
    REV_B[idx] as u32
}
"#;
    let out = compile(src, StateModel::Context, true);
    let asm = &out.asm_listing;
    let extract_fn = |name: &str| {
        let marker = format!("__{name}:\n");
        let pat = asm
            .find(&format!("{name}:\n"))
            .or_else(|| asm.find(&marker))
            .unwrap_or_else(|| panic!("missing fn {name}:\n{asm}"));
        asm[pat..].split("\n.size\t").next().unwrap()
    };
    let half_fn = extract_fn("copy_half");
    let byte_fn = extract_fn("copy_byte");
    assert!(
        !half_fn.contains(".l (s)") && !half_fn.contains(".l (u)"),
        "#917: copy_half must not emit .l (s)/.l (u) before h[...] store:\n{half_fn}"
    );
    assert!(
        !byte_fn.contains(".b0 (s)") && !byte_fn.contains(".b0 (u)"),
        "#917: copy_byte must not emit .b0 (s)/.b0 (u) before b[...] store:\n{byte_fn}"
    );

    let mut vm = Pi32v2Vm::load(asm);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    vm.call("aun_state_init", &[ctx]);
    vm.call("init_rv", &[ctx]);
    vm.call("copy_half", &[ctx, 4, 2]);
    vm.call("copy_byte", &[ctx, 4, 2]);
    for k in 0u32..8u32 {
        let src_val = ((4 + k) as i32).wrapping_mul(1000).wrapping_sub(20000);
        assert_eq!(
            vm.call("read_half", &[ctx, 2 + k]) as i32,
            (src_val as i16) as i32
        );
        assert_eq!(vm.call("read_byte", &[ctx, 2 + k]), (src_val as u8) as u32);
    }
}

/// Regression test for #919: an unrolled constant clear loop inside a conditional branch of an
/// outer loop must not hoist all 32 element addresses into frame slots before the outer loop.
#[test]
fn issue919_unrolled_const_clear_loop_does_not_hoist_and_spill_element_addrs() {
    let src = r#"
static mut V_ACTIVE: [bool; 16] = [false; 16];
static mut IS_MOD: [bool; 16] = [false; 16];
static mut PREV_Y: [i16; 32] = [0i16; 32];
static mut OUT_ACC: i32 = 0i32;

pub fn setup() {
    for i in 0u8..32u8 {
        PREV_Y[i] = 77i16;
    }
    V_ACTIVE[0] = true;
    IS_MOD[1] = true;
}

pub fn render_block() {
    let mut acc: i32 = 0i32;
    for v in 0u8..16u8 {
        if V_ACTIVE[v] {
            acc = acc +% (PREV_Y[v] as i32);
        } else if IS_MOD[v] {
            for n in 0u8..32u8 {
                PREV_Y[n] = 0i16;
            }
        }
    }
    OUT_ACC = acc;
}

pub fn get_prev_y(i: u32) -> i32 {
    PREV_Y[i] as i32
}

pub fn get_acc() -> i32 {
    OUT_ACC
}
"#;
    let out = compile(src, StateModel::Context, true);
    let asm = &out.asm_listing;
    let pat = asm
        .find("render_block:\n")
        .or_else(|| asm.find("__render_block:\n"))
        .unwrap_or_else(|| panic!("missing render_block:\n{asm}"));
    let body = asm[pat..].split("\n.size\t").next().unwrap();
    // Must not spill dozens of hoisted element addresses into [r15+off] frame slots!
    let r15_word_stores = body
        .lines()
        .filter(|l| {
            let t = l.trim();
            t.starts_with("[r15+") && t.contains("] = r")
        })
        .count();
    assert!(
        r15_word_stores <= 8,
        "#919: render_block must not hoist/spill 32 element addresses into [r15+off] (found {r15_word_stores}):\n{body}"
    );

    let mut vm = Pi32v2Vm::load(asm);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    vm.call("aun_state_init", &[ctx]);
    vm.call("setup", &[ctx]);
    vm.call("render_block", &[ctx]);
    assert_eq!(vm.call("get_acc", &[ctx]) as i32, 77);
    for i in 0u32..32u32 {
        assert_eq!(vm.call("get_prev_y", &[ctx, i]) as i32, 0);
    }
}

/// Regression test for #916: constant-offset array accesses in `rv_mix` (`RV_H[k +% 16*m]`) must
/// use a single running pointer with immediate displacements (`[rB+64]`, `[rB+128]`, ...) instead
/// of recomputing `k + 16*m`, shifting `<< 2`, and spilling each element address into the frame.
#[test]
fn issue916_const_offset_array_accesses_use_base_displacement() {
    let src = r#"
static mut RV_H: [i32; 128] = [0i32; 128];

pub fn init_rv_h() {
    for i in 0u32..128u32 {
        RV_H[i] = (i as i32) +% 1i32;
    }
}

pub fn rv_mix() {
    for k in 0u32..16u32 {
        let h0: i32 = RV_H[k];
        let h1: i32 = RV_H[k +% 16u32];
        let h2: i32 = RV_H[k +% 32u32];
        let h3: i32 = RV_H[k +% 48u32];
        let h4: i32 = RV_H[k +% 64u32];
        let h5: i32 = RV_H[k +% 80u32];
        let h6: i32 = RV_H[k +% 96u32];
        let h7: i32 = RV_H[k +% 112u32];
        let s0: i32 = h0 +% h1;
        let d0: i32 = h0 -% h1;
        let s1: i32 = h2 +% h3;
        let d1: i32 = h2 -% h3;
        let s2: i32 = h4 +% h5;
        let d2: i32 = h4 -% h5;
        let s3: i32 = h6 +% h7;
        let d3: i32 = h6 -% h7;
        RV_H[k] = s0 +% s1;
        RV_H[k +% 16u32] = d0 +% d1;
        RV_H[k +% 32u32] = s0 -% s1;
        RV_H[k +% 48u32] = d0 -% d1;
        RV_H[k +% 64u32] = s2 +% s3;
        RV_H[k +% 80u32] = d2 +% d3;
        RV_H[k +% 96u32] = s2 -% s3;
        RV_H[k +% 112u32] = d2 -% d3;
    }
}

pub fn get_rv_h(i: u32) -> i32 {
    RV_H[i]
}
"#;
    let out = compile(src, StateModel::Context, true);
    let asm = &out.asm_listing;
    let pat = asm
        .find("_rv_mix:\n")
        .unwrap_or_else(|| panic!("missing internal rv_mix:\n{asm}"));
    let body = asm[pat..].split("\n\t.size\t").next().unwrap();
    let loop_body = body.split(".L_f1_bb2:\n").nth(1).unwrap_or(body);
    // Must use base+displacement `[rB+128]`..`[rB+448]` with zero `<< 2` or `[r15+` spills in the loop.
    assert!(
        !loop_body.contains("<< 2"),
        "#916: rv_mix loop must not recompute `<< 2` per element:\n{loop_body}"
    );
    assert!(
        !loop_body.contains("[r15+"),
        "#916: rv_mix loop must not spill element addresses into [r15+...]:\n{loop_body}"
    );
    assert!(
        loop_body.contains("+128]")
            && loop_body.contains("+192]")
            && loop_body.contains("+256]")
            && loop_body.contains("+448]"),
        "#916: rv_mix loop should use immediate displacements (+128, +192, +256, +448):\n{loop_body}"
    );

    let mut vm = Pi32v2Vm::load(asm);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    vm.call("aun_state_init", &[ctx]);
    vm.call("init_rv_h", &[ctx]);
    vm.call("rv_mix", &[ctx]);
    for k in 0u32..16u32 {
        let h0 = (k as i32) + 1;
        let h1 = (k as i32) + 17;
        let h2 = (k as i32) + 33;
        let h3 = (k as i32) + 49;
        let h4 = (k as i32) + 65;
        let h5 = (k as i32) + 81;
        let h6 = (k as i32) + 97;
        let h7 = (k as i32) + 113;
        assert_eq!(vm.call("get_rv_h", &[ctx, k]) as i32, (h0 + h1) + (h2 + h3));
        assert_eq!(
            vm.call("get_rv_h", &[ctx, k + 16]) as i32,
            (h0 - h1) + (h2 - h3)
        );
        assert_eq!(
            vm.call("get_rv_h", &[ctx, k + 32]) as i32,
            (h0 + h1) - (h2 + h3)
        );
        assert_eq!(
            vm.call("get_rv_h", &[ctx, k + 48]) as i32,
            (h0 - h1) - (h2 - h3)
        );
        assert_eq!(
            vm.call("get_rv_h", &[ctx, k + 64]) as i32,
            (h4 + h5) + (h6 + h7)
        );
        assert_eq!(
            vm.call("get_rv_h", &[ctx, k + 80]) as i32,
            (h4 - h5) + (h6 - h7)
        );
        assert_eq!(
            vm.call("get_rv_h", &[ctx, k + 96]) as i32,
            (h4 + h5) - (h6 + h7)
        );
        assert_eq!(
            vm.call("get_rv_h", &[ctx, k + 112]) as i32,
            (h4 - h5) - (h6 - h7)
        );
    }
}

/// Regression test for #920: multiple selects sharing one comparison condition in the same block
/// must not materialize a bool (0/1) and retest it, and adjacent identical predicated blocks
/// merge into one predicated group.
#[test]
fn issue920_shared_cond_selects_no_bool_materialization() {
    let src = r#"
pub fn norm_step(a: u32, b: u32, shift: u32) -> u32 {
    let mut x: u32 = a;
    let mut s: u32 = shift;
    if x < b {
        x = x << 8u32;
        s = s +% 8u32;
    }
    x ^ s
}
"#;
    let out = compile(src, StateModel::Context, true);
    let asm = &out.asm_listing;
    let pat = asm
        .find("_norm_step:\n")
        .unwrap_or_else(|| panic!("missing internal norm_step:\n{asm}"));
    let body = asm[pat..].split("\n\t.size\t").next().unwrap();
    // Must not materialize `rX = 0; if (...) { rX = 1 }` and retest `if (rX == 0)` / `if (rX != 0)`.
    assert!(
        !body.contains("== 0)") && !body.contains("!= 0)"),
        "#920: norm_step must not materialize and retest a bool for shared-cond selects:\n{body}"
    );

    let mut vm = Pi32v2Vm::load(asm);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    vm.call("aun_state_init", &[ctx]);
    assert_eq!(vm.call("norm_step", &[ctx, 3, 10, 4]), (3u32 << 8) ^ 12u32);
    assert_eq!(vm.call("norm_step", &[ctx, 20, 10, 4]), 20u32 ^ 4u32);
}

/// Regression test for #924: after folding struct-field + constant-index array accesses in an
/// unrolled loop to base+displacement (`b[rBase+off]`), no dead `rX = rY + imm` address
/// computations may remain in the block.
#[test]
fn issue924_unrolled_struct_array_loop_no_dead_addr_computations() {
    let src = r#"
struct EvState {
    a0: [u8; 16],
    a1: [u8; 16],
    b0: [u8; 16],
    b1: [u8; 16],
    z0: [u8; 16],
}

static mut EV: EvState = EvState {
    a0: [0u8; 16],
    a1: [0u8; 16],
    b0: [0u8; 16],
    b1: [0u8; 16],
    z0: [0u8; 16],
};

pub fn ev_begin_block() {
    for i in 0u32..4u32 {
        EV.b0[i] = EV.a0[i];
        EV.b1[i] = EV.a1[i];
        EV.z0[i] = 0u8;
    }
}

pub fn set_a(i: u32, v0: u8, v1: u8) {
    EV.a0[i] = v0;
    EV.a1[i] = v1;
    EV.z0[i] = 99u8;
}

pub fn check_sum() -> u32 {
    let mut s: u32 = 0u32;
    for i in 0u32..4u32 {
        s = s +% (EV.b0[i] as u32) +% (EV.b1[i] as u32) +% (EV.z0[i] as u32);
    }
    s
}
"#;
    let out = compile(src, StateModel::Context, true);
    let asm = &out.asm_listing;
    let pat = asm
        .find("_ev_begin_block:\n")
        .unwrap_or_else(|| panic!("missing _ev_begin_block:\n{asm}"));
    let body = asm[pat..].split("\n\t.size\t").next().unwrap();

    // Verify no dead `rX = rY + imm` overwritten before being read in `_ev_begin_block`.
    let lines: Vec<&str> = body.lines().map(str::trim).collect();
    for (i, line) in lines.iter().enumerate() {
        let Some((lhs, rhs)) = line.split_once(" = ") else {
            continue;
        };
        let Some((base, imm)) = rhs.split_once(" + ") else {
            continue;
        };
        if !lhs.starts_with('r') || !base.starts_with('r') || imm.parse::<i64>().is_err() {
            continue;
        }
        // Check if `lhs` is read before being overwritten or block end.
        let mut read = false;
        let mut overwritten = false;
        for &next in &lines[i + 1..] {
            if next.ends_with(':')
                || next.starts_with("goto ")
                || next.starts_with("call ")
                || next == "rts"
            {
                break;
            }
            if let Some((nl, nr)) = next.split_once(" = ") {
                if nr.contains(lhs) || (nl != lhs && nl.contains(lhs)) {
                    read = true;
                    break;
                }
                if nl == lhs {
                    overwritten = true;
                    break;
                }
            } else if next.contains(lhs) {
                read = true;
                break;
            }
        }
        assert!(
            read || !overwritten,
            "#924: dead address computation `{line}` left behind in _ev_begin_block:\n{body}"
        );
    }

    let mut vm = Pi32v2Vm::load(asm);
    let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
    vm.call("aun_state_init", &[ctx]);
    for i in 0..4u32 {
        vm.call("set_a", &[ctx, i, 10 + i, 20 + i]);
    }
    vm.call("ev_begin_block", &[ctx]);
    assert_eq!(
        vm.call("check_sum", &[ctx]),
        (10 + 11 + 12 + 13) + (20 + 21 + 22 + 23)
    );
}

#[test]
fn issue918_do_not_duplicate_calls_across_invariant_branches() {
    let src = r#"
        static mut A: [u32;32] = [0u32;32];
        #[inline(never)]
        pub fn step(x:u32,a:u32,b:u32,c:u32,d:u32)->u32 { (x *% a) ^ b ^ c ^ d }
        #[hot]
        pub fn render(flag:bool, seed:u32) -> u32 {
            let mut s = seed;
            for i in 0u32..32u32 {
                s = step(s, i, seed, s, i);
                if flag { A[i] = s; } else { A[i] = s +% 1u32; }
            }
            s
        }
    "#;
    let out = compile(src, StateModel::Context, true);
    let asm = out
        .asm_listing
        .split("__aun_fn_1_render:\n")
        .nth(1)
        .unwrap();
    assert_eq!(
        asm.lines()
            .filter(|l| l.trim().starts_with("call ") && l.contains("step"))
            .count(),
        1,
        "{asm}"
    );
}

#[test]
fn issue1042_element_address_keeps_the_index_for_every_element_size() {
    for size in [12u32, 16, 32, 64, 128, 256] {
        let pad = size - 8;
        let src = format!(
            r#"
struct Item {{ active: u32, pos: u32, pad: [u8; {pad}] }}
static mut ITEMS: [Item; 4];
#[inline(never)]
pub fn fill(v: u32, active: u32, pos: u32) {{
    ITEMS[v].active = active;
    ITEMS[v].pos = pos;
}}
#[inline(never)]
pub fn stop(sel: &const [u8; 4], i: u32) {{ ITEMS[sel[i]].active = 0u32; }}
#[inline(never)]
pub fn stop_and_read(sel: &const [u8; 4], i: u32) -> u32 {{
    let v: u8 = sel[i];
    ITEMS[v].active = 0u32;
    ITEMS[v].pos +% (v as u32)
}}
pub fn active(v: u32) -> u32 {{ ITEMS[v].active }}
"#
        );
        let out = compile(&src, StateModel::Context, true);
        let mut vm = Pi32v2Vm::load(&out.asm_listing);
        let ctx = vm.alloc_host_buf(&vec![0; out.state_size_bytes as usize]);
        let sel = vm.alloc_host_buf(&[2, 0, 3, 1]);
        for (i, v) in [2u32, 0, 3, 1].into_iter().enumerate() {
            for entry in ["stop", "stop_and_read"] {
                for k in 0..4 {
                    vm.call("fill", &[ctx, k, 1, 100 + k]);
                }
                let ret = vm.call(entry, &[ctx, sel, i as u32]);
                if entry == "stop_and_read" {
                    assert_eq!(ret, 100 + 2 * v, "size={size}, v={v}");
                }
                for k in 0..4 {
                    let active = vm.call("active", &[ctx, k]);
                    assert_eq!(
                        active,
                        u32::from(k != v),
                        "{entry}: size={size}, v={v}, k={k}\n{}",
                        out.asm_listing
                    );
                }
            }
        }
    }
}
