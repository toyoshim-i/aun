mod support;

use aun_pi32v2::{CompileOptions, StateModel, compile_pi32v2};
use support::pi32v2_vm::Pi32v2Vm;

const SRC: &str = r#"
target t : pi32v2(r3) {
    space XipFlash : code @ 0x0200_0000..0x0210_0000;
    space AppRam : sram_code @ 0x01C0_0000..0x01C0_8000;
}

type Q16 = fixed<i32, 16>;

static mut PCM: [u8; 277152];
static mut VOICE_OSC: [i16; 32];
static mut R_OUT: u32;
static mut LO_OUT: u32;
static mut PAD_OUT: u32;

fn sat16(x: i32) -> i16 {
    x as| i16
}

pub fn mul_shr16_i32(a: i32, b: i32) -> i32 {
    let fa: Q16 = Q16::from_raw(a);
    let fb: Q16 = Q16::from_raw(b);
    (fa * fb).raw()
}

#[hot]
fn load_pcm_i16(byte_off: u32) -> i32 {
    (((PCM[byte_off] as u16) | ((PCM[byte_off +% 1u32] as u16) << 8u16)) as i16) as i32
}

pub fn init_pcm() {
    let mut s: u32 = 0x1234_5678u32;
    for i in 0u32..1024u32 {
        s = s *% 1664525u32 +% 1013904223u32;
        PCM[i] = (s >> 16u32) as u8;
    }
}

#[hot]
#[inline(always)]
fn loop_tap(ls: i32, l: i32, k: i32, is_pp: bool, is_16: bool) -> i32 {
    let off: i32 = if is_pp && k >= l { (l *% 2i32) -% 1i32 -% k } else { k };
    let idx: u32 = (ls +% off) as u32;
    if is_16 { load_pcm_i16(idx << 1u32) } else { ((PCM[idx] as i8) as i32) << 8i32 }
}

#[hot]
#[inline(never)]
fn osc_run_wrap(
    n0: u32,
    stop_clear: bool,
    r_in: u32,
    pos_lo_in: u32,
    step: u32,
    inc_lo: u32,
    ls: i32,
    l: i32,
    p: u32,
    is_pp: bool,
    is_16: bool,
    r_out: &mut u32,
    pos_lo_out: &mut u32,
) -> u32 {
    let mut r: u32 = r_in;
    let mut pos_lo: u32 = pos_lo_in;
    let pi: i32 = p as i32;
    let mut n: u32 = n0;
    while n < 32u32 {
        let t: i32 = (pos_lo >> 17u32) as i32;
        let ri: i32 = r as i32;
        let ka: i32 = if ri == 0i32 { pi -% 1i32 } else { ri -% 1i32 };
        let kc0: i32 = ri +% 1i32;
        let kc: i32 = if kc0 >= pi { kc0 -% pi } else { kc0 };
        let kd0: i32 = ri +% 2i32;
        let kd: i32 = if kd0 >= pi { kd0 -% pi } else { kd0 };
        let a: i32 = loop_tap(ls, l, ka, is_pp, is_16);
        let b: i32 = loop_tap(ls, l, ri, is_pp, is_16);
        let c: i32 = loop_tap(ls, l, kc, is_pp, is_16);
        let d: i32 = loop_tap(ls, l, kd, is_pp, is_16);

        let c1: i32 = c -% a;
        let c2: i32 = (a *% 2i32) -% (b *% 5i32) +% (c *% 4i32) -% d;
        let c3: i32 = (d -% a) +% ((b -% c) *% 3i32);
        let u0: i32 = mul_shr16_i32(c3 << 1i32, t);
        let u1: i32 = mul_shr16_i32((u0 +% c2) << 1i32, t);
        VOICE_OSC[n] = sat16(b +% mul_shr16_i32(u1 +% c1, t));
        n = n +% 1u32;

        let lo1: u32 = pos_lo +% inc_lo;
        let carry: u32 = if lo1 < pos_lo { 1u32 } else { 0u32 };
        r = r +% step +% carry;
        if r >= p {
            r = r -% p;
        }
        pos_lo = lo1;
        if stop_clear && r >= 1u32 && ((r +% 2u32) as i32) < l {
            break;
        }
    }
    *r_out = r;
    *pos_lo_out = pos_lo;
    n
}

pub fn run(
    n0: u32,
    stop_clear: bool,
    r_in: u32,
    pos_lo_in: u32,
    step: u32,
    inc_lo: u32,
    ls: i32,
    l: i32,
    p: u32,
    is_pp: bool,
    is_16: bool,
) -> u32 {
    let mut buf: [u32; 72] = [0u32; 72];
    for i in 0u32..72u32 {
        buf[i] = r_in +% i;
    }
    let mut r: u32 = 0u32;
    let mut lo: u32 = 0u32;
    let n: u32 = osc_run_wrap(
        n0, stop_clear, r_in, pos_lo_in, step, inc_lo, ls, l, p, is_pp, is_16, &mut r, &mut lo,
    );
    R_OUT = r;
    LO_OUT = lo;
    let mut acc: u32 = 0u32;
    for i in 0u32..72u32 {
        acc = acc +% buf[(i *% 7u32) % 72u32];
    }
    PAD_OUT = acc;
    n
}

pub fn get_sample(i: u32) -> i32 {
    VOICE_OSC[i] as i32
}
pub fn get_r() -> u32 {
    R_OUT
}
pub fn get_lo() -> u32 {
    LO_OUT
}
"#;

fn pcm() -> Vec<u8> {
    let mut v = vec![0u8; 1024];
    let mut s = 0x1234_5678u32;
    for b in &mut v {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *b = (s >> 16) as u8;
    }
    v
}

#[allow(clippy::too_many_arguments)]
fn reference(
    pcm: &[u8],
    n0: u32,
    stop_clear: bool,
    r_in: u32,
    lo_in: u32,
    step: u32,
    inc_lo: u32,
    ls: i32,
    l: i32,
    p: u32,
    is_pp: bool,
    is_16: bool,
) -> (u32, Vec<i32>, u32, u32) {
    let tap = |k: i32| -> i32 {
        let off = if is_pp && k >= l { l * 2 - 1 - k } else { k };
        let idx = (ls + off) as u32;
        if is_16 {
            let o = (idx << 1) as usize;
            i16::from_le_bytes([pcm[o], pcm[o + 1]]) as i32
        } else {
            (pcm[idx as usize] as i8 as i32) << 8
        }
    };
    let m16 = |a: i32, b: i32| ((a as i64 * b as i64) >> 16) as i32;
    let (mut r, mut lo, mut n) = (r_in, lo_in, n0);
    let pi = p as i32;
    let mut out = vec![0i32; 32];
    while n < 32 {
        let t = (lo >> 17) as i32;
        let ri = r as i32;
        let ka = if ri == 0 { pi - 1 } else { ri - 1 };
        let kc = if ri + 1 >= pi { ri + 1 - pi } else { ri + 1 };
        let kd = if ri + 2 >= pi { ri + 2 - pi } else { ri + 2 };
        let (a, b, c, d) = (tap(ka), tap(ri), tap(kc), tap(kd));
        let c1 = c.wrapping_sub(a);
        let c2 = (a * 2)
            .wrapping_sub(b * 5)
            .wrapping_add(c * 4)
            .wrapping_sub(d);
        let c3 = (d - a).wrapping_add((b - c) * 3);
        let u0 = m16(c3 << 1, t);
        let u1 = m16((u0.wrapping_add(c2)) << 1, t);
        out[n as usize] = b
            .wrapping_add(m16(u1.wrapping_add(c1), t))
            .clamp(-32768, 32767);
        n += 1;
        let lo1 = lo.wrapping_add(inc_lo);
        let carry = u32::from(lo1 < lo);
        r = r.wrapping_add(step).wrapping_add(carry);
        if r >= p {
            r -= p;
        }
        lo = lo1;
        if stop_clear && r >= 1 && ((r + 2) as i32) < l {
            break;
        }
    }
    (n, out, r, lo)
}

#[test]
fn issue540_tsc_osc_run_wrap_frame_above_255() {
    let automatic = SRC.replace("#[inline(always)]\nfn loop_tap", "fn loop_tap");
    assert_ne!(automatic, SRC);
    for (mode, src) in [("always", SRC), ("auto", automatic.as_str())] {
        let prog = aun_front::compile_str(0, src).expect("frontend");
        let mut opts = CompileOptions::release();
        opts.state_model = StateModel::Context;
        opts.module_name = "test_mod".to_string();
        let out = compile_pi32v2(&prog, opts).expect("codegen");
        // #928: the five-argument inlined taps must not block
        // specialization for the four (is_pp, is_16) combinations.
        // Several latches can branch to the same loop header.
        let body = out
            .asm_listing
            .split_once("_osc_run_wrap:\n")
            .unwrap()
            .1
            .split("\n\t.size")
            .next()
            .unwrap();
        let headers: std::collections::HashSet<_> = body
            .lines()
            .filter_map(|line| {
                line.split_once(" < 32) goto ")
                    .map(|(_, label)| label.trim())
            })
            .collect();
        assert!(
            headers.len() == 4,
            "expected specialized sample loops: {headers:?}"
        );
        let mut vm = Pi32v2Vm::load(&out.asm_listing);
        let ctx = vm.alloc_host_buf(&vec![0u8; out.state_size_bytes as usize]);
        vm.call("aun_state_init", &[ctx]);
        vm.call("init_pcm", &[ctx]);
        let pcm = pcm();
        let mut fails = 0;
        let mut cat = std::collections::BTreeMap::new();
        for &(is_pp, is_16) in &[(true, true), (true, false), (false, true), (false, false)] {
            for l in [33i32, 40, 50, 60, 64, 70, 100] {
                let p = if is_pp { (l * 2) as u32 } else { l as u32 };
                if p <= 64 {
                    continue;
                }
                for &stop_clear in &[false, true] {
                    for &step in &[1u32, 30] {
                        for &inc_lo in &[0u32, 0x5555_0000] {
                            for &(n0, r_in) in &[(0u32, 0u32), (0, p - 1), (5, p - 2)] {
                                let ls = 20i32;
                                let lo_in = 0x2000_0000u32;
                                let exp = reference(
                                    &pcm,
                                    n0,
                                    stop_clear,
                                    r_in % p,
                                    lo_in,
                                    step % p,
                                    inc_lo,
                                    ls,
                                    l,
                                    p,
                                    is_pp,
                                    is_16,
                                );
                                let args = [
                                    ctx,
                                    n0,
                                    stop_clear as u32,
                                    r_in % p,
                                    lo_in,
                                    step % p,
                                    inc_lo,
                                    ls as u32,
                                    l as u32,
                                    p,
                                    is_pp as u32,
                                    is_16 as u32,
                                ];
                                let n = vm.call("run", &args);
                                let got: Vec<i32> = (0..32)
                                    .map(|i| vm.call("get_sample", &[ctx, i]) as i32)
                                    .collect();
                                let (r, lo) = (vm.call("get_r", &[ctx]), vm.call("get_lo", &[ctx]));
                                let ok = n == exp.0
                                    && r == exp.2
                                    && lo == exp.3
                                    && got[n0 as usize..n as usize]
                                        == exp.1[n0 as usize..exp.0 as usize];
                                if !ok {
                                    fails += 1;
                                    *cat.entry((is_pp, is_16, stop_clear, l)).or_insert(0) += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            fails, 0,
            "{mode}: failures by (is_pp, is_16, stop_clear, l): {cat:?}"
        );
    }
}
