use super::*;

#[test]
fn repeated_pcm_boundary_readers_inline_and_preserve_signed_samples() {
    let src = r#"
static mut START: [i32; 2];
static mut LSTART: [i32; 2];
static mut LEND: [i32; 2];
static mut FLAGS: [u8; 2];
static mut PCM: [u8; 128];
fn rem_euclid(x: i32, y: i32) -> i32 {
    let r: i32 = x % y;
    if r < 0i32 { r +% y } else { r }
}
fn pcm_read(wide: bool, idx: i32) -> i32 {
    if wide {
        let off: u32 = (idx as u32) << 1u32;
        (((PCM[off] as u16) | ((PCM[off +% 1u32] as u16) << 8u16)) as i16) as i32
    } else { ((PCM[idx as u32] as i8) as i32) << 8i32 }
}
#[hot]
fn fetch_sample(v: u8 in 0..=1, j: i32, pos: i32, zero: bool) -> i32 {
    let s: i32 = START[v];
    let ls: i32 = LSTART[v];
    let le: i32 = LEND[v];
    let fl: u8 = FLAGS[v];
    let wide: bool = (fl & 4u8) != 0u8;
    if (fl & 1u8) != 0u8 {
        let l: i32 = le -% ls;
        if pos < ls && j < ls {
            return pcm_read(wide, if j < s { s } else { j });
        }
        if (fl & 2u8) != 0u8 {
            let k: i32 = rem_euclid(j -% ls, l *% 2i32);
            pcm_read(wide, if k < l { ls +% k } else { ls +% (l *% 2i32) -% 1i32 -% k })
        } else { pcm_read(wide, ls +% rem_euclid(j -% ls, l)) }
    } else if zero {
        if j < s { pcm_read(wide, s) }
        else if j >= le { 0i32 }
        else { pcm_read(wide, j) }
    } else { pcm_read(wide, s +% rem_euclid(j -% s, le -% s)) }
}
pub fn setup(v: u8 in 0..=1, fl: u8) {
    START[v] = 2i32; LSTART[v] = 5i32; LEND[v] = 11i32; FLAGS[v] = fl;
}
pub fn set_byte(i: u32, val: u8) { PCM[i] = val; }
#[hot]
pub fn four(v: u8 in 0..=1, j: i32, pos: i32, zero: bool) -> i32 {
    let a: i32 = fetch_sample(v, j -% 1i32, pos, zero);
    let b: i32 = fetch_sample(v, j, pos, zero);
    let c: i32 = fetch_sample(v, j +% 1i32, pos, zero);
    let d: i32 = fetch_sample(v, j +% 2i32, pos, zero);
    a +% b *% 3i32 +% c *% 5i32 +% d *% 7i32
}
"#;
    let out = compile(src, StateModel::Context, true);
    assert_assembles_with_jieli_clang(&out.asm_listing);
    assert!(
        !out.asm_listing
            .lines()
            .any(|l| l.contains("call ") && l.contains("fetch_sample")),
        "{}",
        out.asm_listing
    );
    let mut vm = Pi32v2Vm::load(&out.asm_listing);
    let ctx = vm.alloc_host_buf(&vec![0; out.state_size_bytes as usize]);
    let pcm: Vec<u8> = (0..128).map(|i| (i * 71 + 129) as u8).collect();
    for (i, &byte) in pcm.iter().enumerate() {
        vm.call("set_byte", &[ctx, i as u32, byte as u32]);
    }
    for fl in [0u32, 1, 3, 4, 5, 7] {
        vm.call("setup", &[ctx, 1, fl]);
        for zero in [false, true] {
            for pos in [2, 5, 10, 17] {
                for j in [-2i32, 2, 4, 5, 10, 11, 17] {
                    let fetch = |j: i32| {
                        let idx = if fl & 1 != 0 {
                            if pos < 5 && j < 5 {
                                j.max(2)
                            } else if fl & 2 != 0 {
                                let k = (j - 5).rem_euclid(12);
                                if k < 6 { 5 + k } else { 16 - k }
                            } else {
                                5 + (j - 5).rem_euclid(6)
                            }
                        } else if zero {
                            if j >= 11 {
                                return 0;
                            }
                            j.max(2)
                        } else {
                            2 + (j - 2).rem_euclid(9)
                        } as usize;
                        if fl & 4 != 0 {
                            i16::from_le_bytes([pcm[idx * 2], pcm[idx * 2 + 1]]) as i32
                        } else {
                            (pcm[idx] as i8 as i32) << 8
                        }
                    };
                    let expected =
                        fetch(j - 1) + 3 * fetch(j) + 5 * fetch(j + 1) + 7 * fetch(j + 2);
                    assert_eq!(
                        vm.call("four", &[ctx, 1, j as u32, pos as u32, zero as u32]) as i32,
                        expected,
                        "fl={fl}, j={j}, pos={pos}, zero={zero}"
                    );
                }
            }
        }
    }
}
