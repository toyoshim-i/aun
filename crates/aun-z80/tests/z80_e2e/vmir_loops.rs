//! Pointers that run on through nested loops, and copies, sums and flags that VMIR reuses.

use super::vmir_complete::compile_both_modes;
use super::*;

fn run_main_u16(out: &aun_z80::LinkOutput) -> u16 {
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 500_000);
    }
    let entry = out.symbols.get("main").copied().expect("main symbol");
    cpu.call(&mut hal, entry, 0, 4_000_000);
    cpu.hl()
}

#[track_caller]
fn assert_runs(src: &str, expected: u16) {
    let (def, no_shadow) = compile_both_modes(src, CompileOptions::release());
    for out in [&def, &no_shadow] {
        assert_eq!(run_main_u16(out), expected, "{}", out.asm_listing);
    }
}

/// An index that runs on through a nested loop may become a pointer that does, but only when it
/// cannot wrap around on the way.
#[test]
fn running_index_of_nested_loops_keeps_its_value() {
    let src = r#"
        static mut SRC: [u8; 176] = [0u8; 176];
        static mut RING: [u8; 256] = [0u8; 256];
        static mut OUT: [u8; 132] = [0u8; 132];
        static mut HASH: u16 = 1u16;

        #[inline(never)]
        fn mix(v: u8) { HASH = HASH *% 5u16 +% (v as u16); }

        #[inline(never)]
        fn unpack(line: &[u8; 176], out: &mut [u8; 132], cols: u8) {
            let mut k: u8 = 0u8;
            for c in 0u8..cols {
                let mut b: u8 = 0u8;
                let mut r: u8 = 0u8;
                let mut g: u8 = 0u8;
                for _q in 0u8..4u8 {
                    let t: u8 = line[k];
                    b = (b << 2u8) | (t >> 4u8);
                    r = (r << 2u8) | ((t >> 2u8) & 3u8);
                    g = (g << 2u8) | (t & 3u8);
                    k = k +% 1u8;
                }
                out[c] = b;
                out[c +% 44u8] = r;
                out[c +% 88u8] = g;
            }
        }

        #[inline(never)]
        fn ring_sum(ring: &[u8; 256], rounds: u8, from: u8) -> u8 {
            let mut k: u8 = from;
            let mut sum: u8 = 0u8;
            for _r in 0u8..rounds {
                for _i in 0u8..7u8 {
                    sum = (sum << 1u8) +% ring[k];
                    k = k +% 1u8;
                }
                sum = sum ^ 0x5Au8;
            }
            sum
        }

        #[inline(never)]
        fn triangle(ring: &[u8; 256], n: u8) -> u8 {
            let mut k: u8 = 0u8;
            let mut sum: u8 = 0u8;
            for r in 0u8..n {
                for _i in 0u8..r { sum = sum *% 3u8 +% ring[k]; k = k +% 1u8; }
                sum = sum +% k;
            }
            sum
        }

        pub fn main() -> u16 {
            for i in 0u8..176u8 { SRC[i] = i *% 29u8 +% 7u8; }
            let mut i: u8 = 0u8;
            loop {
                RING[i] = i *% 13u8 ^ 0x21u8;
                i = i +% 1u8;
                if i == 0u8 { break; }
            }
            unpack(&SRC, &mut OUT, 44u8);
            for j in 0u8..132u8 { mix(OUT[j]); }
            unpack(&SRC, &mut OUT, 3u8);
            unpack(&SRC, &mut OUT, 0u8);
            for j in 0u8..132u8 { mix(OUT[j]); }
            mix(ring_sum(&RING, 50u8, 0u8));
            mix(ring_sum(&RING, 3u8, 250u8));
            mix(triangle(&RING, 9u8));
            HASH
        }
    "#;
    let mut hash = 1u16;
    let mut mix = |v: u8| hash = hash.wrapping_mul(5).wrapping_add(v.into());
    let line: Vec<u8> = (0..176u8)
        .map(|i| i.wrapping_mul(29).wrapping_add(7))
        .collect();
    let ring: Vec<u8> = (0..=255u8).map(|i| i.wrapping_mul(13) ^ 0x21).collect();
    let mut out = [0u8; 132];
    for c in 0..44 {
        let t = &line[4 * c..4 * c + 4];
        out[c] = t.iter().fold(0, |b, t| (b << 2) | (t >> 4));
        out[c + 44] = t.iter().fold(0, |r, t| (r << 2) | ((t >> 2) & 3));
        out[c + 88] = t.iter().fold(0, |g, t| (g << 2) | (t & 3));
    }
    for _ in 0..2 {
        out.iter().for_each(|&v| mix(v));
    }
    for (rounds, from) in [(50, 0u8), (3, 250)] {
        let (mut k, mut sum) = (from, 0u8);
        for _ in 0..rounds {
            for _ in 0..7 {
                sum = (sum << 1).wrapping_add(ring[k as usize]);
                k = k.wrapping_add(1);
            }
            sum ^= 0x5A;
        }
        mix(sum);
    }
    let (mut k, mut sum) = (0u8, 0u8);
    for r in 0..9 {
        for _ in 0..r {
            sum = sum.wrapping_mul(3).wrapping_add(ring[k as usize]);
            k += 1;
        }
        sum = sum.wrapping_add(k);
    }
    mix(sum);
    assert_runs(src, hash);
}

/// Block copies with skips, loads repeated around stores, flags passed as `bool`, and sums that
/// differ by little.
#[test]
fn reused_loads_sums_and_flags_keep_their_meaning() {
    let src = r#"
        static mut BUF: [u8; 200] = [0u8; 200];
        static mut DST: [u8; 200] = [0u8; 200];
        static mut POS: u16 = 0u16;
        static mut CELLS: [u8; 24] = [0u8; 24];
        static mut HITS: u8 = 0u8;
        static mut HASH: u16 = 1u16;

        #[inline(never)]
        fn mix(v: u8) { HASH = HASH *% 5u16 +% (v as u16); }

        #[inline(never)]
        fn copy_rect(src: &[u8; 200], dst: &mut [u8; 200], w: u8, h: u8) {
            let mut s: u16 = 0u16;
            let mut d: u16 = 100u16;
            for _y in 0u8..h {
                for x in 0u8..w { dst[d +% (x as u16)] = src[s +% (x as u16)] ^ h; }
                s = s +% 10u16;
                d = d +% 10u16;
            }
        }

        #[inline(never)]
        fn tally(hit: bool, other: bool) {
            if hit { HITS = HITS +% 1u8; }
            if !other { HITS = HITS +% 16u8; }
        }

        #[inline(never)]
        fn cells(n: u8) {
            let mut at: u8 = 0u8;
            for i in 0u8..n {
                let p: u8 = at;
                if CELLS[p] == 0u8 {
                    CELLS[p] = i +% 1u8;
                    CELLS[p +% 3u8] = CELLS[p +% 1u8] +% i;
                } else {
                    CELLS[p +% 1u8] = CELLS[p] +% CELLS[p +% 2u8];
                }
                CELLS[p +% 2u8] = CELLS[p +% 1u8] ^ CELLS[p];
                at = at +% 4u8;
            }
        }

        #[inline(never)]
        fn step(x: u8) -> u8 {
            let lo: u8 = x & 1u8;
            let half: u8 = x >> 1u8;
            let old: u16 = POS;
            POS = POS +% 3u16;
            let near: u16 = old +% 5u16;
            if lo != 0u8 { half +% (near as u8) } else { half ^ ((POS >> 8u16) as u8) }
        }

        pub fn main() -> u16 {
            for i in 0u8..200u8 { BUF[i] = i *% 7u8 +% 1u8; }
            POS = 250u16;
            copy_rect(&BUF, &mut DST, 6u8, 4u8);
            copy_rect(&BUF, &mut DST, 0u8, 2u8);
            for i in 0u8..200u8 { mix(DST[i]); }
            for i in 0u8..9u8 {
                tally(i != 2u8, (i & 3u8) != 0u8);
                tally(i == 4u8, i > 5u8);
                mix(step(i *% 31u8));
            }
            mix(HITS);
            cells(6u8);
            cells(5u8);
            for i in 0u8..24u8 { mix(CELLS[i]); }
            HASH
        }
    "#;
    let mut hash = 1u16;
    let mut mix = |v: u8| hash = hash.wrapping_mul(5).wrapping_add(v.into());
    let buf: Vec<u8> = (0..200u8)
        .map(|i| i.wrapping_mul(7).wrapping_add(1))
        .collect();
    let mut dst = [0u8; 200];
    for y in 0..4 {
        for x in 0..6 {
            dst[100 + 10 * y + x] = buf[10 * y + x] ^ 4;
        }
    }
    dst.iter().for_each(|&v| mix(v));
    let (mut pos, mut hits) = (250u16, 0u8);
    for i in 0..9u8 {
        for (hit, other) in [(i != 2, i & 3 != 0), (i == 4, i > 5)] {
            hits = hits.wrapping_add(u8::from(hit) + if other { 0 } else { 16 });
        }
        let x = i.wrapping_mul(31);
        let near = pos.wrapping_add(5) as u8;
        pos += 3;
        mix(if x & 1 != 0 {
            (x >> 1).wrapping_add(near)
        } else {
            (x >> 1) ^ (pos >> 8) as u8
        });
    }
    mix(hits);
    let mut cells = [0u8; 24];
    for n in [6, 5] {
        for i in 0..n {
            let c = &mut cells[4 * i..4 * i + 4];
            if c[0] == 0 {
                c[0] = i as u8 + 1;
                c[3] = c[1].wrapping_add(i as u8);
            } else {
                c[1] = c[0].wrapping_add(c[2]);
            }
            c[2] = c[1] ^ c[0];
        }
    }
    cells.iter().for_each(|&v| mix(v));
    assert_runs(src, hash);
}

/// More field pointers than index registers, values that outlive several calls, arguments that
/// swap registers and a pair built from halves that are read again.
#[test]
fn competing_pointers_and_parked_values_keep_their_meaning() {
    let src = r#"
        struct Cell { alive: u8, x: u16, y: u16, vx: u16, vy: u16, px: u8, py: u8, age: u16, kind: u8 }
        struct Tag { level: u8, rate: u8, seen: u8 }
        static mut CELLS: [Cell; 3] = [Cell { alive: 0u8, x: 0u16, y: 0u16, vx: 0u16, vy: 0u16, px: 0u8, py: 0u8, age: 0u16, kind: 0u8 }; 3];
        static mut TAGS: [Tag; 3] = [Tag { level: 0u8, rate: 0u8, seen: 0u8 }; 3];
        static mut MODES: [u8; 6] = [1u8, 2u8, 0u8, 0u8, 0u8, 0u8];
        static mut SEED: u16 = 0x1234u16;
        static mut HASH: u16 = 1u16;
        const RX: [u16; 9] = [3u16, 50u16, 700u16, 80u16, 9u16, 1000u16, 11u16, 420u16, 7u16];
        const RY: [u16; 9] = [90u16, 5u16, 60u16, 7000u16, 8u16, 33u16, 210u16, 4u16, 77u16];

        #[inline(never)]
        fn mix(v: u8) { HASH = HASH *% 5u16 +% (v as u16); }

        #[inline(never)]
        fn scale(a: u16, b: u16) -> u16 { a *% b +% 1u16 }

        #[inline(never)]
        fn hit(k: u8, by: u8) { MODES[3u8 + (k & 1u8)] = MODES[3u8 + (k & 1u8)] +% by; }

        #[inline(never)]
        fn step_all() {
            for i in 0u8..3u8 {
                let mode: u8 = MODES[i];
                if mode == 0u8 { continue; }
                if CELLS[i].alive == 0u8 { MODES[i] = 0u8; continue; }
                let add: u8 = if mode == 2u8 { 4u8 } else { 0u8 };
                let level: u8 = TAGS[i].level +% TAGS[i].rate;
                if level >= 0x70u8 {
                    CELLS[i].kind = 0u8;
                    CELLS[i].vx = if mode == 1u8 { 0x00D3u16 } else { 0xFF2Du16 };
                    CELLS[i].vy = 0x34u16;
                    hit(i, 14u8);
                    MODES[i] = 0u8;
                } else {
                    TAGS[i].level = level;
                    let at: u8 = ((level >> 4u8) & 3u8) + add;
                    let part: u16 = (level & 0x0Fu8) as u16;
                    CELLS[i].x = RX[at] +% scale(RX[at + 1u8] -% RX[at], part);
                    CELLS[i].y = RY[at] +% scale(RY[at + 1u8] -% RY[at], part);
                    TAGS[i].seen = TAGS[i].seen | at;
                }
                CELLS[i].px = (scale(CELLS[i].x, 3u16) >> 8u16) as u8;
                CELLS[i].py = (scale(CELLS[i].y, 5u16) >> 4u16) as u8;
                CELLS[i].age = CELLS[i].age +% 1u16;
            }
        }

        #[inline(never)]
        fn kick(a: u16, b: u16, strong: bool) {
            mix(scale(b, a) as u8);
            hit(1u8, 3u8);
            hit(0u8, 5u8);
            mix(7u8);
            if strong { hit(1u8, 9u8); }
        }

        #[inline(never)]
        fn next() -> u16 {
            SEED = SEED ^ (SEED << 7u16);
            SEED = SEED ^ (SEED >> 9u16);
            SEED = SEED ^ (SEED << 8u16);
            SEED
        }

        #[inline(never)]
        fn twice(tag: u8, by: u8) { hit(tag, by); hit(tag +% 1u8, by); mix(tag ^ by); }

        pub fn main() -> u16 {
            for i in 0u8..3u8 {
                CELLS[i].alive = 1u8 - (i >> 1u8);
                CELLS[i].kind = 9u8;
                TAGS[i].level = i *% 5u8;
                TAGS[i].rate = 11u8 +% i;
            }
            MODES[2u8] = 1u8;
            for _r in 0u8..13u8 {
                step_all();
                for i in 0u8..3u8 {
                    mix(CELLS[i].px); mix(CELLS[i].py); mix(CELLS[i].age as u8);
                    mix((CELLS[i].vx >> 4u16) as u8); mix(CELLS[i].vy as u8); mix(CELLS[i].kind);
                    mix(TAGS[i].level); mix(TAGS[i].seen); mix(MODES[i]);
                }
            }
            kick(300u16, 7u16, true);
            kick(5u16, 901u16, false);
            twice(6u8, 77u8);
            for _r in 0u8..5u8 { let n: u16 = next(); mix(n as u8); mix((n >> 8u16) as u8); }
            mix(MODES[3u8]); mix(MODES[4u8]);
            HASH
        }
    "#;
    const RX: [u16; 9] = [3, 50, 700, 80, 9, 1000, 11, 420, 7];
    const RY: [u16; 9] = [90, 5, 60, 7000, 8, 33, 210, 4, 77];
    #[derive(Default, Clone, Copy)]
    struct Cell {
        on: bool,
        x: u16,
        y: u16,
        vx: u16,
        vy: u16,
        px: u8,
        py: u8,
        age: u16,
        kind: u8,
        level: u8,
        rate: u8,
        seen: u8,
        mode: u8,
    }
    let scale = |a: u16, b: u16| a.wrapping_mul(b).wrapping_add(1);
    let mut hash = 1u16;
    let mut mix = |v: u8| hash = hash.wrapping_mul(5).wrapping_add(v.into());
    let mut hits = [0u8; 2];
    let hit = |hits: &mut [u8; 2], k: u8, by: u8| {
        let h = &mut hits[usize::from(k & 1)];
        *h = h.wrapping_add(by);
    };
    let mut cells: [Cell; 3] = std::array::from_fn(|i| Cell {
        on: i < 2,
        kind: 9,
        level: i as u8 * 5,
        rate: 11 + i as u8,
        mode: [1, 2, 1][i],
        ..Cell::default()
    });
    for _ in 0..13 {
        for (i, c) in cells.iter_mut().enumerate() {
            let mode = c.mode;
            if mode == 0 {
                continue;
            }
            if !c.on {
                c.mode = 0;
                continue;
            }
            let level = c.level.wrapping_add(c.rate);
            if level >= 0x70 {
                c.kind = 0;
                c.vx = if mode == 1 { 0x00D3 } else { 0xFF2D };
                c.vy = 0x34;
                hit(&mut hits, i as u8, 14);
                c.mode = 0;
            } else {
                c.level = level;
                let at = usize::from((level >> 4) & 3) + if mode == 2 { 4 } else { 0 };
                let part = u16::from(level & 15);
                let lerp =
                    |r: &[u16; 9]| r[at].wrapping_add(scale(r[at + 1].wrapping_sub(r[at]), part));
                (c.x, c.y) = (lerp(&RX), lerp(&RY));
                c.seen |= at as u8;
            }
            c.px = (scale(c.x, 3) >> 8) as u8;
            c.py = (scale(c.y, 5) >> 4) as u8;
            c.age += 1;
        }
        for c in &cells {
            for v in [
                c.px,
                c.py,
                c.age as u8,
                (c.vx >> 4) as u8,
                c.vy as u8,
                c.kind,
                c.level,
                c.seen,
                c.mode,
            ] {
                mix(v);
            }
        }
    }
    for (a, b, strong) in [(300, 7, true), (5, 901, false)] {
        mix(scale(b, a) as u8);
        hit(&mut hits, 1, 3);
        hit(&mut hits, 0, 5);
        mix(7);
        if strong {
            hit(&mut hits, 1, 9);
        }
    }
    hit(&mut hits, 6, 77);
    hit(&mut hits, 7, 77);
    mix(6 ^ 77);
    let mut seed = 0x1234u16;
    for _ in 0..5 {
        seed ^= seed << 7;
        seed ^= seed >> 9;
        seed ^= seed << 8;
        mix(seed as u8);
        mix((seed >> 8) as u8);
    }
    hits.iter().for_each(|&h| mix(h));
    assert_runs(src, hash);
}

/// The step of a column sits in a register of the other bank or in memory until the loop starts,
/// and every pass only adds it to a cursor that stays in `HL`.
#[test]
fn a_column_loop_fetches_its_step_once() {
    let src = r#"
static MASKS: [u8; 8] = [128u8, 64u8, 32u8, 16u8, 8u8, 4u8, 2u8, 1u8];

#[inline(never)]
fn slope(off: u16, mask: u8, dx: u8, dy: u8, step: u16) {
    unsafe { mem_write_u8(off, (mask +% dx) +% (dy +% (step as| u8))); }
}

#[inline(never)]
fn line(x0_in: u8, y0_in: u8, x1_in: u8, y1_in: u8, style: u8) {
    let mut x0: u8 = x0_in;
    let mut y0: u8 = y0_in;
    let mut x1: u8 = x1_in;
    let mut y1: u8 = y1_in;
    if x1 < x0 {
        let tx: u8 = x0;
        x0 = x1;
        x1 = tx;
        let ty: u8 = y0;
        y0 = y1;
        y1 = ty;
    }
    let dx: u8 = x1 -% x0;
    let off0: u16 = (0xD000u16 +% ((y0 as u16) << 5u16)) +% ((x0 >> 3u8) as u16);
    let step: u16 = if y1 >= y0 { 32u16 } else { 0xFFE0u16 };
    let dy: u8 = if y1 >= y0 { y1 -% y0 } else { y0 -% y1 };
    let mask: u8 = MASKS[x0 & 7u8];
    if dx == 0u8 {
        let mut off: u16 = off0;
        let mut cnt: u8 = dy +% 1u8;
        if (style & 0x80u8) == 0u8 {
            for _i in 0u8..cnt {
                unsafe { mem_write_u8(off, mask); }
                off = off +% step;
            }
        } else {
            let phase: u8 = if (style & 0x40u8) != 0u8 { 4u8 } else { 0u8 };
            while cnt != 0u8 {
                if (cnt & 4u8) == phase {
                    unsafe { mem_write_u8(off, mask); }
                }
                off = off +% step;
                cnt = cnt -% 1u8;
            }
        }
        return;
    }
    if (style & 0x80u8) == 0u8 {
        slope(off0, mask, dx, dy, step);
    } else {
        slope(off0, mask, dy, dx, step);
    }
}

pub fn main() {
    line(9u8, 2u8, 9u8, 20u8, 0u8);
    line(18u8, 30u8, 18u8, 5u8, 0x80u8);
    line(27u8, 3u8, 27u8, 33u8, 0xC0u8);
    line(200u8, 40u8, 100u8, 50u8, 0u8);
}
"#;
    // The same picture, drawn here.
    let mut buf = [0u8; 2048];
    for y in 2..=20 {
        buf[y * 32 + 1] = 0x40;
    }
    for i in 0..26usize {
        if (26 - i) & 4 == 0 {
            buf[(30 - i) * 32 + 2] = 0x20;
        }
    }
    for i in 0..31usize {
        if (31 - i) & 4 != 0 {
            buf[(3 + i) * 32 + 3] = 0x10;
        }
    }
    buf[50 * 32 + 12] = 8u8.wrapping_add(100).wrapping_add(10).wrapping_add(0xFF);

    let prog = aun_front::compile_str(0, src).expect("front");
    for no_shadow_regs in [false, true] {
        let opts = CompileOptions {
            vmir_only: true,
            no_shadow_regs,
            ..CompileOptions::release()
        };
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
        let asm = &out.asm_listing;
        let body = &asm[asm.find("\nline:").expect("line")..];
        let body = &body[..body.find("\nmain:").unwrap_or(body.len())];
        let end = body.find("djnz ").expect("countdown");
        let label = body[end + 5..].lines().next().unwrap().trim();
        let start = body.find(&format!("\n{label}:")).expect("loop head");
        let solid = &body[start..end];
        assert!(
            solid.contains("add hl, ") && !solid.contains("push") && !solid.contains("(__aun_ram"),
            "no_shadow_regs={no_shadow_regs}:\n{solid}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 5_000_000);
        for (i, &b) in buf.iter().enumerate() {
            let (x, y) = (i % 32, i / 32);
            assert_eq!(
                cpu.ram[0xD000 + i],
                b,
                "x={x} y={y} no_shadow_regs={no_shadow_regs}"
            );
        }
    }
}
