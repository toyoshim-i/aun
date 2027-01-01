//! `IX`/`IY` pointers passed to, and preserved across, calls.

use super::*;

#[test]
fn z80_e2e_issue80_inlined_reference_parameters_use_ix() {
    let src = r#"
        struct Ball { active: u8, x: u16, y: u16, vx: u16, vy: u16, tag: u8 }
        static mut BALLS: [Ball; 3];
        static mut OTHER: [Ball; 3];
        fn step(b: &mut Ball) {
            b.vy = b.vy +% 64u16;
            b.y = b.y +% (b.vy >> 2u16);
        }
        fn blend(a: &mut Ball, c: &Ball) {
            a.x = a.x +% c.vx;
            if c.active == 1u8 { a.tag = a.tag +% c.tag; } else { a.vx = a.vx +% 7u16; }
        }
        fn outer(b: &mut Ball) { step(b); b.x = b.x ^ b.y; }
        pub fn step_all() { for i in 0u16..3u16 { step(&mut BALLS[i]); } }
        pub fn main() {
            step_all();
            for i in 0u16..3u16 { blend(&mut BALLS[i], &OTHER[i]); }
            for i in 0u16..3u16 { outer(&mut BALLS[i]); }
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
            let listing = &out.asm_listing;
            let body = &listing[listing.find("step_all:").expect("step_all")..];
            let body = &body[..body.find("\n\n").unwrap_or(body.len())];
            assert!(
                body.contains("(ix + 7)"),
                "inlined `&mut` field access through IX:\n{body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        // Ball is 10 bytes: active, x, y, vx, vy, tag.
        let (balls, other) = (addr("BALLS"), addr("OTHER"));
        let put16 = |cpu: &mut Z80, a: u16, v: u16| {
            cpu.write8(a, v as u8);
            cpu.write8(a + 1, (v >> 8) as u8);
        };
        let mut want = Vec::new();
        for i in 0..3u16 {
            let (x, y, vx, vy, tag) = (100 * i, 900 + i, 5 + i, 0xFF00 + i, 3 + i as u8);
            let (active, ovx, otag) = ((i % 2) as u8, 11 * (i + 1), 40 + i as u8);
            let b = balls + 10 * i;
            put16(&mut cpu, b + 1, x);
            put16(&mut cpu, b + 3, y);
            put16(&mut cpu, b + 5, vx);
            put16(&mut cpu, b + 7, vy);
            cpu.write8(b + 9, tag);
            cpu.write8(other + 10 * i, active);
            put16(&mut cpu, other + 10 * i + 5, ovx);
            cpu.write8(other + 10 * i + 9, otag);

            let mut vy = vy.wrapping_add(64);
            let mut y = y.wrapping_add(vy >> 2);
            let mut x = x.wrapping_add(ovx);
            let (mut tag, mut vx) = (tag, vx);
            if active == 1 {
                tag = tag.wrapping_add(otag);
            } else {
                vx = vx.wrapping_add(7);
            }
            vy = vy.wrapping_add(64);
            y = y.wrapping_add(vy >> 2);
            x ^= y;
            want.push((x, y, vx, vy, tag));
        }
        cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
        let read16 = |a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
        for (i, w) in want.iter().enumerate() {
            let b = balls + 10 * i as u16;
            let got = (
                read16(b + 1),
                read16(b + 3),
                read16(b + 5),
                read16(b + 7),
                cpu.read8(b + 9),
            );
            assert_eq!(got, *w, "[{mode}] ball {i}");
        }
    }
}

#[test]
fn z80_e2e_iy_pointer_survives_32bit_mul_div_helpers() {
    // `SEGS[wi]` lives in `IY` across 32-bit helpers that use `IY` as their frame pointer.
    let src = r#"
        struct Seg { lo: u8, k: i16, m: u32, q: q8_8 }
        const SEGS: [Seg; 4] = [
            Seg { lo: 1u8, k: 3i16, m: 100003u32, q: 2.0q8_8 },
            Seg { lo: 2u8, k: -7i16, m: 7u32, q: -2.0q8_8 },
            Seg { lo: 0u8, k: 300i16, m: 65537u32, q: 0.5q8_8 },
            Seg { lo: 5u8, k: -1i16, m: 3u32, q: 4.0q8_8 },
        ];
        struct Ball { x: i16, y: i16, px: u8, acc: u32, sat: u32, s: u32, f: q8_8 }
        static mut BALLS: [Ball; 2] = [Ball { x: 0i16, y: 0i16, px: 0u8, acc: 0u32, sat: 0u32, s: 0u32, f: 0.0q8_8 }; 2];

        #[inline(never)]
        fn step(bi: u16) {
            let px: u8 = BALLS[bi].px;
            for wi in 0u16..4u16 {
                if px < SEGS[wi].lo { continue; }
                BALLS[bi].x = (((BALLS[bi].y as i32) *% (SEGS[wi].k as i32)) >> 4i32) as i16;
                BALLS[bi].acc = BALLS[bi].acc *% SEGS[wi].m;
                BALLS[bi].sat = BALLS[bi].sat *| SEGS[wi].m;
                let a: u32 = BALLS[bi].acc;
                let d: u32 = SEGS[wi].m +% 3u32;
                BALLS[bi].s = BALLS[bi].s +% (a / d) +% (a % d);
                BALLS[bi].f = BALLS[bi].f / SEGS[wi].q;
            }
        }

        pub fn run(seed: u8) -> u16 {
            BALLS[1u16].x = 0i16;
            BALLS[1u16].y = (seed as i16) -% 50i16;
            BALLS[1u16].px = seed & 7u8;
            BALLS[1u16].acc = (seed as u32) *% 12345u32 +% 1u32;
            BALLS[1u16].sat = (seed as u32) +% 2u32;
            BALLS[1u16].s = 0u32;
            BALLS[1u16].f = 3.0q8_8;
            step(1u16);
            let b: u32 = BALLS[1u16].acc ^ BALLS[1u16].sat ^ BALLS[1u16].s;
            (BALLS[1u16].x as u16) ^ (b as u16) ^ ((b >> 16u32) as u16) ^ (BALLS[1u16].f.raw() as u16)
        }
    "#;
    let segs: [(u8, i16, u32, i32); 4] = [
        (1, 3, 100003, 512),
        (2, -7, 7, -512),
        (0, 300, 65537, 128),
        (5, -1, 3, 1024),
    ];
    let expected = |seed: u8| {
        let px = seed & 7;
        let y = i16::from(seed).wrapping_sub(50);
        let (mut x, mut acc, mut sat, mut s, mut f) = (
            0i16,
            u32::from(seed).wrapping_mul(12345).wrapping_add(1),
            u32::from(seed) + 2,
            0u32,
            3 * 256i32,
        );
        for &(lo, k, m, q) in &segs {
            if px < lo {
                continue;
            }
            x = ((i32::from(y) * i32::from(k)) >> 4) as i16;
            acc = acc.wrapping_mul(m);
            sat = sat.saturating_mul(m);
            let d = m.wrapping_add(3);
            s = s.wrapping_add(acc / d).wrapping_add(acc % d);
            assert_eq!((f << 8) % q, 0, "test values must divide exactly");
            f = (f << 8) / q;
        }
        let b = acc ^ sat ^ s;
        (x as u16) ^ (b as u16) ^ ((b >> 16) as u16) ^ (f as i16 as u16)
    };
    for (tag, opts) in [
        ("iy32_rel", CompileOptions::release()),
        ("iy32_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 2, 5, 7, 63, 200, 255];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        let step = sdas
            .split("\nstep:")
            .nth(1)
            .unwrap()
            .split("\n\n")
            .next()
            .unwrap();
        assert!(
            step.contains("(iy)"),
            "{tag}: SEGS should stay in IY:\n{step}"
        );
        assert!(step.contains("call __aun_mul32"), "{tag}:\n{step}");
    }
}

#[test]
fn z80_e2e_loop_element_pointer_passes_ix_to_index_callee() {
    // #75: a loop over `BALLS[bi]` keeps the element pointer in `IX` and calls a callee that
    // takes `bi` through its `IX` entry, also when an inner loop walks a field array of the
    // same element.
    let src = r#"
        struct Ball { x: i16, y: i16, vx: i16, vy: i16, active: u8, cd: [u8; 4], pad: [u8; 20] }
        static mut BALLS: [Ball; 3] = [Ball { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, active: 0u8, cd: [0u8; 4], pad: [0u8; 20] }; 3];
        static mut T: u16 = 0u16;

        #[inline(never)]
        fn step(bi: u16, sh: u8) -> u8 {
            BALLS[bi].vy = BALLS[bi].vy +% 3i16;
            BALLS[bi].x = BALLS[bi].x +% (BALLS[bi].vx >> (sh as i16));
            BALLS[bi].y = BALLS[bi].y +% (BALLS[bi].vy >> (sh as i16));
            if BALLS[bi].y > 100i16 { 0u8 } else { 1u8 }
        }

        #[inline(never)]
        fn frame_a() {
            for bi in 0u16..3u16 {
                if BALLS[bi].active == 0u8 { continue; }
                for _k in 0u8..2u8 { if step(bi, 1u8) == 0u8 { break; } }
                if BALLS[bi].vx > 10i16 { T = T +% 1u16; }
            }
        }

        #[inline(never)]
        fn frame_b() {
            for bi in 0u16..3u16 {
                if BALLS[bi].active == 0u8 { continue; }
                for s in 0u16..4u16 { if BALLS[bi].cd[s] > 0u8 { BALLS[bi].cd[s] = BALLS[bi].cd[s] -% 1u8; } }
                for _k in 0u8..2u8 { if step(bi, 1u8) == 0u8 { break; } }
                if BALLS[bi].vx > 10i16 { T = T +% 1u16; }
            }
        }

        pub fn run(seed: u8) -> u16 {
            T = 0u16;
            for i in 0u16..3u16 {
                let k: u8 = seed +% (i as u8);
                BALLS[i].x = (k as i16) *% 3i16;
                BALLS[i].y = (k as i16) -% 60i16;
                BALLS[i].vx = ((k & 31u8) as i16) -% 8i16;
                BALLS[i].vy = (k >> 3u8) as i16;
                BALLS[i].active = k & 1u8;
                for s in 0u16..4u16 { BALLS[i].cd[s] = (k >> (s as u8)) & 3u8; }
            }
            frame_a();
            frame_b();
            let mut h: u16 = T;
            for i in 0u16..3u16 {
                h = (h *% 31u16) +% (BALLS[i].x as u16) +% (BALLS[i].y as u16) *% 7u16 +% (BALLS[i].vy as u16);
                for s in 0u16..4u16 { h = (h *% 3u16) +% (BALLS[i].cd[s] as u16); }
            }
            h
        }
    "#;
    #[derive(Clone, Copy)]
    struct B {
        x: i16,
        y: i16,
        vx: i16,
        vy: i16,
        active: u8,
        cd: [u8; 4],
    }
    let expected = |seed: u8| {
        let mut balls = [B {
            x: 0,
            y: 0,
            vx: 0,
            vy: 0,
            active: 0,
            cd: [0; 4],
        }; 3];
        for (i, b) in balls.iter_mut().enumerate() {
            let k = seed.wrapping_add(i as u8);
            b.x = i16::from(k).wrapping_mul(3);
            b.y = i16::from(k).wrapping_sub(60);
            b.vx = i16::from(k & 31) - 8;
            b.vy = i16::from(k >> 3);
            b.active = k & 1;
            for s in 0..4 {
                b.cd[s] = (k >> s) & 3;
            }
        }
        let step = |b: &mut B| {
            b.vy = b.vy.wrapping_add(3);
            b.x = b.x.wrapping_add(b.vx >> 1);
            b.y = b.y.wrapping_add(b.vy >> 1);
            if b.y > 100 { 0 } else { 1 }
        };
        let mut t = 0u16;
        for inner in [false, true] {
            for b in balls.iter_mut() {
                if b.active == 0 {
                    continue;
                }
                if inner {
                    for c in b.cd.iter_mut() {
                        *c = c.saturating_sub(1);
                    }
                }
                for _ in 0..2 {
                    if step(b) == 0 {
                        break;
                    }
                }
                if b.vx > 10 {
                    t = t.wrapping_add(1);
                }
            }
        }
        let mut h = t;
        for b in &balls {
            h = h
                .wrapping_mul(31)
                .wrapping_add(b.x as u16)
                .wrapping_add((b.y as u16).wrapping_mul(7))
                .wrapping_add(b.vy as u16);
            for &c in &b.cd {
                h = h.wrapping_mul(3).wrapping_add(c.into());
            }
        }
        h
    };
    for (tag, opts) in [
        ("i75_rel", CompileOptions::release()),
        ("i75_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 7, 33, 64, 99, 128, 200, 255];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        if tag == "i75_rel" {
            // Neither caller rebuilds the element pointer from `bi` for `step`: it is entered
            // with `IX` already pointing at the element.
            let step = sdas
                .split("\nstep:")
                .nth(1)
                .unwrap()
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                !step.lines().take(4).any(|l| l.contains("pop ix")),
                "{step}"
            );
            for name in ["frame_a", "frame_b"] {
                let body = sdas
                    .split(&format!("\n{name}:"))
                    .nth(1)
                    .unwrap()
                    .split("\n\n")
                    .next()
                    .unwrap();
                assert!(
                    body.contains("add ix, de") || body.contains("add ix, bc"),
                    "{name}:\n{body}"
                );
            }
        }
    }
}

#[test]
fn z80_e2e_issue145_iy_preserved_across_32bit_helpers_and_call_indirect() {
    // #145: A caller holding a stepped struct-array pointer in `IY` across calls to
    // non-inlined functions that invoke 32-bit mul/div/rem helpers (or indirect calls)
    // must resume with `IY` intact.
    let src = r#"
        struct Seg { lo: i16, k: u16, n: i16 }
        struct Ball { x: i16, acc: i16 }
        const SEGS: [Seg; 4] = [
            Seg { lo: 0i16, k: 300u16, n: 1i16 },
            Seg { lo: 10i16, k: 500u16, n: 2i16 },
            Seg { lo: 20i16, k: 700u16, n: 3i16 },
            Seg { lo: 30i16, k: 900u16, n: 4i16 },
        ];
        static mut G_BALLS: [Ball; 2] = [
            Ball { x: 25i16, acc: 0i16 },
            Ball { x: 35i16, acc: 0i16 },
        ];

        #[inline(never)]
        fn proj_mul32(x: i16, wi: u16) -> i16 {
            let d: u32 = (x as u32) *% (SEGS[wi].k as u32);
            (d >> 8u32) as i16
        }

        #[inline(never)]
        fn proj_umulsat32(x: i16, wi: u16) -> i16 {
            let d: u32 = (x as u32) *| (SEGS[wi].k as u32);
            (d >> 8u32) as i16
        }

        #[inline(never)]
        fn proj_smulsat32(x: i16, wi: u16) -> i16 {
            let d: i32 = (x as i32) *| (SEGS[wi].k as i32);
            (d >> 8i32) as i16
        }

        #[inline(never)]
        fn proj_udivrem32(x: i16, wi: u16) -> i16 {
            let num: u32 = ((x as u32) << 12u32) +% (SEGS[wi].k as u32);
            let den: u32 = (SEGS[wi].k as u32) +% 17u32;
            let q: u32 = num / den;
            let r: u32 = num % den;
            ((q +% r) & 0xFFu32) as i16
        }

        #[inline(never)]
        fn proj_sdivrem32(x: i16, wi: u16) -> i16 {
            let num: i32 = -(((x as i32) << 12i32) +% (SEGS[wi].k as i32));
            let den: i32 = (SEGS[wi].k as i32) +% 19i32;
            let q: i32 = num / den;
            let r: i32 = num % den;
            ((q +% r) as i16)
        }

        #[inline(never)]
        fn walk_mul32(b: &mut Ball) {
            for wi in 0u16..4u16 {
                if b.x < SEGS[wi].lo {
                    continue;
                }
                b.acc = b.acc +% proj_mul32(b.x, wi) +% SEGS[wi].n;
            }
        }

        #[inline(never)]
        fn walk_all(b: &mut Ball) {
            for wi in 0u16..4u16 {
                if b.x < SEGS[wi].lo {
                    continue;
                }
                let t0: i16 = proj_umulsat32(b.x, wi);
                let t1: i16 = proj_smulsat32(b.x, wi);
                let t2: i16 = proj_udivrem32(b.x, wi);
                let t3: i16 = proj_sdivrem32(b.x, wi);
                b.acc = b.acc +% t0 +% t1 +% t2 +% t3 +% SEGS[wi].n;
            }
        }

        pub fn run_mul32(i: u8) -> i16 {
            G_BALLS[i].acc = 0i16;
            walk_mul32(&mut G_BALLS[i]);
            G_BALLS[i].acc
        }

        pub fn run_all(i: u8) -> i16 {
            G_BALLS[i].acc = 0i16;
            walk_all(&mut G_BALLS[i]);
            G_BALLS[i].acc
        }
    "#;
    let segs: [(i16, u16, i16); 4] = [(0, 300, 1), (10, 500, 2), (20, 700, 3), (30, 900, 4)];
    let expected_all = |x: i16| -> i16 {
        let mut acc: i16 = 0;
        for &(lo, k, n) in &segs {
            if x < lo {
                continue;
            }
            let t0 = (((x as u32).saturating_mul(k as u32)) >> 8) as i16;
            let t1 = (((x as i32).saturating_mul(k as i32)) >> 8) as i16;
            let unum = ((x as u32) << 12).wrapping_add(k as u32);
            let uden = (k as u32).wrapping_add(17);
            let t2 = ((unum / uden).wrapping_add(unum % uden) & 0xFF) as i16;
            let snum = -(((x as i32) << 12).wrapping_add(k as i32));
            let sden = (k as i32).wrapping_add(19);
            let t3 = (snum / sden).wrapping_add(snum % sden) as i16;
            acc = acc
                .wrapping_add(t0)
                .wrapping_add(t1)
                .wrapping_add(t2)
                .wrapping_add(t3)
                .wrapping_add(n);
        }
        acc
    };
    let prog_speed = aun_front::compile_str(0, src).expect("front");
    let mut prog_size = prog_speed.clone();
    prog_size.opt_goal = aun_ir::OptGoal::Size;
    for (mode, prog, opts) in [
        ("debug", &prog_speed, CompileOptions::debug()),
        ("release_speed", &prog_speed, CompileOptions::release()),
        ("release_size", &prog_size, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(prog, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode != "debug" {
            let body = out
                .asm_listing
                .split("walk_mul32:\n")
                .nth(1)
                .expect("walk_mul32")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                body.contains("push iy") && body.contains("add iy, de"),
                "[{mode}] walk_mul32 should keep SEGS pointer in IY across call:\n{body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        cpu.a = 0;
        cpu.call(&mut hal, out.symbols["run_mul32"], 0, 100_000);
        assert_eq!(cpu.hl() as i16, 151, "[{mode}] run_mul32(0)");
        cpu.a = 1;
        cpu.call(&mut hal, out.symbols["run_mul32"], 1, 100_000);
        assert_eq!(cpu.hl() as i16, 337, "[{mode}] run_mul32(1)");

        cpu.a = 0;
        cpu.call(&mut hal, out.symbols["run_all"], 0, 200_000);
        assert_eq!(cpu.hl() as i16, expected_all(25), "[{mode}] run_all(0)");
        cpu.a = 1;
        cpu.call(&mut hal, out.symbols["run_all"], 1, 200_000);
        assert_eq!(cpu.hl() as i16, expected_all(35), "[{mode}] run_all(1)");
    }
}

#[test]
fn z80_e2e_phase3_impl_receiver_methods_pin_ix_across_subtree() {
    let src = r#"
        enum EnvPhase: u8 { Attack = 0u8, Decay = 1u8, Hold = 2u8 }
        impl EnvPhase {
            fn is_active(self) -> bool { self != Self::Hold }
            fn next(self) -> Self {
                if self == Self::Attack { Self::Decay }
                else if self == Self::Decay { Self::Hold }
                else { Self::Hold }
            }
        }

        struct Ch {
            vol: u8 in 0..=15,
            acc: u16,
            phase: EnvPhase,
            step_cnt: u8,
        }

        impl Ch {
            fn new(vol: u8 in 0..=15) -> Self {
                Self { vol: vol, acc: 0u16, phase: EnvPhase::Attack, step_cnt: 0u8 }
            }

            #[inline(never)]
            fn advance_env(&mut self, delta: u8) {
                if self.phase.is_active() {
                    self.acc = self.acc +% (delta as u16) +% (self.vol as u16);
                    self.phase = self.phase.next();
                }
                self.step_cnt = self.step_cnt +% 1u8;
            }

            #[inline(never)]
            fn tick(&mut self, delta: u8) -> u16 {
                self.advance_env(delta);
                self.acc +% (self.step_cnt as u16)
            }
        }

        static mut CHANNELS: [Ch; 2] = [
            Ch { vol: 5u8, acc: 10u16, phase: EnvPhase::Attack, step_cnt: 0u8 },
            Ch { vol: 12u8, acc: 20u16, phase: EnvPhase::Decay, step_cnt: 0u8 },
        ];

        pub fn run(idx: u8, delta: u8) -> u16 {
            let mut tmp = Ch::new(delta & 15u8);
            let t0 = tmp.tick(3u8);
            let t1 = CHANNELS[idx].tick(delta);
            t0 +% t1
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
            // Verify `Ch::tick` and `Ch::advance_env` pin `&mut self` in `IX` across the call subtree.
            let tick_body = out
                .asm_listing
                .split("Ch__tick:\n")
                .nth(1)
                .expect("Ch__tick label")
                .split("\n\n")
                .next()
                .unwrap();
            let adv_body = out
                .asm_listing
                .split("Ch__advance_env:\n")
                .nth(1)
                .expect("Ch__advance_env label")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                tick_body.contains("call Ch__advance_env") && adv_body.contains("(ix + "),
                "expected IX-pinned receiver call subtree:\n{tick_body}\n---\n{adv_body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        // idx=0, delta=7:
        // tmp: vol=7, acc=0 -> advance_env(3): acc=0+3+7=10, step_cnt=1 -> t0 = 11
        // CHANNELS[0]: vol=5, acc=10, Attack -> advance_env(7): acc=10+7+5=22, step_cnt=1 -> t1 = 23
        // total = 34
        cpu.a = 0;
        cpu.e = 7;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.hl(), 34, "[{mode}] run(0, 7)");

        // Second call idx=0, delta=4 (CHANNELS[0] is now Decay, acc=22, step_cnt=1):
        // tmp: vol=4, acc=0 -> advance_env(3): acc=7, step_cnt=1 -> t0 = 8
        // CHANNELS[0]: Decay -> acc=22+4+5=31, phase=Hold, step_cnt=2 -> t1 = 33
        // total = 41
        cpu.a = 0;
        cpu.e = 4;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.hl(), 41, "[{mode}] run(0, 4)");

        // Third call idx=0, delta=9 (CHANNELS[0] is now Hold, acc=31, step_cnt=2):
        // tmp: vol=9 -> acc=12, step_cnt=1 -> t0 = 13
        // CHANNELS[0]: Hold -> inactive, acc stays 31, step_cnt=3 -> t1 = 34
        // total = 47
        cpu.a = 0;
        cpu.e = 9;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.hl(), 47, "[{mode}] run(0, 9)");
    }
}

#[test]
fn z80_e2e_issue155_call_u16_uses_jp_hl_without_iy_save() {
    // #155: `call_u16(fp, u8_arg)` (0 args or 1-byte arg in A) has HL free and should
    // dispatch through `__aun_jp_hl` (`jp (hl)`) with zero `push iy` / `pop iy` overhead.
    let src = r#"
        type CbU8 = extern "asm" fn(u8 in a);
        static mut FP: u16 = 0u16;
        static mut V: u8 = 0u8;
        static mut ACC: u8 = 0u8;

        #[inline(never)]
        pub fn callee(x: u8) {
            ACC = ACC +% x;
        }

        pub fn run() -> u8 {
            let f: CbU8 = unsafe { CbU8::from_raw(FP) };
            f(V);
            f(V +% 1u8);
            ACC
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    assert!(
        out.asm_listing.contains("__aun_jp_hl"),
        "expected __aun_jp_hl trampoline:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("push iy"),
        "call_u16(fp, u8) should not emit push iy:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    let fp_addr = out.symbols["FP"] as usize;
    let callee_addr = out.symbols["callee"];
    let [lo, hi] = callee_addr.to_le_bytes();
    cpu.ram[fp_addr] = lo;
    cpu.ram[fp_addr + 1] = hi;
    cpu.ram[out.symbols["V"] as usize] = 10;
    cpu.call(&mut hal, out.symbols["run"], 0, 50_000);
    // callee(10) + callee(11) = 21
    assert_eq!(cpu.a, 21);
}

#[test]
fn z80_e2e_issue170_mut_array_param_loop_cursor_initialized() {
    let src = r#"
        struct St { pad: u8, ramp_cd: [u8; 3], fuma_cd: [u8; 3], tail: u8 }
        static mut S: St;

        #[inline(never)]
        fn dec3(cd: &mut [u8; 3]) {
            for i in 0u8..3u8 {
                if cd[i] > 0u8 {
                    cd[i] = cd[i] -% 1u8;
                }
            }
        }

        pub fn main() -> u16 {
            S.pad = 0xAAu8;
            S.ramp_cd = [3u8, 0u8, 1u8];
            S.fuma_cd = [2u8, 2u8, 0u8];
            S.tail = 0x55u8;
            dec3(&mut S.ramp_cd);
            dec3(&mut S.fuma_cd);
            if S.pad != 0xAAu8 || S.tail != 0x55u8 {
                return 0xFF00u16;
            }
            if S.ramp_cd[0] != 2u8 || S.ramp_cd[1] != 0u8 || S.ramp_cd[2] != 0u8 {
                return 0xFF01u16;
            }
            if S.fuma_cd[0] != 1u8 || S.fuma_cd[1] != 1u8 || S.fuma_cd[2] != 0u8 {
                return 0xFF02u16;
            }
            0x0042u16
        }
    "#;
    for (label, base_opts, opt_goal) in [
        (
            "debug/speed",
            CompileOptions::debug(),
            aun_ir::OptGoal::Speed,
        ),
        (
            "release/speed",
            CompileOptions::release(),
            aun_ir::OptGoal::Speed,
        ),
        (
            "release/size",
            CompileOptions::release(),
            aun_ir::OptGoal::Size,
        ),
    ] {
        let mut prog = aun_front::compile_str(0, src).expect("front");
        prog.opt_goal = opt_goal;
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

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xBFFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        // Poison DE with a stray RAM address before calling main so any uninitialized DE cursor fails loudly.
        cpu.d = 0x90;
        cpu.e = 0x00;
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #170 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xBFFF, "SP mismatch ({label})");
        assert_eq!(
            cpu.hl(),
            0x0042,
            "wrong result on #170 ({label}):\n{}",
            out.asm_listing
        );
    }
}

#[test]
fn z80_e2e_issue172_iy_loop_ptr_passed_as_ix_arg() {
    let src = r#"
        struct InputState { flip_l: u8, flip_r: u8, plunger: u8, nudge_dir: i8 }
        struct Ball { active: u8, x: i16, y: i16, vx: i16, vy: i16, flags: u8 }

        static mut INP: InputState;
        static mut BALLS: [Ball; 4];

        #[inline(never)]
        fn step_ball_substep(b: &mut Ball, boost: u8, ndg: i8) {
            b.vx = b.vx +% (ndg as i16);
            b.x = b.x +% b.vx +% (boost as i16);
            b.y = b.y +% b.vy;
            b.flags = b.flags | 1u8;
        }

        #[inline(never)]
        pub fn physics_step_frame(_gs: u16, inp: &InputState) {
            let fl: u8 = inp.flip_l;
            let fr: u8 = inp.flip_r;
            let pl: u8 = inp.plunger;
            let ndg: i8 = inp.nudge_dir;
            let boost: u8 = fl +% fr +% pl;
            for i in 0u8..4u8 {
                let b = &mut BALLS[i as u16];
                if b.active != 0u8 {
                    b.vy = b.vy +% 1i16;
                    step_ball_substep(b, boost, ndg);
                }
            }
        }

        pub fn main() -> u16 {
            INP = InputState { flip_l: 2u8, flip_r: 3u8, plunger: 1u8, nudge_dir: 4i8 };
            BALLS[0] = Ball { active: 1u8, x: 100i16, y: 200i16, vx: 5i16, vy: 10i16, flags: 0u8 };
            BALLS[2] = Ball { active: 1u8, x: 300i16, y: 400i16, vx: 1i16, vy: 2i16, flags: 0u8 };
            physics_step_frame(0u16, &INP);
            // BALLS[0]: vx = 9, vy = 11, x = 100 + 9 + 6 = 115, y = 211, flags = 1
            // BALLS[2]: vx = 5, vy = 3, x = 300 + 5 + 6 = 311, y = 403, flags = 1
            if BALLS[0].x != 115i16 || BALLS[0].y != 211i16 || BALLS[0].flags != 1u8 {
                return 0xFF01u16;
            }
            if BALLS[2].x != 311i16 || BALLS[2].y != 403i16 || BALLS[2].flags != 1u8 {
                return 0xFF02u16;
            }
            if BALLS[1].active != 0u8 || BALLS[3].active != 0u8 {
                return 0xFF03u16;
            }
            0x0072u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for (label, base_opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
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
            assert!(cpu.steps < 50_000, "Z80 timeout on #172 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(
            cpu.hl(),
            0x0072,
            "Z80 mismatch on #172 ({label}):\n{}",
            out.asm_listing
        );
    }
}

#[test]
fn z80_e2e_issue175_cold_ref_param_yields_ix_to_hot_loop_pointer() {
    let src = r#"
        struct InputState {
            flip_l: u8,
            flip_r: u8,
            plunger: u8,
            nudge_dir: i8,
        }
        struct Ball {
            active: u8,
            x: u16,
            y: u16,
            vx: u8,
            vy: u8,
            flags: u8,
            spin: u8,
            timer: u8,
            pad0: u8,
            pad1: u8,
            pad2: u8,
            score_mul: u8,
        }
        static mut BALLS: [Ball; 4];
        static mut INP: InputState = InputState {
            flip_l: 1u8,
            flip_r: 2u8,
            plunger: 3u8,
            nudge_dir: 4i8,
        };

        #[inline(never)]
        pub fn read_input_pair(inp: &InputState) -> u8 {
            inp.flip_l +% inp.flip_r
        }

        #[inline(never)]
        pub fn physics_step_frame(_gs: u16, inp: &InputState) -> u8 {
            let fl: u8 = inp.flip_l;
            let fr: u8 = inp.flip_r;
            let pl: u8 = inp.plunger;
            let nd: u8 = inp.nudge_dir as u8;
            let boost: u8 = fl +% fr +% pl +% nd;
            let mut acc: u8 = 0u8;
            for i in 0u8..4u8 {
                let bi: u16 = i as u16;
                if BALLS[bi].active != 0u8 {
                    BALLS[bi].vx = BALLS[bi].vx +% boost;
                    BALLS[bi].vy = BALLS[bi].vy +% 1u8;
                    BALLS[bi].score_mul = BALLS[bi].score_mul +% BALLS[bi].vx +% BALLS[bi].vy;
                    acc = acc +% BALLS[bi].score_mul;
                }
            }
            acc
        }

        pub fn main() -> u16 {
            BALLS[0].active = 1u8;
            BALLS[0].vx = 2u8;
            BALLS[0].vy = 3u8;
            BALLS[0].score_mul = 5u8;
            BALLS[2].active = 1u8;
            BALLS[2].vx = 1u8;
            BALLS[2].vy = 4u8;
            BALLS[2].score_mul = 7u8;
            let p: u8 = read_input_pair(&INP);
            let s: u8 = physics_step_frame(0u16, &INP);
            // boost = 1+2+3+4 = 10
            // ball 0: vx=12, vy=4, score_mul=5+12+4=21
            // ball 2: vx=11, vy=5, score_mul=7+11+5=23
            // s = 44 (0x2C), p = 3 (0x03) -> 0x032C
            ((p as u16) << 8u16) | (s as u16)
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

    let start_pair = out.asm_listing.find("read_input_pair:").unwrap();
    let end_pair = out.asm_listing[start_pair + 1..]
        .find("\nphysics_step_frame:")
        .unwrap();
    let pair_body = &out.asm_listing[start_pair..start_pair + 1 + end_pair];
    assert!(
        !pair_body.contains("push ix"),
        "short read-only entry prefix `read_input_pair` must not bind IX:\n{pair_body}"
    );

    let start_phys = out.asm_listing.find("physics_step_frame:").unwrap();
    let end_phys = out.asm_listing[start_phys + 1..]
        .find("\nmain:")
        .unwrap_or(out.asm_listing.len() - start_phys - 1);
    let phys_body = &out.asm_listing[start_phys..start_phys + 1 + end_phys];
    assert!(
        phys_body.contains("(ix +") && !phys_body.contains("(iy +"),
        "hot ball loop in `physics_step_frame` must get IX instead of being pushed to IY:\n{phys_body}"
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
            cpu.steps < 50_000,
            "Z80 timeout on #175:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x032C,
        "Z80 mismatch on #175:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue186_loop_struct_ref_across_calls_uses_ix() {
    let src = r#"
        pub struct Ball {
            active: bool,
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            x_px: u8,
            y_px: u16,
            in_shooter: bool,
            magnet_held: u8,
        }
        static mut BALLS: [Ball; 3] = [
            Ball { active: true, x: 0i16, y: 0i16, vx: 1i16, vy: 2i16, x_px: 50u8, y_px: 80u16, in_shooter: false, magnet_held: 0u8 },
            Ball { active: false, x: 0i16, y: 0i16, vx: 3i16, vy: 4i16, x_px: 50u8, y_px: 80u16, in_shooter: false, magnet_held: 0u8 },
            Ball { active: true, x: 0i16, y: 0i16, vx: 5i16, vy: 6i16, x_px: 55u8, y_px: 84u16, in_shooter: false, magnet_held: 0u8 },
        ];

        #[inline(never)]
        fn dist(a: u8, b: u8) -> u8 {
            if a > b { a -% b } else { b -% a }
        }

        pub fn swat(hx: u8, hsy: u8, nvx: i16, nvy: i16) -> bool {
            let mut hit: bool = false;
            for bi in 0u8..3u8 {
                let b: &mut Ball = &mut BALLS[bi];
                if b.active && !b.in_shooter && b.magnet_held == 0u8 {
                    if dist(b.x_px, hx) < 12u8 && dist((b.y_px >> 1u16) as u8, hsy) < 10u8 {
                        b.vx = nvx;
                        b.vy = nvy;
                        hit = true;
                    }
                }
            }
            hit
        }

        pub fn main() -> u8 {
            let ok: bool = swat(52u8, 41u8, 123i16, -45i16);
            if !ok { return 1u8; }
            if BALLS[0].vx != 123i16 || BALLS[0].vy != -45i16 { return 2u8; }
            if BALLS[1].vx != 3i16 || BALLS[1].vy != 4i16 { return 3u8; }
            if BALLS[2].vx != 123i16 || BALLS[2].vy != -45i16 { return 4u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #186");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #186");

    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "swat:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("swat_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    assert!(
        fn_asm.contains("(ix +") && fn_asm.contains("add ix, de"),
        "issue #186: swat must promote loop &mut Ball to IX with (ix + d) field accesses and `add ix, de`:\n{fn_asm}"
    );

    // Runtime verification.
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #186");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #186 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue209_sibling_ptr_does_not_displace_ix_static_elem_or_fast_callee() {
    let src = r#"
        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            pad: [u8; 8],
            target_cd: [u8; 15],
            cd_max: u8,
            active: u8,
        }
        struct GameState {
            balls: [Ball; 3],
            sink: u16,
        }
        struct StageState {
            ramp_id: [u8; 3],
            ramp_step: [u8; 3],
            ramp_spd: [u8; 3],
            ramp_vis: [u8; 3],
        }
        static mut G_STATE: GameState = GameState {
            balls: [Ball { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, pad: [0u8; 8], target_cd: [0u8; 15], cd_max: 0u8, active: 0u8 }; 3],
            sink: 0u16,
        };
        static mut S_STATE: StageState = StageState {
            ramp_id: [0u8; 3],
            ramp_step: [0u8; 3],
            ramp_spd: [0u8; 3],
            ramp_vis: [0u8; 3],
        };

        #[inline(never)]
        fn set_cd(bi: u8, idx: u8, cd: u8) {
            G_STATE.balls[bi].target_cd[idx] = cd;
            if cd > G_STATE.balls[bi].cd_max {
                G_STATE.balls[bi].cd_max = cd;
            }
        }

        #[inline(never)]
        pub fn caller_a(bi: u8, tidx: u8) {
            if tidx < 15u8 {
                let b: &mut Ball = &mut G_STATE.balls[bi];
                if b.active != 0u8 {
                    b.x = 1i16;
                    b.y = 2i16;
                    set_cd(bi, tidx, 5u8);
                }
            }
        }

        #[inline(never)]
        pub fn caller_b(bi: u8, tidx: u8) {
            if tidx == 20u8 {
                let b: &mut Ball = &mut G_STATE.balls[bi];
                S_STATE.ramp_id[bi] = 1u8;
                S_STATE.ramp_step[bi] = 4u8;
                S_STATE.ramp_spd[bi] = 12u8;
                S_STATE.ramp_vis[bi] = 0u8;
                b.active = 2u8;
                G_STATE.sink = (b.vx +% b.vy) as u16;
            } else if tidx < 15u8 {
                set_cd(bi, tidx, 5u8);
            }
            if bi < 3u8 {
                let b2: &Ball = &G_STATE.balls[bi];
                G_STATE.sink = G_STATE.sink +% ((b2.x +% b2.y) as u16);
            }
        }

        pub fn main() -> u8 {
            G_STATE.balls[0].vx = 10i16;
            G_STATE.balls[0].vy = 20i16;
            caller_b(0u8, 20u8);
            if S_STATE.ramp_id[0] != 1u8 || S_STATE.ramp_step[0] != 4u8 || S_STATE.ramp_spd[0] != 12u8 {
                return 1u8;
            }
            if G_STATE.balls[0].active != 2u8 || G_STATE.sink != 30u16 {
                return 2u8;
            }
            caller_a(0u8, 3u8);
            if G_STATE.balls[0].target_cd[3] != 5u8 || G_STATE.balls[0].cd_max != 5u8 {
                return 3u8;
            }
            caller_b(0u8, 4u8);
            if G_STATE.balls[0].target_cd[4] != 5u8 || G_STATE.sink != 33u16 {
                return 4u8;
            }
            0u8
        }
    "#;
    for opt_goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).unwrap();
        prog.opt_goal = opt_goal;
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
        assert!(
            !out.asm_listing.contains("set_cd__ix:"),
            "issue #209 ({opt_goal:?}): set_cd must keep ix_static_only_fast without dual-entry wrapper:\n{}",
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
            assert!(cpu.steps < 50_000, "Z80 timeout on #209 ({opt_goal:?})");
            cpu.step(&mut hal);
        }
        assert_eq!(
            cpu.a, 0,
            "issue #209 ({opt_goal:?}) runtime failed at step {}:\n{}",
            cpu.a, out.asm_listing
        );
    }
}

#[test]
fn z80_e2e_issue547_dual_struct_param_iy_and_live_ix_reload() {
    // Issue #547: Two simultaneous struct pointer params (`b: &mut Ball`, `seg: &WallSeg`)
    // promote `b` to `IX` and `seg` to `IY`, eliminating all `ld hl, (__aun_ram + N); add hl, de`
    // reloads and alias spills on `seg`, while preserving caller `IY` and runtime exactness.
    let src = r#"
        struct Ball {
            active: u8,
            pad0: u8,
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            extra: i16,
        }
        struct WallSeg {
            x1: i16,
            y1: i16,
            x2: i16,
            y2: i16,
            nx: i16,
            ny: i16,
            len: i16,
        }
        static mut B: Ball = Ball {
            active: 1u8, pad0: 0u8, x: 100i16, y: 200i16, vx: 10i16, vy: -5i16, extra: 0i16,
        };
        static mut S: WallSeg = WallSeg {
            x1: 30i16, y1: 40i16, x2: 90i16, y2: 120i16, nx: 7i16, ny: 13i16, len: 55i16,
        };

        #[inline(never)]
        fn collide_wall_seg(b: &mut Ball, seg: &WallSeg) -> i16 {
            let dx: i16 = b.x -% seg.x1;
            let dy: i16 = b.y -% seg.y1;
            let ex: i16 = seg.x2 -% seg.x1;
            let ey: i16 = seg.y2 -% seg.y1;
            let d: i16 = dx +% dy +% ex +% ey +% seg.nx +% seg.ny +% seg.len;
            if d > 0i16 {
                b.vx = b.vx +% seg.nx;
                b.vy = b.vy +% seg.ny;
                b.extra = seg.len;
            }
            d
        }

        pub fn main() -> u8 {
            // dx=70, dy=160, ex=60, ey=80, nx=7, ny=13, len=55 -> d = 445
            let d: i16 = collide_wall_seg(&mut B, &S);
            if d != 445i16 { return 1u8; }
            if B.vx != 17i16 { return 2u8; }
            if B.vy != 8i16 { return 3u8; }
            if B.extra != 55i16 { return 4u8; }
            let mut b2: Ball = B;
            let s2: WallSeg = S;
            let _ = collide_wall_seg(&mut b2, &s2);
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #547");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #547");
    let cw_start = out
        .asm_listing
        .find("collide_wall_seg:")
        .expect("collide_wall_seg:");
    let cw_end = out.asm_listing[cw_start + 1..]
        .find("\nmain:")
        .map(|o| cw_start + 1 + o)
        .unwrap_or(out.asm_listing.len());
    let cw_asm = &out.asm_listing[cw_start..cw_end];
    assert!(
        cw_asm.contains("push iy") && cw_asm.contains("(iy + ") && cw_asm.contains("(ix + "),
        "issue #547: collide_wall_seg must promote 2nd struct pointer param to IY:\n{cw_asm}"
    );
    assert!(
        !cw_asm.contains("add hl, de\n    ld e, (hl)"),
        "issue #547: collide_wall_seg should not spill seg pointer or emit add hl, de field loads:\n{cw_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.iy = 0xCAFE;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #547");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #547 runtime failed at step {}", cpu.a);
    assert_eq!(cpu.iy, 0xCAFE, "issue #547 must preserve caller IY");
}

#[test]
fn z80_e2e_issue641_extern_and_naked_in_ix_preserves_caller_live_ix() {
    let src = r#"
target repro : z80 {
    space Rom : code @ 0x0000..0x7FFF;
    space Ram : ram  @ 0xC000..0xFFFF;
}

struct Ball {
    active: u8,
    x: i16,
    vx: i16,
}

struct Stasis {
    mode: u8,
    tmr: u8,
    extra: u8,
}

static mut BALLS: [Ball; 3] @ 0xC100;
static mut ST: [Stasis; 3] @ 0xC120;
static mut OUT_SUM: u8 @ 0xC140;

#[naked]
fn clamp_ix(b: &mut Ball in IX) clobbers(A, B, C, D, E, H, L, F) {
    unsafe {
        asm!(
            "ld (ix + 3), 0x2A",
            "ret"
        );
    }
}

#[naked]
fn add_ball_x_ix(b: &mut Ball in IX, delta: u8 in A) clobbers(A, B, C, D, E, H, L, F) {
    unsafe {
        asm!(
            "add a, (ix + 1)",
            "ld (ix + 1), a",
            "ret"
        );
    }
}

#[naked]
fn clobber_ix_body(st: &mut Stasis in IX) clobbers(A, IX, F) {
    unsafe {
        asm!(
            "ld a, (ix + 2)",
            "inc a",
            "ld (ix + 2), a",
            "ld ix, 0xDEAD",
            "ret"
        );
    }
}

#[inline(never)]
fn mid_calls_clamp(idx: u8) {
    let b: &mut Ball = &mut BALLS[(idx & 3u8) as! u8 in 0..=2];
    clamp_ix(b);
}

#[inline(never)]
pub fn run_stasis_step() {
    for i in 0u8..3u8 {
        let b: &mut Ball = &mut BALLS[i];
        let st: &mut Stasis = &mut ST[i];
        if st.mode == 2u8 {
            clamp_ix(b);
            // Must still write to ST[i], NOT BALLS[i]!
            st.mode = 1u8;
            st.tmr = 5u8;
        } else if st.mode == 3u8 {
            // Passes both a different `in IX` pointer AND a value read from `(ix + 1)`.
            add_ball_x_ix(b, st.tmr);
            st.mode = 4u8;
            st.tmr = 9u8;
        } else if st.mode == 5u8 {
            // Non-IX helper calling an `in IX` naked fn must preserve caller's IX.
            mid_calls_clamp(i);
            st.mode = 6u8;
            st.tmr = 7u8;
        }
        if st.extra == 1u8 {
            // Even when `st` is already in IX, `clobbers(..., IX)` must save/restore IX.
            clobber_ix_body(st);
            st.extra = st.extra +% 10u8;
        }
    }
}

pub fn main() {
    BALLS[0] = Ball { active: 0xAAu8, x: 10i16, vx: 0i16 };
    BALLS[1] = Ball { active: 0xBBu8, x: 20i16, vx: 0i16 };
    BALLS[2] = Ball { active: 0xCCu8, x: 30i16, vx: 0i16 };
    ST[0] = Stasis { mode: 2u8, tmr: 11u8, extra: 1u8 };
    ST[1] = Stasis { mode: 3u8, tmr: 7u8, extra: 0u8 };
    ST[2] = Stasis { mode: 5u8, tmr: 0u8, extra: 1u8 };
    run_stasis_step();
    OUT_SUM = ST[0].mode +% ST[1].mode +% ST[2].mode;
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #641");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #641");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);

    // Ball layout: 5 bytes each (active@+0, x@+1..+2, vx@+3..+4) at 0xC100.
    // Ball 0: active untouched (0xAA), vx low byte set to 0x2A by clamp_ix.
    assert_eq!(
        cpu.ram[0xC100], 0xAA,
        "BALLS[0].active corrupted by IX clobber:\n{}",
        out.asm_listing
    );
    assert_eq!(cpu.ram[0xC103], 0x2A, "BALLS[0].vx not clamped by clamp_ix");
    // Ball 1: active untouched (0xBB), x low byte 20 + 7 = 27.
    assert_eq!(cpu.ram[0xC105], 0xBB, "BALLS[1].active corrupted");
    assert_eq!(
        cpu.ram[0xC106], 27,
        "BALLS[1].x should be 20 + ST[1].tmr(7) = 27"
    );
    // Ball 2: active untouched (0xCC), vx low byte set to 0x2A via mid_calls_clamp.
    assert_eq!(cpu.ram[0xC10A], 0xCC, "BALLS[2].active corrupted");
    assert_eq!(
        cpu.ram[0xC10D], 0x2A,
        "BALLS[2].vx not clamped via mid_calls_clamp"
    );

    // Stasis layout: 3 bytes each (mode@+0, tmr@+1, extra@+2) at 0xC120.
    assert_eq!(cpu.ram[0xC120], 1, "ST[0].mode should be 1");
    assert_eq!(cpu.ram[0xC121], 5, "ST[0].tmr should be 5");
    assert_eq!(cpu.ram[0xC122], 12, "ST[0].extra should be (1+1)+10 = 12");
    assert_eq!(cpu.ram[0xC123], 4, "ST[1].mode should be 4");
    assert_eq!(cpu.ram[0xC124], 9, "ST[1].tmr should be 9");
    assert_eq!(cpu.ram[0xC125], 0, "ST[1].extra should remain 0");
    assert_eq!(cpu.ram[0xC126], 6, "ST[2].mode should be 6");
    assert_eq!(cpu.ram[0xC127], 7, "ST[2].tmr should be 7");
    assert_eq!(cpu.ram[0xC128], 12, "ST[2].extra should be (1+1)+10 = 12");
    assert_eq!(cpu.ram[0xC140], 1 + 4 + 6, "OUT_SUM mismatch");
}

#[test]
fn z80_e2e_issue639_mut_struct_param_promoted_to_ix_across_extern_in_ix_call() {
    let src = r#"
target repro : z80 {
    space Rom : code @ 0x0000..0x7FFF;
    space Ram : ram  @ 0xC000..0xFFFF;
}

struct Ball {
    active: u8,
    vx: i16,
    vy: i16,
    x: i16,
    y: i16,
    flag: u8,
}

static mut BALL: Ball @ 0xC100;
static mut OUT_R0: u8 @ 0xC120;
static mut OUT_R1: u8 @ 0xC121;

#[naked]
fn clamp_ball_speed(b: &mut Ball in IX) clobbers(A, B, C, D, E, H, L, F) {
    unsafe {
        asm!(
            "ld (ix + 0), 0x55",
            "ret"
        );
    }
}

#[inline(never)]
pub fn stasis_graze(b: &mut Ball, mode: u8) -> u8 {
    if mode == 3u8 {
        clamp_ball_speed(b);
        return b.flag;
    }
    clamp_ball_speed(b);
    let vx: i16 = b.vx +% 4i16;
    let vy: i16 = b.vy -% 2i16;
    b.vx = vx;
    b.vy = vy;
    (vx +% vy) as u8
}

pub fn main() {
    BALL = Ball {
        active: 1u8,
        vx: 10i16,
        vy: 20i16,
        x: 0i16,
        y: 0i16,
        flag: 0x77u8,
    };
    OUT_R0 = stasis_graze(&mut BALL, 1u8);
    OUT_R1 = stasis_graze(&mut BALL, 3u8);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #639");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #639");

    let start = out
        .asm_listing
        .find("stasis_graze:")
        .expect("stasis_graze label");
    let rest = &out.asm_listing[start..];
    let end = rest.find("\nmain:").unwrap_or(rest.len());
    let body = &rest[..end];

    // Issue #639: `b` promoted once to IX at entry (`push hl; pop ix`), zero `__aun_ram`
    // spill/reload of `b`, and all field accesses use `(ix + offset)` directly!
    assert_eq!(
        body.matches("push hl\n    pop ix").count(),
        1,
        "issue #639: stasis_graze must promote `b` to IX once at entry:\n{body}"
    );
    assert!(
        !body.contains("ld (__aun_ram") && !body.contains("ld hl, (__aun_ram"),
        "issue #639: stasis_graze must not spill or reload `b` via __aun_ram:\n{body}"
    );
    assert!(
        body.contains("(ix + 1)")
            && body.contains("(ix + 2)")
            && body.contains("(ix + 3)")
            && body.contains("(ix + 4)")
            && body.contains("(ix + 9)"),
        "issue #639: stasis_graze must lower b.vx, b.vy, and b.flag to (ix + offset):\n{body}"
    );

    // Runtime verification on Z80 emulator.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.ram[0xC100], 0x55, "clamp_ball_speed did not run");
    assert_eq!(
        i16::from_le_bytes([cpu.ram[0xC101], cpu.ram[0xC102]]),
        14,
        "BALL.vx should be 10 + 4 = 14"
    );
    assert_eq!(
        i16::from_le_bytes([cpu.ram[0xC103], cpu.ram[0xC104]]),
        18,
        "BALL.vy should be 20 - 2 = 18"
    );
    assert_eq!(cpu.ram[0xC120], 32, "OUT_R0 should be (14 + 18) as u8");
    assert_eq!(cpu.ram[0xC121], 0x77, "OUT_R1 should be BALL.flag");
}

#[test]
fn z80_e2e_issue650_no_push_iy_pop_ix_after_inlining_struct_helper_in_loop() {
    let src = r#"
struct Ball {
    active: bool,
    pad1: [u8; 6],
    vy: i16,
    y_px: u16,
    pad2: u8,
    in_shooter: bool,
    pad3: [u8; 19],
    flags: u8,
    pad4: [u8; 3],
}

struct GState {
    balls: [Ball; 3],
    beam_on: bool,
}

static mut G_STATE: GState = GState {
    balls: [
        Ball { active: false, pad1: [0; 6], vy: 0, y_px: 0, pad2: 0, in_shooter: false, pad3: [0; 19], flags: 0, pad4: [0; 3] },
        Ball { active: false, pad1: [0; 6], vy: 0, y_px: 0, pad2: 0, in_shooter: false, pad3: [0; 19], flags: 0, pad4: [0; 3] },
        Ball { active: false, pad1: [0; 6], vy: 0, y_px: 0, pad2: 0, in_shooter: false, pad3: [0; 19], flags: 0, pad4: [0; 3] },
    ],
    beam_on: false,
};

fn s5a_is_play_ball(b: &Ball) -> bool {
    b.active && !b.in_shooter && (b.flags & 0x80u8) == 0u8
}

#[inline(never)]
fn trigger_beam(v: bool) {
    G_STATE.beam_on = v;
}

pub fn s5a_step_navel_beam() {
    let mut has_rising: bool = false;
    for bi in 0u8..3u8 {
        let b: &Ball = &G_STATE.balls[bi];
        if s5a_is_play_ball(b) && b.vy < -269i16 && b.y_px > 195u16 && b.y_px < 365u16 {
            has_rising = true;
        }
    }
    trigger_beam(has_rising);
}

pub fn main() -> u8 {
    G_STATE.balls[0].active = true;
    G_STATE.balls[0].in_shooter = true;
    G_STATE.balls[0].vy = -300i16;
    G_STATE.balls[0].y_px = 250u16;
    G_STATE.balls[1].active = true;
    G_STATE.balls[1].in_shooter = false;
    G_STATE.balls[1].flags = 0u8;
    G_STATE.balls[1].vy = -300i16;
    G_STATE.balls[1].y_px = 250u16;
    G_STATE.balls[2].active = false;
    s5a_step_navel_beam();
    let r1: u8 = if G_STATE.beam_on { 1u8 } else { 0u8 };
    G_STATE.balls[1].flags = 0x80u8;
    s5a_step_navel_beam();
    let r2: u8 = if G_STATE.beam_on { 2u8 } else { 0u8 };
    r1 +% r2
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #650");
    let (asm, _, _) = aun_z80::compile_z80_sdasz80("issue650", &prog, CompileOptions::release())
        .expect("sdasz80 #650");
    let fn_start = asm
        .find("s5a_step_navel_beam:\n")
        .expect("s5a_step_navel_beam label");
    let fn_rest = &asm[fn_start..];
    let fn_end = fn_rest.find("\n\n").unwrap_or(fn_rest.len());
    let fn_asm = &fn_rest[..fn_end];
    assert!(
        !fn_asm.contains("push iy") && !fn_asm.contains("pop iy"),
        "issue #650: inlined struct helper must coalesce with loop pointer into one index register without push iy/pop ix:\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("ld a, 0(ix)") && fn_asm.contains("ld l, 7(ix)"),
        "issue #650: both helper and caller field loads must share (ix + d):\n{fn_asm}"
    );

    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("bin #650");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    // First call finds ball[1] rising -> 1; second call has flags=0x80 -> 0; total = 1.
    assert_eq!(cpu.a, 1u8);
}

#[test]
fn issue792_second_struct_ptr_promoted_to_iy_at_def_and_reuses_reloads() {
    let src = r#"
struct Body { x: i16, y: i16, vx: i16, vy: i16 }
struct Def { x: i16, y: i16, r: i16, k: i16 }

static mut BODIES: [Body; 2] = [Body { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16 }; 2];
const DEFS: [Def; 4] = [
    Def { x: 10i16, y: 20i16, r: 5i16, k: 3i16 },
    Def { x: 30i16, y: 40i16, r: 6i16, k: 4i16 },
    Def { x: 50i16, y: 60i16, r: 7i16, k: 5i16 },
    Def { x: 70i16, y: 80i16, r: 8i16, k: 6i16 },
];
static mut SEL: u8 = 0u8;

#[inline(never)]
fn hit(b: &mut Body, idx: u8) -> bool {
    let d: &Def = &DEFS[idx & 3u8];
    let dx: i16 = b.x -% d.x;
    let dy: i16 = b.y -% d.y;
    if dx +% dy > d.r {
        return false;
    }
    b.vx = b.vx +% d.k;
    b.vy = b.vy -% d.k;
    b.x = d.x +% d.r;
    true
}

pub fn main() {
    BODIES[0u8].x = 12i16;
    BODIES[0u8].y = 21i16;
    BODIES[0u8].vx = 100i16;
    BODIES[0u8].vy = 200i16;
    let i: u8 = SEL;
    let _ = hit(&mut BODIES[1u8], i);
    if hit(&mut BODIES[0u8], i) {
        SEL = 1u8;
    }
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #792");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #792");
    let hit_asm = out
        .asm_listing
        .split("\nmain:")
        .next()
        .unwrap_or(&out.asm_listing);
    assert!(
        hit_asm.contains("ld iy, DEFS\n    add iy, de")
            || hit_asm.contains("ld de, DEFS\n    add hl, de\n    push hl\n    pop iy"),
        "issue #792: second struct pointer `d` must promote to IY at its definition in entry block:\n{hit_asm}"
    );
    assert!(
        !hit_asm.contains("ld de, 0x0002") && !hit_asm.contains("ld de, 0x0004"),
        "issue #792: earlier blocks must not spill `d` to RAM + add field offsets in HL:\n{hit_asm}"
    );
    assert_eq!(
        hit_asm.matches("ld e, (iy + 6)").count(),
        1,
        "issue #792: repeated `(iy + 6)` load in straight-line block must reuse DE:\n{hit_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let sel_addr = out.symbols["SEL"] as usize;
    let bodies_addr = out.symbols["BODIES"] as usize;
    assert_eq!(cpu.ram[sel_addr], 1);
    assert_eq!(
        i16::from_le_bytes([cpu.ram[bodies_addr], cpu.ram[bodies_addr + 1]]),
        15
    );
    assert_eq!(
        i16::from_le_bytes([cpu.ram[bodies_addr + 4], cpu.ram[bodies_addr + 5]]),
        103
    );
    assert_eq!(
        i16::from_le_bytes([cpu.ram[bodies_addr + 6], cpu.ram[bodies_addr + 7]]),
        197
    );
}

#[test]
fn issue799_iy_16bit_field_loads_directly_into_de_without_push_pop_hl() {
    let src = r#"
struct E { c: q8_8, s: q8_8 }
const LUT: [E; 2] = [E { c: 1.0, s: 0.5 }, E { c: 0.25, s: 2.0 }];
struct Ball { x: q8_8, y: q8_8 }

#[fixed_rounding(trunc)]
fn qmul(a: q8_8, b: q8_8) -> q8_8 { a *% b }

#[inline(never)]
fn proj(b: &mut Ball, i: u8, px: q8_8) -> q8_8 {
    let e: &E = &LUT[i & 1u8];
    qmul(b.x -% px, e.c) +% qmul(b.y -% 3.0, e.s)
}

static mut B: Ball = Ball { x: 1.0, y: 2.0 };
static mut B2: Ball = Ball { x: 1.0, y: 2.0 };
static mut R: q8_8 = 0.0;
static mut R2: q8_8 = 0.0;
static mut I: u8 = 0u8;
static mut P: q8_8 = 0.5;

pub fn main() {
    R2 = proj(&mut B2, I, P);
    R = proj(&mut B, I, P);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #799");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #799");
    let proj_asm = out
        .asm_listing
        .split("\nmain:")
        .next()
        .unwrap_or(&out.asm_listing);
    let direct_de_iy = proj_asm.contains("ld e, (iy + 0)\n    ld d, (iy + 1)")
        && proj_asm.contains("ld e, (iy + 2)\n    ld d, (iy + 3)")
        && !proj_asm.contains("ld l, (iy +")
        && !proj_asm.contains("ld h, (iy +");
    let direct_de_ix = proj_asm.contains("ld e, (ix + 0)\n    ld d, (ix + 1)")
        && proj_asm.contains("ld e, (ix + 2)\n    ld d, (ix + 3)")
        && !proj_asm.contains("ld l, (ix +")
        && !proj_asm.contains("ld h, (ix +");
    assert!(
        direct_de_iy || direct_de_ix,
        "issue #799: 16-bit indexed fields must load directly into DE without bouncing through HL:\n{proj_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let r_addr = out.symbols["R"] as usize;
    // (1.0 - 0.5) * 1.0 + (2.0 - 3.0) * 0.5 = 0.5 - 0.5 = 0.0
    assert_eq!(
        i16::from_le_bytes([cpu.ram[r_addr], cpu.ram[r_addr + 1]]),
        0
    );
}
