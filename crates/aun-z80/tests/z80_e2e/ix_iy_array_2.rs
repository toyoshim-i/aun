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
fn z80_e2e_issue74_second_struct_ptr_in_iy_loop_and_cross_block() {
    let src = r#"
        struct Ball { x: i16, y: i16, x_px: u8, y_px: u16, pad: [u8; 26] }
        struct Seg { min_x: u8, max_x: u8, min_y: u16, nx: i16, pad: [u8; 6] }
        struct Target { tag: u8, pad0: [u8; 5], x_px: u8, y_px: u16, r_px: u8, score: u16 }

        static mut BALLS: [Ball; 3] = [Ball { x: 0i16, y: 0i16, x_px: 0u8, y_px: 0u16, pad: [0u8; 26] }; 3];
        const SEGS: [Seg; 4] = [
            Seg { min_x: 10u8, max_x: 50u8, min_y: 20u16, nx: 3i16, pad: [0u8; 6] },
            Seg { min_x: 60u8, max_x: 90u8, min_y: 10u16, nx: 5i16, pad: [0u8; 6] },
            Seg { min_x: 10u8, max_x: 80u8, min_y: 5u16, nx: 7i16, pad: [0u8; 6] },
            Seg { min_x: 0u8, max_x: 200u8, min_y: 100u16, nx: 11i16, pad: [0u8; 6] },
        ];
        const TARGETS: [Target; 4] = [
            Target { tag: 1u8, pad0: [0u8; 5], x_px: 20u8, y_px: 30u16, r_px: 6u8, score: 100u16 },
            Target { tag: 2u8, pad0: [0u8; 5], x_px: 40u8, y_px: 50u16, r_px: 8u8, score: 250u16 },
            Target { tag: 3u8, pad0: [0u8; 5], x_px: 60u8, y_px: 70u16, r_px: 4u8, score: 500u16 },
            Target { tag: 4u8, pad0: [0u8; 5], x_px: 80u8, y_px: 90u16, r_px: 5u8, score: 900u16 },
        ];

        pub fn init_ball(bi: u16, x: i16, x_px: u8, y_px: u16) {
            BALLS[bi].x = x;
            BALLS[bi].x_px = x_px;
            BALLS[bi].y_px = y_px;
        }

        // Case 1 (#74): Ball in IX + ROM wall table in IY across loop (no outer IX spill / double push ix).
        pub fn loop_e(bi: u16) -> i16 {
            let bx: u8 = BALLS[bi].x_px;
            let by: u16 = BALLS[bi].y_px;
            for wi in 0u16..4u16 {
                if bx < SEGS[wi].min_x || bx > SEGS[wi].max_x || by < SEGS[wi].min_y {
                    continue;
                }
                BALLS[bi].x = BALLS[bi].x +% SEGS[wi].nx;
            }
            BALLS[bi].x
        }

        // Case 2 (#74): Ball in IX + ROM target element in IY across branches (no loop).
        pub fn check_target_hit(bi: u16, ti: u16) -> u16 {
            let bx: u8 = BALLS[bi].x_px;
            let by: u16 = BALLS[bi].y_px;
            let tx: u8 = TARGETS[ti].x_px;
            let r: u8 = TARGETS[ti].r_px;
            if bx < tx {
                if tx -% bx > r { return 0u16; }
            } else {
                if bx -% tx > r { return 0u16; }
            }
            let ty: u16 = TARGETS[ti].y_px;
            if by < ty {
                if ty -% by > (r as u16) { return 0u16; }
            }
            BALLS[bi].x = BALLS[bi].x +% (TARGETS[ti].score as i16);
            TARGETS[ti].score
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release");
    let slice_fn = |name: &str| {
        let marker = format!("{name}:\n");
        let rest = out
            .asm_listing
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
        rest.split("\n\n").next().unwrap_or(rest).to_string()
    };

    let loop_e_body = slice_fn("loop_e");
    assert!(
        loop_e_body.contains("push iy")
            && loop_e_body.contains("ld iy, SEGS")
            && loop_e_body.contains("(iy +")
            && !loop_e_body.contains(", ix"),
        "loop_e must keep Ball in IX and SEGS in IY with no outer IX spill:\n{loop_e_body}"
    );
    assert_eq!(
        loop_e_body.matches("push ix").count(),
        1,
        "loop_e must not double-push IX:\n{loop_e_body}"
    );

    let hit_body = slice_fn("check_target_hit");
    assert!(
        hit_body.contains("push iy") && hit_body.contains("(iy +"),
        "check_target_hit must keep TARGETS[ti] in IY across branches:\n{hit_body}"
    );

    // Execute both functions on Z80 emulator to verify exact semantics.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    // init_ball(1, 100, 22, 30)
    let init_addr = out.symbols["init_ball"];
    // Call loop_e(1) and check_target_hit(1, 0) via direct RAM init or call.
    // Use stack args for init_ball(bi=1 in HL, x=100 in DE, x_px=22, y_px=30).
    let balls_addr = out.globals.iter().find(|g| g.name == "BALLS").unwrap().addr;
    let b1 = balls_addr + 33;
    cpu.write16(b1, 100);
    cpu.write8(b1 + 4, 22); // x_px
    cpu.write16(b1 + 5, 30); // y_px
    let _ = init_addr;

    cpu.call(&mut hal, out.symbols["loop_e"], 1, 100_000);
    // Matches SEGS[0] (+3) and SEGS[2] (+7) => 100 + 3 + 7 = 110.
    assert_eq!(cpu.hl(), 110);

    cpu.set_de(0);
    cpu.call(&mut hal, out.symbols["check_target_hit"], 1, 100_000);
    // bx=22, tx=20, r=6 (|22-20|<=6), by=30, ty=30 => hit! score=100, x=210.
    assert_eq!(cpu.hl(), 100);
    assert_eq!(cpu.read16(b1), 210);
}

#[test]
fn z80_e2e_slice_params_are_split_into_registers() {
    let src = format!(
        r#"
        static mut OUT: [u8; 8] = [0u8; 8];
        const LONG: [u8; 300] = [3u8; 300];

        #[inline(never)]
        fn sum_at(base: u8, s: &const [u8]) -> u16 {{
            let mut sum: u16 = base as u16;
            let mut i: u16 = 0u16;
            while i < s.len() {{
                sum = sum +% (s[i] as u16);
                i = i +% 1u16;
            }}
            sum
        }}

        #[inline(never)]
        fn forward(s: &const [u8], extra: u8) -> u16 {{
            sum_at(extra, s) +% s.len()
        }}

        #[inline(never)]
        fn wide(s: &const [u8]) -> u16 {{
            sum_at(0u8, s)
        }}

        #[inline(never)]
        fn fill(dst: &mut [u8], v: u8) {{
            let mut i: u16 = 0u16;
            while i < dst.len() {{
                dst[i] = v +% (i as u8);
                i = i +% 1u16;
            }}
        }}

        #[inline(never)]
        fn late(a: u8, b: u8, c: u8, s: &const [u8], d: u8) -> u16 {{
            sum_at(a +% b +% c, s) +% (d as u16)
        }}

        struct Holder {{
            text: &const [u8],
        }}

        #[inline(never)]
        pub fn public_len(s: &const [u8]) -> u16 {{
            s.len()
        }}

        #[inline(never)]
        fn identity(s: &const [u8]) -> &const [u8] {{
            s
        }}

        #[inline(never)]
        fn rebuilt(s: &const [u8]) -> u16 {{
            let h: Holder = Holder {{ text: s }};
            public_len(s) +% sum_at(0u8, h.text) +% sum_at(0u8, identity(s))
        }}

        pub fn run(seed: u8) -> u16 {{
            fill(&mut OUT, seed);
            let chosen: &const [u8] = if seed > 4u8 {{ b"{long}" }} else {{ b"xy" }};
            let mut acc: u16 = forward(b"ABC", seed) +% forward(b"", 7u8);
            acc = acc +% wide(&LONG) +% sum_at(1u8, chosen);
            acc = acc +% late(seed, 2u8, 3u8, b"hi", seed);
            acc = acc +% rebuilt(b"MN");
            acc +% sum_at(seed, &OUT)
        }}
    "#,
        long = "z".repeat(40)
    );
    let sum = |s: &[u8]| s.iter().map(|&b| u16::from(b)).sum::<u16>();
    let expected = |seed: u8| {
        let out: Vec<u8> = (0..8).map(|i| seed.wrapping_add(i)).collect();
        let chosen = if seed > 4 {
            "z".repeat(40)
        } else {
            "xy".into()
        };
        let forward = u16::from(seed) + sum(b"ABC") + 3 + 7;
        let late = u16::from(seed.wrapping_add(5)) + sum(b"hi") + u16::from(seed);
        forward
            + 900
            + 1
            + sum(chosen.as_bytes())
            + late
            + 2
            + 2 * sum(b"MN")
            + u16::from(seed)
            + sum(&out)
    };
    for (tag, opts) in [
        ("slice_rel", CompileOptions::release()),
        ("slice_dbg", CompileOptions::default()),
    ] {
        let (sdas, got) = run_seeds(tag, &src, opts, &[0, 9, 250]);
        assert_eq!(got, [expected(0), expected(9), expected(250)], "{tag}");
        // `forward(b"ABC", seed)`: pointer in HL, 8-bit length in E.
        assert!(sdas.contains("ld e, #0x03"), "{tag}:\n{sdas}");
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
                assert!(body.contains("add ix, de"), "{name}:\n{body}");
            }
        }
    }
}

#[test]
fn z80_e2e_issue123_4byte_ix_iy_disp_124_and_125() {
    let src = r#"
        struct Big128 {
            pad: [u8; 124],
            val: u32,
        }
        struct ArrAt125 {
            pad: u8,
            arr: [u32; 32],
            tail_u8: u8,
        }
        struct OuterBox {
            acc: u32,
            px: u8,
            py: u16,
        }
        struct Pad125Val {
            pad: [u8; 125],
            val: u32,
        }
        static mut BIGS: [Big128; 2] = [
            Big128 { pad: [0u8; 124], val: 0x11223344u32 },
            Big128 { pad: [0u8; 124], val: 0x55667788u32 },
        ];
        static mut OUTERS: [OuterBox; 2] = [
            OuterBox { acc: 0u32, px: 1u8, py: 2u16 },
            OuterBox { acc: 0u32, px: 3u8, py: 4u16 },
        ];
        static mut ARR_ITEM: ArrAt125 = ArrAt125 { pad: 7u8, arr: [0u32; 32], tail_u8: 9u8 };
        static mut INNER_125: [Pad125Val; 2] = [
            Pad125Val { pad: [10u8; 125], val: 100u32 },
            Pad125Val { pad: [12u8; 125], val: 200u32 },
        ];
        static mut OUT_A: u32;
        static mut OUT_B: u32;
        static mut OUT_C: u32;
        static mut OUT_D: u32;

        #[inline(never)]
        fn bump_param_arr125(s: &mut ArrAt125, delta: u32) -> u32 {
            // `s` is promoted to IX; `s.arr` has disp=1, `s.arr[31]` folds to disp=125!
            let cur: u32 = s.arr[31u16];
            let next: u32 = cur +% delta;
            s.arr[31u16] = next;
            s.pad = s.pad +% 1u8;
            s.arr[0u16] = s.arr[0u16] +% 1u32;
            s.arr[31u16]
        }

        #[inline(never)]
        fn inner_iy_and_outer_ix(bi: u16, add_v: u32) -> u32 {
            // `OUTERS[bi]` hoisted to IX; `BIGS[j]` promoted to IY with 4-byte `val` at disp=124.
            let p_init: u8 = OUTERS[bi].px;
            let py_init: u16 = OUTERS[bi].py;
            for j in 0u16..2u16 {
                BIGS[j].val = BIGS[j].val +% add_v;
                OUTERS[bi].acc =
                    OUTERS[bi].acc +% BIGS[j].val +% (BIGS[j].pad[0u16] as u32);
                BIGS[j].pad[0u16] = BIGS[j].pad[0u16] +% 1u8;
            }
            OUTERS[bi].px = p_init +% 1u8;
            OUTERS[bi].py = py_init +% 1u16;
            OUTERS[bi].acc
        }

        #[inline(never)]
        fn inner_iy_disp125(bi: u16, delta: u32) -> u32 {
            // `OUTERS[bi]` hoisted to IX; `INNER_125[j]` promoted to IY with 4-byte `val` at disp=125.
            let p_init: u8 = OUTERS[bi].px;
            let py_init: u16 = OUTERS[bi].py;
            for j in 0u16..2u16 {
                INNER_125[j].val = INNER_125[j].val +% delta;
                OUTERS[bi].acc =
                    OUTERS[bi].acc +% INNER_125[j].val +% (INNER_125[j].pad[0u16] as u32);
                INNER_125[j].pad[0u16] = INNER_125[j].pad[0u16] +% 1u8;
            }
            OUTERS[bi].px = p_init +% 1u8;
            OUTERS[bi].py = py_init +% 1u16;
            OUTERS[bi].acc
        }

        pub fn main() {
            ARR_ITEM.arr[31u16] = 0x12345678u32;
            OUT_A = bump_param_arr125(&mut ARR_ITEM, 0x01020304u32);
            OUT_B = ARR_ITEM.arr[31u16];
            OUTERS[0u16].acc = 10u32;
            OUTERS[1u16].acc = 20u32;
            OUT_C = inner_iy_and_outer_ix(0u16, 1u32) ^ inner_iy_and_outer_ix(1u16, 1u32);
            OUT_D = inner_iy_disp125(0u16, 5u32);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        let slice_fn = |name: &str| -> String {
            let marker = format!("{name}:\n");
            let rest = out
                .asm_listing
                .split(&marker)
                .nth(1)
                .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
            rest.split("\n\n").next().unwrap_or(rest).to_string()
        };
        assert!(
            !out.asm_listing.contains("128)"),
            "[{mode}] displacement must never wrap to -128:\n{}",
            out.asm_listing
        );
        for fname in ["bump_param_arr125", "inner_iy_disp125"] {
            let body = slice_fn(fname);
            assert!(
                !body.contains("(ix + 125)") && !body.contains("(iy + 125)"),
                "[{mode}] {fname} must fall back to HL instead of (ix/iy + 125):\n{body}"
            );
        }
        if mode == "release" {
            let iy124_fn = slice_fn("inner_iy_and_outer_ix");
            assert!(
                iy124_fn.contains("(iy + 127)") && iy124_fn.contains("(iy + 124)"),
                "[release] inner_iy_and_outer_ix should use IY at disp=124..127:\n{iy124_fn}"
            );
            let iy125_fn = slice_fn("inner_iy_disp125");
            assert!(
                iy125_fn.contains("iy") && iy125_fn.contains("0x007D"),
                "[release] inner_iy_disp125 should use IY for small offsets and HL+0x007D fallback at disp=125:\n{iy125_fn}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let read32 = |cpu: &Z80, a: u16| {
            u32::from_le_bytes([
                cpu.read8(a),
                cpu.read8(a + 1),
                cpu.read8(a + 2),
                cpu.read8(a + 3),
            ])
        };
        cpu.call(&mut hal, out.code_origin, 0, 200_000);
        assert_eq!(read32(&cpu, addr("OUT_A")), 0x1336597Cu32, "[{mode}] OUT_A");
        assert_eq!(read32(&cpu, addr("OUT_B")), 0x1336597Cu32, "[{mode}] OUT_B");
        let sum0 = 10u32.wrapping_add(0x11223345).wrapping_add(0x55667789);
        let sum1 = 20u32
            .wrapping_add(0x11223346 + 1)
            .wrapping_add(0x5566778A + 1);
        assert_eq!(read32(&cpu, addr("OUT_C")), sum0 ^ sum1, "[{mode}] OUT_C");
        // OUT_D = sum0 + (100 + 5 + 10) + (200 + 5 + 12) = sum0 + 332
        assert_eq!(
            read32(&cpu, addr("OUT_D")),
            sum0.wrapping_add(332),
            "[{mode}] OUT_D"
        );
    }
}

#[test]
fn z80_e2e_issue127_scan_loops_avoid_unnecessary_ix_promotion() {
    let src = r#"
        struct Line { active: u8, x: u8, y: u8, len: u8, pat: u8 }
        static mut LINES: [Line; 4] = [Line { active: 0u8, x: 0u8, y: 0u8, len: 0u8, pat: 0u8 }; 4];
        static mut MASK: u8 = 0u8;

        #[inline(never)]
        fn toggle(idx: u8) {
            MASK = MASK | (1u8 << idx);
        }

        pub fn clear_lines() {
            for i in 0u8..4u8 {
                if LINES[i].active != 0u8 {
                    toggle(i);
                    LINES[i].active = 0u8;
                }
            }
        }

        struct Sh { act: [u8; 4], x: [i16; 4], y: [i16; 4] }
        static mut ST: Sh = Sh { act: [0u8; 4], x: [0i16; 4], y: [0i16; 4] };

        #[inline(never)]
        pub fn spawn(x: i16, y: i16, parried: bool, clr: u8) {
            for i in 0u8..4u8 {
                if ST.act[i] == 0u8 {
                    let mut flags: u8 = 0x01u8 | ((clr & 0x07u8) << 4u8);
                    if parried { flags = flags | 0x02u8; }
                    ST.act[i] = flags;
                    ST.x[i] = x;
                    ST.y[i] = y;
                    return;
                }
            }
        }

        pub fn run_spawn() {
            spawn(120i16, -40i16, true, 5u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release");
    let slice_fn = |name: &str| {
        let marker = format!("\n{name}:\n");
        out.asm_listing
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name}"))
            .split("\n\n")
            .next()
            .unwrap()
            .to_string()
    };
    let cl = slice_fn("clear_lines");
    assert!(
        !cl.contains("push ix") && !cl.contains("ld b, 0x00"),
        "clear_lines should keep HL without IX plumbing or dead ld b, 0:\n{cl}"
    );
    assert!(
        ((cl.contains("push hl") && cl.contains("pop hl")) || cl.contains("exx"))
            && cl.contains("ld (hl), 0x00"),
        "clear_lines should preserve HL across call (stack or shadow bank) and write (hl):\n{cl}"
    );
    let mut no_shadow = CompileOptions::release();
    no_shadow.no_shadow_regs = true;
    let out_ns = aun_z80::compile_z80_with_options(&prog, &[], no_shadow)
        .expect("z80 release --no-shadow-regs");
    let cl_ns = out_ns
        .asm_listing
        .split("\nclear_lines:\n")
        .nth(1)
        .expect("missing clear_lines in --no-shadow-regs")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !cl_ns.contains("push ix")
            && cl_ns.contains("push hl")
            && cl_ns.contains("pop hl")
            && cl_ns.contains("ld (hl), 0x00"),
        "--no-shadow-regs clear_lines should save HL on stack around call and write (hl):\n{cl_ns}"
    );
    let sp = slice_fn("spawn");
    assert!(
        !sp.contains("push ix")
            && !sp.contains("ld b, 0x00")
            && (sp.contains("ld (hl), a")
                || sp.contains("ld (hl), b")
                || sp.contains("ld (de), a")),
        "spawn should keep direct pointer without IX plumbing:\n{sp}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    // Mark LINES[1] and LINES[3] active.
    cpu.write8(addr("LINES") + 5, 1);
    cpu.write8(addr("LINES") + 15, 1);
    cpu.call(&mut hal, out.symbols["clear_lines"], 0, 20_000);
    assert_eq!(cpu.read8(addr("MASK")), 0b1010);
    for i in 0..4u16 {
        assert_eq!(cpu.read8(addr("LINES") + i * 5), 0);
    }
    // Pre-fill ST.act[0] = 1 so spawn picks slot 1.
    cpu.write8(addr("ST"), 1);
    cpu.call(&mut hal, out.symbols["run_spawn"], 0, 20_000);
    assert_eq!(cpu.read8(addr("ST") + 1), 0x53);
    assert_eq!(
        u16::from_le_bytes([cpu.read8(addr("ST") + 4 + 2), cpu.read8(addr("ST") + 4 + 3)]),
        120
    );
    assert_eq!(
        u16::from_le_bytes([
            cpu.read8(addr("ST") + 12 + 2),
            cpu.read8(addr("ST") + 12 + 3)
        ]),
        (-40i16) as u16
    );
}

#[test]
fn z80_e2e_issue124_collide_walls_loop_carried_ptr_in_iy() {
    let src = r#"
        struct Orb { x: i16, y: i16, vx: i16, vy: i16, x_px: u8, y_px: u16 }
        struct Seg {
            x1: i16, y1: i16, x2: i16, y2: i16,
            dx: i16, dy: i16, nx: i16, ny: i16,
            min_x: u8, max_x: u8, min_y: u16, max_y: u16,
            kind: u8,
        }
        const SEGS: [Seg; 4] = [
            Seg { x1: 10i16, y1: 10i16, x2: 50i16, y2: 50i16, dx: 40i16, dy: 40i16, nx: 3i16, ny: -2i16, min_x: 5u8, max_x: 80u8, min_y: 5u16, max_y: 120u16, kind: 1u8 },
            Seg { x1: 20i16, y1: 20i16, x2: 60i16, y2: 60i16, dx: 40i16, dy: 40i16, nx: 7i16, ny: 4i16, min_x: 5u8, max_x: 80u8, min_y: 5u16, max_y: 120u16, kind: 2u8 },
            Seg { x1: 30i16, y1: 30i16, x2: 70i16, y2: 70i16, dx: 40i16, dy: 40i16, nx: -5i16, ny: 6i16, min_x: 90u8, max_x: 120u8, min_y: 5u16, max_y: 120u16, kind: 1u8 },
            Seg { x1: 15i16, y1: 15i16, x2: 55i16, y2: 55i16, dx: 40i16, dy: 40i16, nx: 11i16, ny: -3i16, min_x: 5u8, max_x: 80u8, min_y: 5u16, max_y: 120u16, kind: 2u8 },
        ];
        static mut ORBS: [Orb; 2] = [
            Orb { x: 25i16, y: 25i16, vx: 0i16, vy: 0i16, x_px: 40u8, y_px: 40u16 },
            Orb { x: 25i16, y: 25i16, vx: 0i16, vy: 0i16, x_px: 40u8, y_px: 40u16 },
        ];
        static mut HITS: u16 = 0u16;

        #[inline(never)]
        fn nudge(orb: &mut Orb, seg: &Seg) {
            orb.vx = orb.vx +% seg.nx;
            orb.vy = orb.vy +% seg.ny;
            HITS = HITS +% (seg.kind as u16);
        }

        #[inline(never)]
        fn collide_ref(orb: &mut Orb, ws: u16, we: u16) {
            let bx_px: u8 = orb.x_px;
            let by_px: u16 = orb.y_px;
            for wi in ws..we {
                if bx_px < SEGS[wi].min_x || bx_px > SEGS[wi].max_x || by_px < SEGS[wi].min_y || by_px > SEGS[wi].max_y {
                    continue;
                }
                orb.x = orb.x +% SEGS[wi].nx;
                orb.y = orb.y +% SEGS[wi].ny;
                if SEGS[wi].kind == 2u8 {
                    nudge(orb, &SEGS[wi]);
                }
                HITS = HITS +% (SEGS[wi].kind as u16);
            }
        }

        pub fn run(ws: u16) -> u16 {
            HITS = 0u16;
            collide_ref(if ws == 99u16 { &mut ORBS[1] } else { &mut ORBS[0] }, ws, 4u16);
            (ORBS[0].x as u16) +% (ORBS[0].vx as u16) +% HITS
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
                .split("collide_ref:\n")
                .nth(1)
                .expect("collide_ref")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                body.contains("push iy")
                    && body.contains("add iy, de")
                    && body.contains("(iy + 20)")
                    && body.contains("(iy + 22)"),
                "collide_ref should promote loop-carried wall pointer to IY:\n{body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        // ws=0: seg0 (x+=3, HITS+=1), seg1 (x+=7, vx+=7, HITS+=4), seg2 skip, seg3 (x+=11, vx+=11, HITS+=4)
        // x = 25 + 3 + 7 + 11 = 46, vx = 7 + 11 = 18, HITS = 1 + 4 + 4 = 9 => 73
        cpu.call(&mut hal, out.symbols["run"], 0, 50_000);
        assert_eq!(cpu.hl(), 73, "[{mode}]");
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
fn z80_e2e_issue168_array_equality_compares_contents_in_interp_and_z80() {
    let src = r#"
        static mut M: [u8; 4] = [0x42u8, 0x38u8, 0x38u8, 0x54u8];
        static mut BIG_A: [u8; 12] = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8];
        static mut BIG_B: [u8; 12] = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8];

        #[inline(never)]
        fn check_lit() -> u8 {
            if M == [0x42u8, 0x38u8, 0x38u8, 0x54u8] { 1u8 } else { 0u8 }
        }

        #[inline(never)]
        fn check_ne() -> u8 {
            if M != [0x42u8, 0x38u8, 0x38u8, 0x00u8] { 1u8 } else { 0u8 }
        }

        #[inline(never)]
        fn check_big() -> u8 {
            if BIG_A == BIG_B { 1u8 } else { 0u8 }
        }

        pub fn main() -> u16 {
            let mut r: u8 = 0u8;
            if check_lit() == 1u8 { r = r | 1u8; }
            if check_ne() == 1u8 { r = r | 2u8; }
            if check_big() == 1u8 { r = r | 4u8; }
            M[2] = 0x99u8;
            if check_lit() == 0u8 { r = r | 8u8; }
            BIG_B[11] = 99u8;
            if check_big() == 0u8 { r = r | 16u8; }
            let eq_val: bool = M == [0x42u8, 0x38u8, 0x99u8, 0x54u8];
            if eq_val { r = r | 32u8; }
            r as u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");

    // Verify Z80 execution in debug and release.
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
            assert!(cpu.steps < 50_000, "Z80 timeout on #168 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(
            cpu.hl(),
            63,
            "Z80 mismatch on #168 ({label}):\n{}",
            out.asm_listing
        );
    }
}

#[test]
fn z80_e2e_issue115_subslice_const_fold_and_runtime() {
    let src = r#"
        const MSG: [u8; 8] = [72u8, 69u8, 76u8, 76u8, 79u8, 33u8, 33u8, 0u8];
        static mut BUF: [u8; 6];

        #[inline(never)]
        fn sum(s: &const [u8]) -> u16 {
            let mut acc: u16 = 0u16;
            let n: u8 = s.len() as u8;
            for i in 0u8..n {
                acc = acc +% (s[i as u16] as u16);
            }
            acc
        }

        #[inline(never)]
        fn fill(s: &mut [u8], v: u8) {
            let n: u8 = s.len() as u8;
            for i in 0u8..n {
                s[i as u16] = v;
            }
        }

        pub fn main() -> u16 {
            let a: u16 = sum(&MSG[2..5]);      // 76 + 76 + 79 = 231
            let b: u16 = sum(&MSG[..2]);       // 72 + 69 = 141
            let c: u16 = sum(&MSG[5..]);       // 33 + 33 + 0 = 66
            let sub: &const [u8] = &MSG[1..6];
            let d: u16 = sum(&sub[1..4]);      // 76 + 76 + 79 = 231
            fill(&mut BUF[1..4], 5u8);
            let e: u16 = (BUF[0] as u16) +% (BUF[1] as u16) +% (BUF[3] as u16) +% (BUF[4] as u16); // 10
            a +% b +% c +% d +% e              // 231 + 141 + 66 + 231 + 10 = 679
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
        if label == "release" {
            // Constant sub-slice `&MSG[2..5]` folds to `MSG + 2`.
            assert!(
                out.asm_listing.contains("MSG + 2"),
                "expected constant sub-slice `&MSG[2..5]` to fold to `MSG + 2`:\n{}",
                out.asm_listing
            );
        }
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
            assert!(cpu.steps < 50_000, "Z80 timeout on #115 ({label})");
            cpu.step(&mut hal);
        }
        assert_eq!(
            cpu.hl(),
            679,
            "Z80 mismatch on #115 ({label}):\n{}",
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
fn z80_e2e_issue103_soa_pool_aligned_field_arrays() {
    let src = r#"
        struct Bullet {
            x: u8,
            y: u8,
            vx: u8,
        }

        #[layout(soa)] #[align(256)]
        static mut BULLETS: Pool<Bullet, 8>;

        pub fn main() -> u16 {
            let h0: Handle<Bullet> = BULLETS.alloc_or_panic(Bullet { x: 10u8, y: 20u8, vx: 3u8 });
            let h1: Handle<Bullet> = BULLETS.alloc_or_panic(Bullet { x: 40u8, y: 50u8, vx: 5u8 });
            for b in BULLETS.iter_mut() {
                b.x = b.x +% b.vx;
            }
            BULLETS.get_mut(h0).y = 77u8;
            let a: u8 = BULLETS.get(h0).x +% BULLETS.get(h0).y; // 13 + 77 = 90 (0x5A)
            BULLETS.free(h0);
            let mut bsum: u8 = 0u8;
            for h in BULLETS.iter_handles() {
                bsum = bsum +% BULLETS.get(h).x; // 45 (0x2D)
            }
            ((a as u16) << 8u16) | (bsum as u16)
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
    // Verify per-field arrays exist and are 256-byte aligned!
    for fname in ["__soa_BULLETS_x", "__soa_BULLETS_y", "__soa_BULLETS_vx"] {
        let g = out
            .globals
            .iter()
            .find(|g| g.name == fname)
            .unwrap_or_else(|| panic!("missing SoA field global `{fname}`"));
        assert_eq!(
            g.addr & 0xFF,
            0,
            "SoA field global `{fname}` at 0x{:04X} must be 256-byte aligned",
            g.addr
        );
    }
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
            "Z80 timeout on #103:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x5A2D,
        "Z80 mismatch on #103:\n{}",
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
fn z80_e2e_issue185_soa_struct_arrays_share_single_ix_base() {
    let src = r#"
        pub struct Proj {
            kind: [u8; 6],
            st: [u8; 6],
            tmr: [u8; 6],
            sx: [u8; 6],
            sy: [u8; 6],
            vx: [i8; 6],
            vy: [i8; 6],
        }
        static mut P: Proj = Proj {
            kind: [1u8, 0u8, 1u8, 1u8, 0u8, 0u8],
            st: [1u8, 0u8, 0u8, 1u8, 0u8, 0u8],
            tmr: [10u8, 0u8, 20u8, 30u8, 0u8, 0u8],
            sx: [50u8, 0u8, 15u8, 80u8, 0u8, 0u8],
            sy: [95u8, 0u8, 40u8, 98u8, 0u8, 0u8],
            vx: [3i8, 0i8, 2i8, -2i8, 0i8, 0i8],
            vy: [2i8, 0i8, 1i8, 5i8, 0i8, 0i8],
        };
        static mut HIT_MASK: u8 = 0u8;

        #[inline(never)]
        fn hit(pi: u8) {
            HIT_MASK = HIT_MASK | (1u8 << pi);
        }

        #[inline(never)]
        pub fn step() {
            for pi in 0u8..6u8 {
                let kind: u8 = P.kind[pi];
                if kind == 0u8 { continue; }
                let mut sx: u8 = P.sx[pi];
                let mut sy: u8 = P.sy[pi];
                let vx: i8 = P.vx[pi];
                let vy: i8 = P.vy[pi];
                if P.st[pi] == 1u8 { P.tmr[pi] = P.tmr[pi] +% 1u8; }
                sx = sx +% (vx as u8);
                sy = sy +% (vy as u8);
                if (sx -% 20u8) > 228u8 { P.kind[pi] = 0u8; continue; }
                P.sx[pi] = sx;
                P.sy[pi] = sy;
                if sy > 100u8 { hit(pi); }
            }
        }

        pub fn main() -> u8 {
            step();
            // slot 0: kind=1, st=1 -> tmr=11, sx=53, sy=97 (<=100, no hit)
            if P.tmr[0] != 11u8 { return 1u8; }
            if P.sx[0] != 53u8 { return 2u8; }
            if P.sy[0] != 97u8 { return 3u8; }
            // slot 2: kind=1, st=0 -> tmr=20, sx=17 -> (17 -% 20) = 253 > 228 -> kind=0, sx unchanged
            if P.kind[2] != 0u8 { return 4u8; }
            if P.sx[2] != 15u8 { return 5u8; }
            // slot 3: kind=1, st=1 -> tmr=31, sx=78, sy=103 (>100 -> hit(3))
            if P.tmr[3] != 31u8 { return 6u8; }
            if P.sx[3] != 78u8 { return 7u8; }
            if P.sy[3] != 103u8 { return 8u8; }
            if HIT_MASK != 8u8 { return 9u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #185");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #185");

    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "step:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("step_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    assert!(
        fn_asm.contains("(ix + 0)")
            && fn_asm.contains("(ix + 6)")
            && fn_asm.contains("(ix + 12)")
            && fn_asm.contains("(ix + 18)")
            && fn_asm.contains("(ix + 24)")
            && fn_asm.contains("(ix + 30)")
            && fn_asm.contains("(ix + 36)")
            && fn_asm.contains("inc ix"),
        "issue #185: step must share a single IX base pointer with displacements and `inc ix`:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("add hl, de"),
        "issue #185: step must not recompute array element addresses with `add hl, de`:\n{fn_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #185");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #185 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue195_single_static_array_loop_uses_ptr_iv_and_djnz() {
    let src = r#"
        pub struct St { a: u8, cd: [u8; 3], flash: [u8; 5] }
        static mut ST: St = St {
            a: 9u8,
            cd: [0u8, 1u8, 5u8],
            flash: [0u8, 3u8, 0u8, 2u8, 1u8],
        };

        #[inline(never)]
        pub fn tick() {
            for bi in 0u8..3u8 {
                ST.cd[bi] = ST.cd[bi] -| 1u8;
            }
            for i in 0u8..5u8 {
                if ST.flash[i] > 0u8 { ST.flash[i] = ST.flash[i] -% 1u8; }
            }
        }

        pub fn main() -> u8 {
            tick();
            if ST.cd[0] != 0u8 { return 1u8; }
            if ST.cd[1] != 0u8 { return 2u8; }
            if ST.cd[2] != 4u8 { return 3u8; }
            if ST.flash[0] != 0u8 { return 4u8; }
            if ST.flash[1] != 2u8 { return 5u8; }
            if ST.flash[2] != 0u8 { return 6u8; }
            if ST.flash[3] != 1u8 { return 7u8; }
            if ST.flash[4] != 0u8 { return 8u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #195");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #195");

    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "tick:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("tick_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    assert_eq!(
        fn_asm.matches("djnz ").count(),
        2,
        "issue #195: both single-array constant-trip loops must use djnz:\n{fn_asm}"
    );
    assert!(
        !fn_asm.contains("add hl, de"),
        "issue #195: single-array loops must use a pointer IV instead of recomputing &ARR[i] with add hl, de:\n{fn_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #195");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #195 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue196_non_loop_mixed_size_sibling_arrays_share_ix() {
    let src = r#"
        pub struct Shuriken {
            act: [u8; 4],
            x: [i16; 4],
            y: [i16; 4],
            vx: [i16; 4],
            vy: [i16; 4],
        }
        static mut SH: Shuriken = Shuriken {
            act: [1u8, 0u8, 1u8, 0u8],
            x: [100i16, 0i16, 200i16, 0i16],
            y: [16000i16, 0i16, 17200i16, 0i16],
            vx: [28i16, 0i16, -64i16, 0i16],
            vy: [64i16, 0i16, 128i16, 0i16],
        };
        static mut HIT_CNT: u8 = 0u8;

        #[inline(never)]
        fn shr6(v: i16) -> i16 { v >> 6i16 }
        #[inline(never)]
        fn hit(_px: u8, _py: u16) -> u8 {
            HIT_CNT = HIT_CNT +% 1u8;
            1u8
        }

        #[inline(never)]
        pub fn step_one(si: u8) {
            let act: u8 = SH.act[si];
            if (act & 1u8) == 0u8 { return; }
            let sx: i16 = SH.x[si] + SH.vx[si];
            let sy: i16 = SH.y[si] + SH.vy[si];
            SH.x[si] = sx;
            SH.y[si] = sy;
            let px: u8 = if sx < 0i16 { 0u8 } else { shr6(sx) as u8 };
            let py: u16 = if sy < 0i16 { 0u16 } else { shr6(sy) as u16 };
            if py > 267u16 && hit(px, py) != 0u8 { SH.act[si] = 0u8; }
        }

        pub fn main() -> u8 {
            step_one(1u8); // inactive
            step_one(0u8); // x=128, y=16064 -> py=251 (<=267, no hit)
            step_one(2u8); // x=136, y=17328 -> py=270 (>267, hit -> act[2]=0)
            if SH.x[0] != 128i16 { return 1u8; }
            if SH.y[0] != 16064i16 { return 2u8; }
            if SH.act[0] != 1u8 { return 3u8; }
            if SH.x[2] != 136i16 { return 4u8; }
            if SH.y[2] != 17328i16 { return 5u8; }
            if SH.act[2] != 0u8 { return 6u8; }
            if HIT_CNT != 1u8 { return 7u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #196");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #196");

    let mut body = Vec::new();
    let mut in_fn = false;
    for line in out.asm_listing.lines() {
        if line == "step_one:" {
            in_fn = true;
            continue;
        }
        if in_fn {
            if !line.is_empty()
                && !line.starts_with(' ')
                && !line.starts_with("step_one_")
                && line.ends_with(':')
            {
                break;
            }
            body.push(line);
        }
    }
    let fn_asm = body.join("\n");
    assert!(
        fn_asm.contains("(ix + 0)")
            && fn_asm.contains("(ix + 8)")
            && fn_asm.contains("(ix + 16)")
            && fn_asm.contains("(ix + 24)"),
        "issue #196: step_one must coalesce sibling i16 arrays onto one IX base with displacements 0/8/16/24:\n{fn_asm}"
    );
    assert!(
        fn_asm.matches("add hl, hl").count() <= 1,
        "issue #196: step_one must compute si*2 at most once:\n{fn_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #196");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #196 runtime failed at step {}", cpu.a);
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
