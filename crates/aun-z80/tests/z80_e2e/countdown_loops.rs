//! Loop counters and derived induction variables.

use super::*;

#[test]
fn issue684_byte_cursor_hl_across_call_and_outer_countdown() {
    let p = aun_front::compile_str(
        0,
        r#"
        static mut N: u8 = 3u8;

        #[inline(never)]
        fn get() -> u8 {
            io_in(0x10u8)
        }

        #[inline(never)]
        pub fn load(dst0: u16, nsec: u8) {
            let mut dst: u16 = dst0;
            for _s in 0u8..nsec {
                for _b in 0u16..256u16 {
                    unsafe { mem_write_u8(dst, get()); }
                    dst = dst +% 1u16;
                }
            }
        }

        #[export("_main")]
        pub fn main() {
            load(0x8000u16, N);
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let body = slice_fn(&out.asm_listing, "load:", "\n_main:");
    assert!(
        !body.contains("ix"),
        "issue #684: load must demote byte cursor from IX to HL across HL-clean call:\n{body}"
    );
    let loop_body = &body[body.find("load_bb").expect("load loop")..];
    assert!(
        !loop_body.contains("__aun_ram"),
        "issue #684: load must count down nsec in a register without reloading bound inside loop:\n{body}"
    );
    assert!(
        body.contains("ld (hl), a") && body.contains("inc hl") && body.contains("djnz"),
        "issue #684: expected ld (hl), a; inc hl; djnz inner loop:\n{body}"
    );
}

#[test]
fn z80_e2e_issue73_constant_countdowns_use_a_byte_counter() {
    for n in [0u16, 1, 2, 4, 100, 254, 255, 256, 257, 600] {
        let src = format!(
            r#"
            static mut CALLS: u16;
            static mut PLAIN: u16;
            static mut NESTED: u16;
            #[inline(never)]
            fn tick() {{ CALLS = CALLS +% 1u16; }}
            #[inline(never)]
            fn with_call() {{ for i in 0u16..{n}u16 {{ tick(); }} }}
            #[inline(never)]
            fn without_call() {{ for i in 0u16..{n}u16 {{ PLAIN = PLAIN +% 3u16; }} }}
            #[inline(never)]
            fn nested() {{
                for i in 0u16..5u16 {{
                    for j in 0u16..{n}u16 {{ NESTED = NESTED +% 1u16; }}
                    tick();
                }}
            }}
            pub fn main() {{
                CALLS = 0u16;
                PLAIN = 0u16;
                NESTED = 0u16;
                with_call();
                without_call();
                nested();
            }}
        "#
        );
        let p = aun_front::compile_str(0, &src).expect("front");
        for (mode, opts) in [
            ("debug", CompileOptions::debug()),
            ("release", CompileOptions::release()),
        ] {
            let out = aun_z80::compile_z80_with_options(&p, &[], opts)
                .unwrap_or_else(|e| panic!("n={n} [{mode}]: {e}"));
            if mode == "release" && (1..=256).contains(&n) {
                let listing = &out.asm_listing;
                let body = &listing[listing.find("with_call:").expect("with_call")..];
                let body = &body[..body.find("\n\n").unwrap_or(body.len())];
                assert!(
                    !body.contains("dec bc"),
                    "n={n}: byte counter expected:\n{body}"
                );
                if n == 256 {
                    assert!(
                        body.contains("dec b") || body.contains("dec c") || body.contains("djnz"),
                        "256 iterations must use a byte counter too:\n{body}"
                    );
                    assert!(!body.contains("0x0100"), "encode 256 as zero:\n{body}");
                }
            }
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            cpu.call(&mut hal, out.symbols["main"], 0, 2_000_000);
            let read16 = |a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
            assert_eq!(read16(addr("CALLS")), n.wrapping_add(5), "n={n} [{mode}]");
            assert_eq!(read16(addr("PLAIN")), n.wrapping_mul(3), "n={n} [{mode}]");
            assert_eq!(read16(addr("NESTED")), n.wrapping_mul(5), "n={n} [{mode}]");
        }
    }
}

#[test]
fn z80_e2e_issue111_runtime_bound_countdowns_narrow_to_u8() {
    let src = r#"
        static mut BUF: [u8; 256] = [1u8; 256];

        pub fn sum_u8_len(n: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in 0u16..(n as u16) {
                acc = acc +% (BUF[i] as u16);
            }
            acc
        }

        pub fn sum_start_to_256(start: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in (start as u16)..256u16 {
                acc = acc +% (BUF[i] as u16);
            }
            acc
        }

        pub fn sum_range_u8(start: u8, end: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in (start as u16)..(end as u16) {
                acc = acc +% (BUF[i] as u16);
            }
            acc
        }

        pub fn count_unbounded_u16(n: u16) -> u16 {
            let mut acc: u16 = 0u16;
            for _i in 0u16..n {
                acc = acc +% 1u16;
            }
            acc
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let is_release = opts.release;
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
        let slice_fn = |name: &str| {
            let marker = format!("{name}:\n");
            let rest = out
                .asm_listing
                .split(&marker)
                .nth(1)
                .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
            rest.split("\n\n").next().unwrap_or(rest).to_string()
        };

        if is_release {
            for name in ["sum_u8_len", "sum_start_to_256", "sum_range_u8"] {
                let body = slice_fn(name);
                assert!(
                    !body.contains("dec bc") && !body.contains("inc bc") && body.contains("djnz "),
                    "{name} should OSR and narrow runtime countdown to djnz:\n{body}"
                );
            }
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        // Initialize BUF[0..256] = 1
        let buf_addr = out.globals.iter().find(|g| g.name == "BUF").unwrap().addr;
        for k in 0..256u16 {
            cpu.write8(buf_addr + k, 1);
        }

        // sum_u8_len: 0, 1, 5, 255
        for n in [0u8, 1, 5, 255] {
            cpu.a = n;
            cpu.call(&mut hal, out.symbols["sum_u8_len"], 0, 200_000);
            assert_eq!(cpu.hl(), n as u16, "sum_u8_len({n})");
        }

        // sum_start_to_256: 0 (256 iters!), 1 (255 iters), 250 (6 iters), 255 (1 iter)
        for start in [0u8, 1, 250, 255] {
            cpu.a = start;
            cpu.call(&mut hal, out.symbols["sum_start_to_256"], 0, 200_000);
            assert_eq!(cpu.hl(), 256u16 - start as u16, "sum_start_to_256({start})");
        }

        // sum_range_u8: empty (0..0, 10..10, 20..5) and non-empty (3..10, 0..255)
        for (s, e) in [(0u8, 0u8), (10, 10), (20, 5), (3, 10), (0, 255)] {
            cpu.a = s;
            cpu.e = e;
            cpu.call(&mut hal, out.symbols["sum_range_u8"], e as u16, 200_000);
            let expected = if s < e { (e - s) as u16 } else { 0 };
            assert_eq!(cpu.hl(), expected, "sum_range_u8({s}, {e})");
        }

        // count_unbounded_u16: must still handle 0, 256, 257 accurately.
        for n in [0u16, 1, 256, 257] {
            cpu.call(&mut hal, out.symbols["count_unbounded_u16"], n, 200_000);
            assert_eq!(cpu.hl(), n, "count_unbounded_u16({n})");
        }
    }
}

#[test]
fn z80_e2e_issue116_two_level_indexing_hoist_and_osr() {
    let src = r#"
        struct Pal { pal_rb: [u8; 8], pal_g: [u8; 8] }
        const PALS: [Pal; 2] = [
            Pal {
                pal_rb: [0x00u8, 0x09u8, 0x12u8, 0x1Bu8, 0x24u8, 0x2Du8, 0x36u8, 0x3Fu8],
                pal_g:  [0x40u8, 0x41u8, 0x42u8, 0x43u8, 0x44u8, 0x45u8, 0x46u8, 0x47u8],
            },
            Pal {
                pal_rb: [0x38u8, 0x31u8, 0x2Au8, 0x23u8, 0x1Cu8, 0x15u8, 0x0Eu8, 0x07u8],
                pal_g:  [0x47u8, 0x46u8, 0x45u8, 0x44u8, 0x43u8, 0x42u8, 0x41u8, 0x40u8],
            },
        ];
        static mut RB: [u8; 8] = [0u8; 8];
        static mut G: [u8; 8] = [0u8; 8];

        pub fn fade_a(pal_idx: u8, lv: u8) -> u16 {
            let base: u16 = addr_of(PALS) +% ((pal_idx as u16) << 4u16);
            for i in 0u8..8u8 {
                let prb: u8 = unsafe { mem_read_u8(base +% (i as u16)) };
                let pg: u8 = unsafe { mem_read_u8(base +% 8u16 +% (i as u16)) };
                RB[i as u16] = ((((prb >> 3u8) & 7u8) *% lv / 7u8) << 3u8) | ((prb & 7u8) *% lv / 7u8);
                G[i as u16] = 0x40u8 | ((pg & 7u8) *% lv / 7u8);
            }
            let mut h: u16 = 0u16;
            for i in 0u16..8u16 {
                h = (h *% 31u16) +% (RB[i] as u16) +% (G[i] as u16);
            }
            h
        }

        pub fn fade_b(pal_idx: u8, lv: u8) -> u16 {
            let p: u16 = pal_idx as u16;
            for i in 0u8..8u8 {
                let prb: u8 = PALS[p].pal_rb[i as u16];
                let pg: u8 = PALS[p].pal_g[i as u16];
                RB[i as u16] = ((((prb >> 3u8) & 7u8) *% lv / 7u8) << 3u8) | ((prb & 7u8) *% lv / 7u8);
                G[i as u16] = 0x40u8 | ((pg & 7u8) *% lv / 7u8);
            }
            let mut h: u16 = 0u16;
            for i in 0u16..8u16 {
                h = (h *% 31u16) +% (RB[i] as u16) +% (G[i] as u16);
            }
            h
        }

        pub fn fade_c(pal_idx: u8, lv: u8) -> u16 {
            let pal: &Pal = &PALS[pal_idx as u16];
            for i in 0u8..8u8 {
                let prb: u8 = pal.pal_rb[i as u16];
                let pg: u8 = pal.pal_g[i as u16];
                RB[i as u16] = ((((prb >> 3u8) & 7u8) *% lv / 7u8) << 3u8) | ((prb & 7u8) *% lv / 7u8);
                G[i as u16] = 0x40u8 | ((pg & 7u8) *% lv / 7u8);
            }
            let mut h: u16 = 0u16;
            for i in 0u16..8u16 {
                h = (h *% 31u16) +% (RB[i] as u16) +% (G[i] as u16);
            }
            h
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let is_release = opts.release;
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
        let slice_fn = |name: &str| {
            let marker = format!("{name}:\n");
            let rest = out
                .asm_listing
                .split(&marker)
                .nth(1)
                .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
            rest.split("\n\n").next().unwrap_or(rest).to_string()
        };

        if is_release {
            for name in ["fade_b", "fade_c"] {
                let body = slice_fn(name);
                assert!(
                    body.contains("(ix + 0)")
                        && body.contains("(ix + 8)")
                        && body.contains("inc ix"),
                    "{name} should share one IX stepped pointer for pal_rb[i] and pal_g[i]:\n{body}"
                );
            }
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init_addr) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init_addr, 0, 100_000);
        }

        for pal_idx in [0u8, 1u8] {
            for lv in [0u8, 3u8, 7u8] {
                cpu.a = pal_idx;
                cpu.e = lv;
                cpu.call(&mut hal, out.symbols["fade_a"], lv as u16, 200_000);
                let ha = cpu.hl();

                cpu.a = pal_idx;
                cpu.e = lv;
                cpu.call(&mut hal, out.symbols["fade_b"], lv as u16, 200_000);
                let hb = cpu.hl();

                cpu.a = pal_idx;
                cpu.e = lv;
                cpu.call(&mut hal, out.symbols["fade_c"], lv as u16, 200_000);
                let hc = cpu.hl();

                assert_eq!(hb, ha, "fade_b({pal_idx}, {lv}) != fade_a");
                assert_eq!(hc, ha, "fade_c({pal_idx}, {lv}) != fade_a");
            }
        }
    }
}

#[test]
fn z80_e2e_issue111_runtime_start_countdowns_use_byte_latches() {
    // The `collide_walls` shapes from #111: runtime or Phi starts and ends, an IX-strided
    // element and `continue`. Each should count down in one byte register.
    let src = r#"
        struct Seg { min_x: u8, max_x: u8, min_y: u16, max_y: u16, x1: i16, y1: i16, nx: i16, ny: i16, pad: [u8; 11] }
        const SEGS: [Seg; 4] = [
            Seg { min_x: 1u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 3i16, ny: 4i16, pad: [0u8; 11] },
            Seg { min_x: 5u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 30i16, ny: 4i16, pad: [0u8; 11] },
            Seg { min_x: 50u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 300i16, ny: 4i16, pad: [0u8; 11] },
            Seg { min_x: 0u8, max_x: 9u8, min_y: 2u16, max_y: 3u16, x1: 1i16, y1: 2i16, nx: 3000i16, ny: 4i16, pad: [0u8; 11] },
        ];
        static mut HIT: u16 = 0u16;
        static mut BIG: [u8; 300] = [1u8; 300];

        #[inline(never)]
        fn t3(start: u8, bx: u8) { for wi in (start as u16)..4u16 { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); } }
        #[inline(never)]
        fn t4(bx: u8) { let ws: u16 = if bx < 10u8 { 2u16 } else { 0u16 }; for wi in ws..4u16 { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); } }
        #[inline(never)]
        fn t5(bx: u8) { let we: u16 = if bx < 10u8 { 2u16 } else { 4u16 }; for wi in 0u16..we { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); } }
        #[inline(never)]
        fn t6(bx: u8, by: u16) {
            let mut ws: u16 = 0u16; let mut we: u16 = 0u16;
            if by < 161u16 { ws = 0u16; we = 1u16; }
            else if by < 246u16 { ws = if bx < 20u8 { 2u16 } else { 0u16 }; we = 4u16; }
            else { ws = if bx < 120u8 { 1u16 } else { 0u16 }; we = 4u16; }
            for wi in ws..we { if bx < SEGS[wi].min_x { continue; } HIT = HIT +% (SEGS[wi].nx as u16); }
        }
        // More than 255 iterations: stays a 16-bit count.
        #[inline(never)]
        fn wide(start: u16) { for i in start..300u16 { HIT = HIT +% (BIG[i] as u16); } }

        pub fn run(seed: u8) -> u16 {
            HIT = 0u16;
            t3(seed & 7u8, seed);
            t4(seed);
            t5(seed);
            t6(seed, (seed as u16) *% 2u16);
            wide((seed as u16) *% 3u16);
            HIT
        }
    "#;
    let segs: [(u8, u16); 4] = [(1, 3), (5, 30), (50, 300), (0, 3000)];
    let walk = |hit: &mut u16, bx: u8, ws: u16, we: u16| {
        for wi in ws..we {
            let (min_x, nx) = segs[wi as usize];
            if bx >= min_x {
                *hit = hit.wrapping_add(nx);
            }
        }
    };
    let expected = |seed: u8| {
        let mut hit = 0u16;
        walk(&mut hit, seed, u16::from(seed & 7), 4);
        walk(&mut hit, seed, if seed < 10 { 2 } else { 0 }, 4);
        walk(&mut hit, seed, 0, if seed < 10 { 2 } else { 4 });
        let by = u16::from(seed) * 2;
        let (ws, we) = if by < 161 {
            (0, 1)
        } else if by < 246 {
            (if seed < 20 { 2 } else { 0 }, 4)
        } else {
            (if seed < 120 { 1 } else { 0 }, 4)
        };
        walk(&mut hit, seed, ws, we);
        hit.wrapping_add(300u16.saturating_sub(u16::from(seed) * 3))
    };
    for (tag, opts) in [
        ("i111_rel", CompileOptions::release()),
        ("i111_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 3, 4, 5, 7, 9, 10, 60, 81, 100, 123, 130, 200, 255];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        if tag == "i111_rel" {
            for name in ["t3", "t4", "t5", "t6"] {
                let body = sdas
                    .split(&format!("\n{name}:"))
                    .nth(1)
                    .unwrap()
                    .split("\n\n")
                    .next()
                    .unwrap();
                assert!(
                    !body.contains("inc bc") && !body.contains("dec bc"),
                    "{name}:\n{body}"
                );
                assert!(
                    body.contains("dec b\n") || body.contains("djnz"),
                    "{name}:\n{body}"
                );
            }
        }
    }
}

#[test]
fn z80_e2e_issue416_dual_coindexed_predec_loop_promotes_ptrs_and_djnz() {
    // #416: `while j > 0 { j = j -% 1; let idx = j +% 4; G_HUD.score_digits[idx] = ... + tmp[j] + carry }`
    // should OSR both arrays into decrementing walking pointers (IX + IY) with `field_disp == 0`,
    // sink `j -= 1` to the latch for `djnz`, and avoid spilling the loop counter / pointers to RAM.
    let src = r#"
        struct HudState {
            score_digits: [u8; 9],
        }
        static mut G_HUD: HudState = HudState { score_digits: [0u8; 9] };

        #[inline(never)]
        fn hud_score_digits_add_u16(delta_in: u16) {
            let mut delta: u16 = delta_in;
            let mut tmp: [u8; 5] = [0u8; 5];
            let mut k: u8 = 5u8;
            while k > 0u8 {
                k = k -% 1u8;
                let q: u16 = delta / 10u16;
                tmp[k] = (delta -% (q *% 10u16)) as u8;
                delta = q;
            }
            let mut carry: u8 = 0u8;
            let mut j: u8 = 5u8;
            while j > 0u8 {
                j = j -% 1u8;
                let idx: u8 = j +% 4u8;
                let mut s: u8 = G_HUD.score_digits[idx] +% tmp[j] +% carry;
                if s >= 10u8 {
                    s = s -% 10u8;
                    carry = 1u8;
                } else {
                    carry = 0u8;
                }
                G_HUD.score_digits[idx] = s;
            }
        }

        pub fn main() -> u16 {
            G_HUD.score_digits[4] = 1u8;
            G_HUD.score_digits[5] = 2u8;
            G_HUD.score_digits[6] = 3u8;
            G_HUD.score_digits[7] = 4u8;
            G_HUD.score_digits[8] = 5u8;
            hud_score_digits_add_u16(9876u16);
            // 12345 + 9876 = 22221
            let mut acc: u16 = 0u16;
            for i in 4u8..9u8 {
                acc = acc *% 10u16 +% (G_HUD.score_digits[i] as u16);
            }
            acc
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #416");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80 #416");

    let fn_asm = out
        .asm_listing
        .split("hud_score_digits_add_u16:\n")
        .nth(1)
        .expect("hud_score_digits_add_u16 asm")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        (fn_asm.contains("dec ix") && fn_asm.contains("dec iy"))
            || (fn_asm.contains("dec hl") && fn_asm.contains("dec de")),
        "expected #416 dual co-indexed pre-decrement loop to promote both pointers to registers (IX/IY or HL/DE'):\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("djnz "),
        "expected #416 pre-decrement countdown loop to sink j -= 1 and emit djnz:\n{fn_asm}"
    );
    let loop2_asm = fn_asm
        .split("hud_score_digits_add_u16_bb5:\n")
        .nth(1)
        .expect("loop2 asm");
    assert!(
        !loop2_asm.contains("__aun_ram"),
        "expected #416 dual-pointer loop body to have zero RAM spills:\n{loop2_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #416");
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        22221,
        "12345 + 9876 must equal 22221 on Z80 (#416):\n{fn_asm}"
    );
}

#[test]
fn z80_e2e_issues429_430_431_432_mul16_dec16z_zero_init_rla_and_page_fold() {
    let src = r#"
        static mut T1: u16 @ 0xEC8Au16;
        static mut T2: u16 @ 0xEC8Cu16;
        static mut T3: u16 @ 0xEC8Eu16;
        static mut FIRED: u8 @ 0xEC90u16;
        static mut BUF: [u8; 16] @ 0xEC00u16;

        #[inline(never)]
        fn mul_balanced_a(a: u16, b: u16) -> u16 { a *% b }
        #[inline(never)]
        fn mul_balanced_b(a: u16, b: u16) -> u16 { (a +% 1u16) *% b }

        #[inline(never)]
        fn tick_timers() {
            if T1 != 0u16 {
                T1 = T1 -% 1u16;
                if T1 == 0u16 { FIRED = FIRED | 1u8; }
            }
            if T2 != 0u16 {
                T2 = T2 -% 1u16;
                if T2 == 0u16 { FIRED = FIRED | 2u8; }
            }
            if T3 != 0u16 {
                T3 = T3 -% 1u16;
                if T3 == 0u16 { FIRED = FIRED | 4u8; }
            }
        }

        #[inline(never)]
        fn shr4_u8(x: u16) -> u8 { (x >> 4u16) as u8 }

        #[inline(never)]
        fn read_buf(i: u8) -> u8 { BUF[i] }

        pub fn main() -> u16 {
            T1 = 0u16;
            T2 = 1u16;
            T3 = 2u16;
            FIRED = 0u8;
            tick_timers();
            BUF[3u8] = shr4_u8(0x0AB0u16);
            let m = mul_balanced_a(20u16, 30u16) +% mul_balanced_b(10u16, 5u16);
            m +% (FIRED as u16) +% (read_buf(3u8) as u16) +% T3
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #429-#432");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80 #429-#432");

    // #429.1: balanced mode outlines mul16 to shared `__aun_mul16`
    assert!(
        out.asm_listing.contains("__aun_mul16:") && !out.asm_listing.contains("_mul16_lp_"),
        "issue #429.1: expected balanced mode to share __aun_mul16:\n{}",
        out.asm_listing
    );
    // #430: 3x 16-bit countdowns outline to `__aun_dec16_z`
    assert!(
        out.asm_listing.contains("__aun_dec16_z:")
            && out.asm_listing.matches("call __aun_dec16_z").count() == 3,
        "issue #430: expected 3x 16-bit countdowns outlined to __aun_dec16_z:\n{}",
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #429-#432");
        cpu.step(&mut hal);
    }
    // T1=0 (stays 0, no fire), T2=1->0 (fires bit 1 => FIRED=2), T3=2->1 (no fire, T3=1)
    // shr4_u8(0x0AB0) = 0xAB (171), m = 600 + 55 = 655
    // total = 655 + 2 + 171 + 1 = 829
    assert_eq!(
        cpu.hl(),
        829,
        "result mismatch on #429-#432:\n{}",
        out.asm_listing
    );
    assert_eq!(cpu.read16(0xEC8A), 0);
    assert_eq!(cpu.read16(0xEC8C), 0);
    assert_eq!(cpu.read16(0xEC8E), 1);
    assert_eq!(cpu.read8(0xEC90), 2);
}

#[test]
fn z80_e2e_issue71_strength_reduction_with_a_runtime_start() {
    let src = r#"
        struct Seg { min_x: u8, nx: u16, pad: [u8; 22] }
        static mut SEGS: [Seg; 6];
        static mut WS: u16;
        static mut WE: u16;
        static mut BX: u8;
        static mut HIT: u16;
        static mut HIT8: u16;
        #[inline(never)]
        fn from_param(bx: u8, ws: u16) {
            for wi in ws..6u16 {
                if bx < SEGS[wi].min_x { continue; }
                HIT = HIT +% SEGS[wi].nx;
            }
        }
        #[inline(never)]
        fn byte_index(ws: u8, we: u8) {
            for wi in ws..we {
                HIT8 = HIT8 +% SEGS[wi].nx +% (SEGS[wi].min_x as u16);
            }
        }
        pub fn main() {
            HIT = 0u16;
            HIT8 = 0u16;
            from_param(BX, WS);
            byte_index(WS as u8, WE as u8);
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
            let body = &listing[listing.find("from_param:").expect("from_param")..];
            let body = &body[..body.find("\n\n").unwrap_or(body.len())];
            assert!(
                body.contains("add ix, de"),
                "pointer is stepped, not recomputed:\n{body}"
            );
        }
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        for ws in 0u16..=7 {
            for we in 0u16..=6 {
                for bx in [0u8, 25, 255] {
                    let mut cpu = Z80::new();
                    let mut hal = MockHal::default();
                    cpu.ram[out.code_origin as usize
                        ..out.code_origin as usize + out.resident_bin.len()]
                        .copy_from_slice(&out.resident_bin);
                    for i in 0..6u16 {
                        let seg = addr("SEGS") + i * 25;
                        cpu.write8(seg, (i * 10) as u8);
                        cpu.write8(seg + 1, (100 + i) as u8);
                        cpu.write8(seg + 2, i as u8);
                    }
                    for (name, v) in [("WS", ws), ("WE", we)] {
                        cpu.write8(addr(name), v as u8);
                        cpu.write8(addr(name) + 1, 0);
                    }
                    cpu.write8(addr("BX"), bx);
                    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
                    let read16 = |a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
                    let nx = |i: u16| 100 + i + (i << 8);
                    let hit: u16 = (ws..6)
                        .filter(|i| u16::from(bx) >= i * 10)
                        .map(nx)
                        .fold(0, u16::wrapping_add);
                    let hit8: u16 = (ws..we).map(|i| nx(i) + i * 10).fold(0, u16::wrapping_add);
                    assert_eq!(read16(addr("HIT")), hit, "[{mode}] ws={ws} we={we} bx={bx}");
                    assert_eq!(
                        read16(addr("HIT8")),
                        hit8,
                        "[{mode}] ws={ws} we={we} bx={bx}"
                    );
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue125_djnz_and_live_iv_narrowing() {
    let src = r#"
        struct Seg { lo: u8, hi: u8, v: u16, pad: [u8; 12] }
        const SEGS: [Seg; 4] = [
            Seg { lo: 1u8, hi: 50u8, v: 3u16, pad: [0u8; 12] },
            Seg { lo: 10u8, hi: 60u8, v: 5u16, pad: [0u8; 12] },
            Seg { lo: 20u8, hi: 70u8, v: 7u16, pad: [0u8; 12] },
            Seg { lo: 30u8, hi: 80u8, v: 11u16, pad: [0u8; 12] },
        ];
        static mut BUF: [u8; 256] = [2u8; 256];

        pub fn scan_segs(bx: u8) -> u16 {
            let ws: u16 = if bx < 15u8 { 1u16 } else { 0u16 };
            let mut acc: u16 = 0u16;
            for wi in ws..4u16 {
                if bx < SEGS[wi].lo || bx > SEGS[wi].hi { continue; }
                acc = acc +% SEGS[wi].v;
            }
            acc
        }

        pub fn weighted_range_u8(start: u8, end: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in (start as u16)..(end as u16) {
                acc = acc +% (BUF[i] as u16) +% i;
            }
            acc
        }

        pub fn weighted_to_256(start: u8) -> u16 {
            let mut acc: u16 = 0u16;
            for i in (start as u16)..256u16 {
                acc = acc +% (BUF[i] as u16) +% i;
            }
            acc
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let is_release = opts.release;
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
        let slice_fn = |name: &str| {
            let marker = format!("{name}:\n");
            let rest = out
                .asm_listing
                .split(&marker)
                .nth(1)
                .unwrap_or_else(|| panic!("missing {name} in:\n{}", out.asm_listing));
            rest.split("\n\n").next().unwrap_or(rest).to_string()
        };

        if is_release {
            let scan_body = slice_fn("scan_segs");
            assert!(
                scan_body.contains("djnz ") && !scan_body.contains("dec b\n"),
                "scan_segs should fuse dec b; jr nz into djnz:\n{scan_body}"
            );
            for name in ["weighted_range_u8", "weighted_to_256"] {
                let body = slice_fn(name);
                assert!(
                    body.contains("djnz ") && !body.contains("inc bc"),
                    "{name} should narrow live u16 IV to byte countdown djnz:\n{body}"
                );
            }
        }

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init_addr) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init_addr, 0, 100_000);
        }

        // scan_segs: bx=12 (ws=1, matches seg1=5), bx=25 (ws=0, matches seg0+seg1+seg2=15)
        cpu.a = 12;
        cpu.call(&mut hal, out.symbols["scan_segs"], 0, 50_000);
        assert_eq!(cpu.hl(), 5);
        cpu.a = 25;
        cpu.call(&mut hal, out.symbols["scan_segs"], 0, 50_000);
        assert_eq!(cpu.hl(), 15);

        // weighted_range_u8: empty and non-empty ranges
        for (s, e) in [(0u8, 0u8), (10, 10), (20, 5), (3, 10), (0, 255)] {
            cpu.a = s;
            cpu.e = e;
            cpu.call(
                &mut hal,
                out.symbols["weighted_range_u8"],
                e as u16,
                300_000,
            );
            let expected: u16 = (s as u16..e as u16).fold(0u16, |acc, i| acc.wrapping_add(2 + i));
            assert_eq!(cpu.hl(), expected, "weighted_range_u8({s}, {e})");
        }

        // weighted_to_256: 0 (256 iters!), 1, 250, 255
        for s in [0u8, 1, 250, 255] {
            cpu.a = s;
            cpu.call(&mut hal, out.symbols["weighted_to_256"], 0, 300_000);
            let expected: u16 = (s as u16..256u16).fold(0u16, |acc, i| acc.wrapping_add(2 + i));
            assert_eq!(cpu.hl(), expected, "weighted_to_256({s})");
        }
    }
}

#[test]
fn z80_e2e_issue189_byte_stream_cursor() {
    let src = r#"
        const STREAM: [u8; 8] = [0x10u8, 0x20u8, 0x99u8, 0xAAu8, 0x30u8, 0x40u8, 0x50u8, 0x60u8];
        static mut OUT_BUF: [u8; 8] = [0u8; 8];

        #[inline(never)]
        fn sum_stream(s: &const [u8]) -> u8 {
            let mut r: Cursor = Cursor::new(s);
            let mut acc: u8 = 0u8;
            while !r.is_empty() {
                acc = acc +% r.next_u8();
            }
            acc
        }

        pub fn main() -> u8 {
            let mut r: Cursor = Cursor::new(&STREAM);
            let mut w: CursorMut = CursorMut::new(&mut OUT_BUF);
            let p0: u8 = r.peek_u8();
            let b0: u8 = r.next_u8();
            let b1: u8 = r.next_u8();
            r.skip(2u8);
            let b2: u8 = r.next_u8();
            let b3: u8 = r.next_u8();
            w.write_u8(p0);
            w.write_u8(b0);
            w.write_u8(b1);
            w.write_u8(b2);
            w.write_u8(b3);
            w.write_u8(r.remaining() as u8);
            w.write_u8(if r.is_empty() { 1u8 } else { 0u8 });
            r.skip(2u16);
            w.write_u8(if r.is_empty() { 1u8 } else { 0u8 });
            if OUT_BUF[0] != 0x10u8 { return 1u8; }
            if OUT_BUF[1] != 0x10u8 { return 2u8; }
            if OUT_BUF[2] != 0x20u8 { return 3u8; }
            if OUT_BUF[3] != 0x30u8 { return 4u8; }
            if OUT_BUF[4] != 0x40u8 { return 5u8; }
            if OUT_BUF[5] != 2u8    { return 6u8; }
            if OUT_BUF[6] != 0u8    { return 7u8; }
            if OUT_BUF[7] != 1u8    { return 8u8; }
            if sum_stream(&STREAM[..]) != 0x93u8 { return 9u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #189");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 #189");
        assert!(
            out.asm_listing.contains("inc hl")
                || out.asm_listing.contains("inc de")
                || out.asm_listing.contains("inc bc"),
            "expected sequential pointer increment in Z80 asm:\n{}",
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
            assert!(cpu.steps < 50_000, "Z80 timeout on #189");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.a, 0, "issue #189 Z80 runtime failed at step {}", cpu.a);
    }
}

/// Issue #643: affine array indexing `EDGES[(base +% i) as! u8 in 0..=5]` in a counted loop
/// must hoist `base * stride + EDGES` to the loop preheader and promote the stepped pointer to
/// `IX` / `IY` (`add ix/iy, de` with `#0x000C`), without breaking conditional wrapping cases.
#[test]
fn z80_e2e_issue643_affine_index_arr_base_plus_i_pointer_osr() {
    let src = r#"
struct Edge {
    ax: i16,
    ay: i16,
    abx: i16,
    aby: i16,
    kx: i16,
    ky: i16,
}

struct State {
    x: i16,
    y: i16,
    acc: i16,
}

const EDGES: [Edge; 6] = [
    Edge { ax: 1, ay: 2, abx: 3, aby: 4, kx: 5, ky: 6 },
    Edge { ax: 10, ay: 20, abx: 30, aby: 40, kx: 50, ky: 60 },
    Edge { ax: 2, ay: 4, abx: 6, aby: 8, kx: 10, ky: 12 },
    Edge { ax: 3, ay: 6, abx: 9, aby: 12, kx: 15, ky: 18 },
    Edge { ax: 4, ay: 8, abx: 12, aby: 16, kx: 20, ky: 24 },
    Edge { ax: 5, ay: 10, abx: 15, aby: 20, kx: 25, ky: 30 },
];

#[inline(never)]
fn sum_affine(base: u8, x: i16) -> i16 {
    let mut sum: i16 = 0i16;
    for i in 0u8..3u8 {
        let e: &Edge = &EDGES[(base +% i) as! u8 in 0..=5];
        sum = sum +% (x -% e.ax) +% e.ay +% e.abx +% e.aby +% e.kx +% e.ky;
    }
    sum
}

#[inline(never)]
fn sum_affine_with_state(st: &mut State, base: u8) -> i16 {
    let mut sum: i16 = st.acc;
    for i in 0u8..3u8 {
        let e: &Edge = &EDGES[(base +% i) as! u8 in 0..=5];
        sum = sum +% (st.x -% e.ax) +% (st.y -% e.ay) +% e.abx +% e.aby +% e.kx +% e.ky;
    }
    st.acc = sum;
    sum
}

#[inline(never)]
fn wrap_skip_zero(base: u8) -> i16 {
    let mut sum: i16 = 0i16;
    for i in 0u8..3u8 {
        if i != 0u8 {
            let e: &Edge = &EDGES[(base +% i) as! u8 in 0..=5];
            sum = sum +% e.ax;
        }
    }
    sum
}

pub fn main() -> i16 {
    let a = sum_affine(0u8, 100i16);
    let b = sum_affine(3u8, 50i16);
    let mut st = State { x: 20i16, y: 10i16, acc: 0i16 };
    let c = sum_affine_with_state(&mut st, 1u8);
    let d = wrap_skip_zero(255u8);
    a +% b +% c +% d
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #643");
    let (asm, _, _) = aun_z80::compile_z80_sdasz80("issue643", &prog, CompileOptions::release())
        .expect("sdasz80 #643");
    let fn_asm = |name: &str| -> String {
        let marker = format!("{name}:\n");
        let start = asm
            .find(&marker)
            .unwrap_or_else(|| panic!("missing function `{name}` in asm:\n{asm}"));
        let rest = &asm[start..];
        let end = rest.find("\n\n").unwrap_or(rest.len());
        rest[..end].to_string()
    };
    let sum_affine_asm = fn_asm("sum_affine");
    assert!(
        sum_affine_asm.contains("ld de, #0x000C")
            && (sum_affine_asm.contains("add ix, de") || sum_affine_asm.contains("add iy, de"))
            && sum_affine_asm.contains("djnz"),
        "issue #643: sum_affine must step pointer by +12 in IX/IY with djnz:\n{sum_affine_asm}"
    );
    let sum_state_asm = fn_asm("sum_affine_with_state");
    assert!(
        sum_state_asm.contains("ld de, #0x000C")
            && sum_state_asm.contains("add iy, de")
            && sum_state_asm.contains("djnz"),
        "issue #643: sum_affine_with_state must keep st in IX and step e in IY by +12:\n{sum_state_asm}"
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
    .expect("bin #643");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    // Edge sums:
    // e0: ax=1, ay=2, abx=3, aby=4, kx=5, ky=6
    // e1: ax=10, ay=20, abx=30, aby=40, kx=50, ky=60
    // e2: ax=2, ay=4, abx=6, aby=8, kx=10, ky=12
    // e3: ax=3, ay=6, abx=9, aby=12, kx=15, ky=18
    // e4: ax=4, ay=8, abx=12, aby=16, kx=20, ky=24
    // e5: ax=5, ay=10, abx=15, aby=20, kx=25, ky=30
    // a = sum_{0..3} (100 - ax + ay + abx + aby + kx + ky)
    //   = (99+20) + (90+200) + (98+40) = 119 + 290 + 138 = 547
    // b = sum_{3..6} (50 - ax + ay + abx + aby + kx + ky)
    //   = (47+60) + (46+80) + (45+100) = 107 + 126 + 145 = 378
    // c = sum_{1..4} (20 - ax + 10 - ay + abx + aby + kx + ky)
    //   = (10-10+180) + (18+6+36) + (17+4+54) = 180 + 60 + 75 = 315
    // d = wrap_skip_zero(255) = e0.ax + e1.ax = 1 + 10 = 11
    assert_eq!(cpu.hl() as i16, 547 + 378 + 315 + 11);
}
