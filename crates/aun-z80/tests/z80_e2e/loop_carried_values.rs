//! Values that stay in registers across loop iterations and cold calls.

use super::*;

#[test]
fn issue671_dynamic_port_loop_counter_stays_in_register() {
    let p = aun_front::compile_str(
        0,
        r#"
        #[inline(never)]
        pub fn read_keys(buf15: &mut [u8; 15] in HL) {
            for i in 0u8..15u8 {
                buf15[i] = !io_in(i);
            }
        }

        #[inline(never)]
        pub fn set_pal(pal_rb: &[u8; 8] in HL, pal_g: &[u8; 8] in DE) {
            for i in 0u8..8u8 {
                let port: u8 = 0x54u8 +% i;
                io_out(port, pal_rb[i]);
                io_out(port, pal_g[i]);
            }
        }

        static mut BUF: [u8; 15];
        static mut RB: [u8; 8];
        static mut G: [u8; 8];
        pub fn main() {
            read_keys(&mut BUF);
            set_pal(&RB, &G);
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    let extract_fn = |name: &str| -> String {
        let hdr = format!("{name}:");
        let start = asm.find(&hdr).expect(name);
        let body = &asm[start..];
        let end = body.find("\n    ret\n").map_or(body.len(), |o| o + 9);
        body[..end].to_string()
    };
    let rk = extract_fn("read_keys");
    let sp = extract_fn("set_pal");
    assert!(
        !rk.contains("__aun_ram"),
        "issue #671: read_keys should keep loop counter in register without __aun_ram spills:\n{rk}"
    );
    assert!(
        !sp.contains("__aun_ram"),
        "issue #671: set_pal should keep loop counter/port in registers without __aun_ram spills:\n{sp}"
    );
}

#[test]
fn issue683_derived_iv_and_split_or_accumulators() {
    let p = aun_front::compile_str(
        0,
        r#"
        static mut PA: [u8; 8] = [0u8; 8];
        static mut PB: [u8; 8] = [0u8; 8];

        #[inline(never)]
        pub fn set_pal_flags(pal_rb: &[u8; 8] in HL, pal_g: &[u8; 8] in DE) -> u8 in A {
            let mut flags: u8 = 0u8;
            for i in 0u8..8u8 {
                let port: u8 = 0x54u8 +% i;
                let rb: u8 = pal_rb[i];
                io_out(port, rb);
                let g: u8 = pal_g[i];
                io_out(port, g);
                flags |= (rb & 0x24u8) | (g & 0x04u8);
            }
            flags
        }

        #[export("_main")]
        pub fn main() {
            io_out(0x53u8, set_pal_flags(&PA, &PB));
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    let start = asm.find("set_pal_flags:").expect("set_pal_flags");
    let end = asm[start..]
        .find("\n_main:")
        .map_or(asm.len(), |o| start + o);
    let body = &asm[start..end];
    assert!(
        !body.contains("add a, 0x54"),
        "issue #683: derived IV `0x54 + i` must be shifted directly into the loop counter:\n{body}"
    );
    assert!(
        !body.contains("__aun_ram"),
        "issue #683: flags accumulator must stay in a register without RAM spills:\n{body}"
    );
    assert!(
        !body.contains("ix") && !body.contains("iy"),
        "issue #683: pal_rb/pal_g must stay in HL/DE without IX/IY:\n{body}"
    );
}

#[test]
fn issue686_nonconst_accumulator_init_keeps_hl_de_without_spills() {
    let p = aun_front::compile_str(
        0,
        r#"
        static mut PA: [u8; 8] = [0u8; 8];
        static mut PB: [u8; 8] = [0u8; 8];

        #[inline(never)]
        pub fn set_pal_flags(pal_rb: &[u8; 8] in HL, pal_g: &[u8; 8] in DE) -> u8 in A {
            let mut flags: u8 = pal_g[0u8] & 0x80u8;
            for i in 0u8..8u8 {
                let port: u8 = 0x54u8 +% i;
                let rb: u8 = pal_rb[i];
                io_out(port, rb);
                let g: u8 = pal_g[i];
                io_out(port, g);
                flags |= (rb & 0x24u8) | (g & 0x04u8);
            }
            flags
        }

        #[inline(never)]
        pub fn set_pal_flags_branch(pal_rb: &[u8; 8] in HL, pal_g: &[u8; 8] in DE) -> u8 in A {
            let mut flags: u8 = if io_in(0x40u8) == 0u8 { 0x80u8 } else { 0u8 };
            for i in 0u8..8u8 {
                let port: u8 = 0x54u8 +% i;
                let rb: u8 = pal_rb[i];
                io_out(port, rb);
                let g: u8 = pal_g[i];
                io_out(port, g);
                flags |= (rb & 0x24u8) | (g & 0x04u8);
            }
            flags
        }

        #[export("_main")]
        pub fn main() {
            io_out(0x53u8, set_pal_flags(&PA, &PB));
            io_out(0x53u8, set_pal_flags_branch(&PA, &PB));
        }
    "#,
    )
    .unwrap();
    let out = aun_z80::compile_z80_with_options(&p, &[], CompileOptions::release()).unwrap();
    let asm = &out.asm_listing;
    for (name, next_lbl) in [
        ("set_pal_flags", "\nset_pal_flags_branch:"),
        ("set_pal_flags_branch", "\n_main:"),
    ] {
        let lbl = format!("{name}:");
        let start = asm.find(&lbl).unwrap_or_else(|| panic!("missing {name}"));
        let end = asm[start..].find(next_lbl).map_or(asm.len(), |o| start + o);
        let body = &asm[start..end];
        assert!(
            !body.contains("ix") && !body.contains("iy"),
            "issue #686: {name} must keep pal_rb/pal_g in HL/DE without IX/IY:\n{body}"
        );
        assert!(
            !body.contains("__aun_ram"),
            "issue #686: {name} must not spill DE/HL/flags to __aun_ram:\n{body}"
        );
    }
}

#[test]
fn z80_e2e_issue72_loop_carried_values_survive_slot_coalescing() {
    // Shapes where merging a header slot with a latch slot would be wrong if the live
    // ranges were judged badly: swaps, uses of the previous value after an update,
    // several `continue`s, `break`, and nesting.
    let src = r#"
        static mut DATA: [u8; 16];
        static mut OUT: [u16; 13];
        #[inline(never)]
        fn walk(n: u8, seed: u16) {
            let mut a: u16 = seed;
            let mut b: u16 = 3u16;
            let mut last: u8 = 0u8;
            let mut prev: u8 = 7u8;
            let mut best: u8 = 0u8;
            let mut trail: u16 = 0u16;
            for i in 0u8..n {
                let v: u8 = DATA[i];
                if v & 1u8 == 0u8 { continue; }
                if v > 200u8 { let t: u16 = a; a = b; b = t; continue; }
                if v == 99u8 { break; }
                prev = last;
                last = v;
                if v > best { best = v; }
                trail = trail *% 3u16 +% (prev as u16);
                let old: u16 = a;
                a = a +% (v as u16);
                b = b ^ old;
            }
            OUT[0] = a;
            OUT[1] = b;
            OUT[2] = last as u16;
            OUT[3] = prev as u16;
            OUT[4] = best as u16;
            OUT[5] = trail;
        }
        #[inline(never)]
        fn nested(n: u8) {
            let mut sum: u16 = 0u16;
            let mut keep: u16 = 1u16;
            for i in 0u8..n {
                for j in 0u8..n {
                    if DATA[j] < DATA[i] { continue; }
                    keep = keep +% sum;
                    sum = sum +% (DATA[j] as u16);
                }
                if DATA[i] & 2u8 == 0u8 { continue; }
                keep = keep ^ (i as u16);
            }
            OUT[6] = sum;
            OUT[7] = keep;
        }
        // Header slots copied into each other that are live at the same time.
        #[inline(never)]
        fn swaps(n: u8, p0: u16, q0: u16) {
            let mut p: u16 = p0;
            let mut q: u16 = q0;
            let mut r: u16 = 5u16;
            for i in 0u8..n {
                let t: u16 = p;
                p = q;
                q = r;
                r = t;
            }
            OUT[8] = p;
            OUT[9] = q;
            OUT[10] = r;
            let mut lag: u16 = 0u16;
            let mut x: u16 = p0;
            let mut k: u8 = 0u8;
            while k < n {
                let t: u16 = lag;
                lag = x;
                x = t +% 1u16;
                k = k +% 1u8;
            }
            OUT[11] = lag;
            OUT[12] = x;
        }
        pub fn main() {
            swaps(DATA[0] & 15u8, 100u16, 200u16);
            walk(16u8, 11u16);
            nested(16u8);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let mut seed = 0x35u8;
        for round in 0..200 {
            let mut data = [0u8; 16];
            for v in &mut data {
                seed = seed.wrapping_mul(141).wrapping_add(29);
                *v = if seed.is_multiple_of(31) {
                    99
                } else {
                    seed.rotate_left(3)
                };
            }
            let mut a = 11u16;
            let (mut b, mut last, mut prev, mut best, mut trail) = (3u16, 0u8, 7u8, 0u8, 0u16);
            for &v in &data {
                if v & 1 == 0 {
                    continue;
                }
                if v > 200 {
                    std::mem::swap(&mut a, &mut b);
                    continue;
                }
                if v == 99 {
                    break;
                }
                prev = last;
                last = v;
                best = best.max(v);
                trail = trail.wrapping_mul(3).wrapping_add(u16::from(prev));
                let old = a;
                a = a.wrapping_add(u16::from(v));
                b ^= old;
            }
            let (mut sum, mut keep) = (0u16, 1u16);
            for i in 0..16 {
                for j in 0..16 {
                    if data[j] < data[i] {
                        continue;
                    }
                    keep = keep.wrapping_add(sum);
                    sum = sum.wrapping_add(u16::from(data[j]));
                }
                if data[i] & 2 == 0 {
                    continue;
                }
                keep ^= i as u16;
            }
            let n = data[0] & 15;
            let (mut p_, mut q, mut r) = (100u16, 200u16, 5u16);
            let (mut lag, mut x) = (0u16, 100u16);
            for _ in 0..n {
                (p_, q, r) = (q, r, p_);
                (lag, x) = (x, lag.wrapping_add(1));
            }
            let want = [
                a,
                b,
                u16::from(last),
                u16::from(prev),
                u16::from(best),
                trail,
                sum,
                keep,
                p_,
                q,
                r,
                lag,
                x,
            ];

            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let base = addr("DATA") as usize;
            cpu.ram[base..base + 16].copy_from_slice(&data);
            cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
            for (i, w) in want.iter().enumerate() {
                let at = addr("OUT") + 2 * i as u16;
                let got = u16::from_le_bytes([cpu.read8(at), cpu.read8(at + 1)]);
                assert_eq!(got, *w, "[{mode}] round {round} OUT[{i}] data {data:?}");
            }
        }
    }
}

#[test]
fn z80_e2e_issue110_loop_carried_phi_coalescing_and_reg_retention() {
    let src = r#"
        struct Ball { x: i16, y: i16, x_px: u8, y_px: u16, pad: [u8; 26] }
        struct Seg { min_x: u8, max_x: u8, min_y: u16, max_y: u16, dx: u8, dy: u16 }

        static mut BALLS: [Ball; 3] = [Ball { x: 0i16, y: 0i16, x_px: 0u8, y_px: 0u16, pad: [0u8; 26] }; 3];
        const SEGS: [Seg; 4] = [
            Seg { min_x: 10u8, max_x: 50u8, min_y: 20u16, max_y: 80u16, dx: 2u8, dy: 5u16 },
            Seg { min_x: 60u8, max_x: 90u8, min_y: 10u16, max_y: 40u16, dx: 1u8, dy: 3u16 },
            Seg { min_x: 10u8, max_x: 80u8, min_y: 5u16, max_y: 100u16, dx: 4u8, dy: 7u16 },
            Seg { min_x: 0u8, max_x: 200u8, min_y: 200u16, max_y: 300u16, dx: 9u8, dy: 11u16 },
        ];

        pub fn collide_multi_continue(bi: u16) -> u16 {
            let mut bx: u8 = BALLS[bi].x_px;
            let mut by: u16 = BALLS[bi].y_px;
            for wi in 0u16..4u16 {
                if bx < SEGS[wi].min_x { continue; }
                if bx > SEGS[wi].max_x { continue; }
                if by < SEGS[wi].min_y { continue; }
                if by > SEGS[wi].max_y { continue; }
                bx = bx +% SEGS[wi].dx;
                by = by +% SEGS[wi].dy;
            }
            BALLS[bi].x_px = bx;
            BALLS[bi].y_px = by;
            by +% (bx as u16)
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release");

    // Verify exact runtime results on Z80 emulator across hit and continue paths.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let balls_addr = out.globals.iter().find(|g| g.name == "BALLS").unwrap().addr;
    let b0 = balls_addr;
    // Start at bx=20, by=30:
    // wi=0: 10<=20<=50, 20<=30<=80 -> hit: bx=22, by=35
    // wi=1: 22<60 -> continue
    // wi=2: 10<=22<=80, 5<=35<=100 -> hit: bx=26, by=42
    // wi=3: 42<200 -> continue
    // Final: bx=26, by=42, ret=68
    cpu.write8(b0 + 4, 20);
    cpu.write16(b0 + 5, 30);
    cpu.call(&mut hal, out.symbols["collide_multi_continue"], 0, 100_000);
    assert_eq!(cpu.hl(), 68);
    assert_eq!(cpu.read8(b0 + 4), 26);
    assert_eq!(cpu.read16(b0 + 5), 42);
}

#[test]
fn z80_e2e_loop_carried_copies_skip_continue_edges() {
    // #110: `bx` / `by` change only on the hit path. The continue edges must not copy `by`
    // back to its own slot.
    let src = r#"
        struct Seg { min_x: u8, max_x: u8, min_y: u16, nx: i16 }
        const SEGS: [Seg; 4] = [
            Seg { min_x: 1u8, max_x: 9u8, min_y: 2u16, nx: 3i16 },
            Seg { min_x: 5u8, max_x: 200u8, min_y: 300u16, nx: 30i16 },
            Seg { min_x: 0u8, max_x: 90u8, min_y: 0u16, nx: 300i16 },
            Seg { min_x: 20u8, max_x: 255u8, min_y: 100u16, nx: 3000i16 },
        ];
        static mut HIT: i16 = 0i16;
        static mut BX: u8 = 0u8;
        static mut BY: u16 = 0u16;

        #[inline(never)]
        fn loop_d(bx0: u8, by0: u16) {
            let mut bx: u8 = bx0;
            let mut by: u16 = by0;
            for wi in 0u16..4u16 {
                if bx < SEGS[wi].min_x || bx > SEGS[wi].max_x || by < SEGS[wi].min_y { continue; }
                HIT = HIT +% SEGS[wi].nx +% (by as i16);
                bx = BX; by = BY;
            }
        }

        pub fn run(seed: u8) -> u16 {
            HIT = 0i16;
            BX = seed >> 1u8;
            BY = (seed as u16) *% 3u16;
            loop_d(seed, (seed as u16) *% 5u16);
            HIT as u16
        }
    "#;
    let segs: [(u8, u8, u16, i16); 4] = [
        (1, 9, 2, 3),
        (5, 200, 300, 30),
        (0, 90, 0, 300),
        (20, 255, 100, 3000),
    ];
    let expected = |seed: u8| {
        let (mut bx, mut by, mut hit) = (seed, u16::from(seed) * 5, 0i16);
        for &(min_x, max_x, min_y, nx) in &segs {
            if bx < min_x || bx > max_x || by < min_y {
                continue;
            }
            hit = hit.wrapping_add(nx).wrapping_add(by as i16);
            bx = seed >> 1;
            by = u16::from(seed) * 3;
        }
        hit as u16
    };
    for (tag, opts) in [
        ("i110_rel", CompileOptions::release()),
        ("i110_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 2, 5, 9, 10, 40, 60, 61, 80, 100, 150, 255];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        if tag == "i110_rel" {
            let body = sdas
                .split("\nloop_d:")
                .nth(1)
                .unwrap()
                .split("\n\n")
                .next()
                .unwrap();
            // No `ld hl, (m)` that is stored straight back to `m` (labels in between allowed).
            let insts: Vec<&str> = body
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty() && !l.ends_with(':'))
                .collect();
            for w in insts.windows(2) {
                if let Some(m) = w[0].strip_prefix("ld hl, ") {
                    assert_ne!(w[1], format!("ld {m}, hl"), "{body}");
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue148_fixed_static_locals_rematerialize_across_calls() {
    // #148: Locals loaded from a fixed-address static that is not written by intervening
    // calls must be rematerialized directly from the static instead of spilled to Uchiguri RAM.
    let src = r#"
        struct St { a: u8, b: u8, c: u8, d: u8 }
        static mut G: St @ 0xD200u16;
        static mut LINE: [u8; 8] = [0u8; 8];

        #[inline(never)]
        fn put(pos: u8, v: u8) {
            LINE[pos] = v;
        }

        #[inline(never)]
        fn clobber_g(v: u8) {
            G.c = v;
        }

        pub fn draw() -> u8 {
            let a: u8 = G.a;
            let b: u8 = G.b;
            let c: u8 = G.c;
            put(0u8, a);
            put(1u8, b);
            put(2u8, c);
            put(3u8, a +% b +% c);
            LINE[3u8]
        }

        pub fn draw_clobbered() -> u8 {
            let a: u8 = G.a;
            let b: u8 = G.b;
            let c: u8 = G.c;
            clobber_g(99u8);
            put(0u8, a);
            put(1u8, b);
            put(2u8, c);
            put(3u8, a +% b +% c);
            LINE[3u8]
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");
    assert_code_size(&out, 89);

    let draw_body = out
        .asm_listing
        .split("draw:\n")
        .nth(1)
        .expect("draw")
        .split("\n\n")
        .next()
        .unwrap();
    // No spill stores to __aun_ram inside `draw` (a, b, c reload directly from 0xD200..0xD202).
    assert!(
        !draw_body.contains("ld (__aun_ram"),
        "draw should rematerialize G.a/b/c from 0xD200..0xD202 instead of spilling to __aun_ram:\n{draw_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.ram[0xD200] = 10;
    cpu.ram[0xD201] = 20;
    cpu.ram[0xD202] = 30;
    cpu.call(&mut hal, out.symbols["draw"], 0, 100_000);
    assert_eq!(cpu.a, 60);

    // Soundness: when a callee mutates G.c, `c` must keep its snapshot (30, not 99).
    cpu.ram[0xD200] = 10;
    cpu.ram[0xD201] = 20;
    cpu.ram[0xD202] = 30;
    cpu.call(&mut hal, out.symbols["draw_clobbered"], 0, 100_000);
    assert_eq!(cpu.a, 60);
    assert_eq!(cpu.ram[0xD202], 99);
}

#[test]
fn z80_e2e_issue150_leaf_helpers_entry_params_osr_and_bcd_unroll() {
    // #150:
    // 1. Entry register args move directly via register moves (`ld b, c` / `ld c, a`)
    //    and store straight into struct literal fields without Uchiguri round-trips.
    // 2. `LINE[p] = s[i]; p = p +% 1u8;` strength-reduces `LINE[p]` to a running pointer.
    // 3. `(val as bcd<2>).digits_msd_padded()` unrolls to straight-line nibble extracts.
    let src = r#"
        struct FillOp { col: u8, y: u8, w: u8, h: u8, color: u8 }
        static mut LINE: [u8; 44] = [0u8; 44];
        static mut LAST_SUM: u8 = 0u8;

        #[inline(never)]
        fn sink_op(op: &FillOp) {
            LAST_SUM = op.col +% op.y +% op.w +% op.h +% op.color;
        }

        #[inline(never)]
        fn put_str(pos: u8, s: &const [u8]) {
            let mut p: u8 = pos;
            for i in 0u16..s.len() {
                LINE[p] = s[i];
                p = p +% 1u8;
            }
        }

        #[inline(never)]
        fn put_2d(pos: u8, val: u8) {
            let mut p: u8 = pos;
            for d in (val as bcd<2>).digits_msd_padded() {
                LINE[p] = b'0' +% d;
                p = p +% 1u8;
            }
        }

        #[inline(never)]
        fn fill_box(col: u8, y: u8, w: u8, h: u8, color: u8) {
            let op: FillOp = FillOp { col: col, y: y, w: w, h: h, color: color };
            sink_op(&op);
        }

        pub fn run() -> u8 {
            put_str(0u8, b"HI");
            put_2d(4u8, 42u8);
            fill_box(1u8, 2u8, 3u8, 4u8, 5u8);
            fill_box(1u8, 2u8, 3u8, 4u8, 5u8);
            fill_box(1u8, 2u8, 3u8, 4u8, 5u8);
            LAST_SUM
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let fn_body = |name: &str| -> &str {
        out.asm_listing
            .split(&format!("{name}:\n"))
            .nth(1)
            .unwrap_or_else(|| panic!("missing {name}"))
            .split("\n\n")
            .next()
            .unwrap()
    };

    // 1. put_str: either lowers to `ldir` (#412) or direct `ld b, c` without spills
    let put_str_body = fn_body("put_str");
    assert!(
        put_str_body.contains("ldir")
            || (put_str_body.contains("ld b, c") && !put_str_body.contains("ld (__aun_ram")),
        "put_str should lower to `ldir` (#412) or move len directly with `ld b, c`:\n{put_str_body}"
    );
    let put_str_loop = put_str_body.split("put_str_bb2:\n").nth(1).unwrap_or("");
    assert!(
        !put_str_loop.contains("add hl, de"),
        "put_str loop should use a running pointer instead of recomputing &LINE[p]:\n{put_str_body}"
    );

    // 2. put_2d: unrolled bcd<2> digits_msd_padded() with zero branches
    let put_2d_body = fn_body("put_2d");
    assert!(
        !put_2d_body.contains("jr ") && !put_2d_body.contains("jp "),
        "put_2d should unroll bcd<2>.digits_msd_padded() without loop branches:\n{put_2d_body}"
    );

    // 3. fill_box: all 5 register params stored straight into FillOp (exact 5 stores, no param spills;
    //    either direct `ld (__aun_ram + k), r` or HL-walked `ld (hl), r`).
    let fill_box_body = fn_body("fill_box");
    let store_count =
        fill_box_body.matches("ld (__aun_ram").count() + fill_box_body.matches("ld (hl), ").count();
    assert_eq!(
        store_count, 5,
        "fill_box should store 5 reg params straight into FillOp (got {store_count} stores):\n{fill_box_body}"
    );

    // Runtime verification
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
    assert_eq!(cpu.a, 15);
    let line_addr = out.symbols["LINE"] as usize;
    assert_eq!(cpu.ram[line_addr], b'H');
    assert_eq!(cpu.ram[line_addr + 1], b'I');
    assert_eq!(cpu.ram[line_addr + 4], b'4');
    assert_eq!(cpu.ram[line_addr + 5], b'2');
}

#[test]
fn z80_e2e_issue568_licm_avoids_hoisting_widening_cast_and_branch_local_u8_spills() {
    let src = r#"
static mut G_ACC: i16 = 0i16;

#[inline(never)]
pub fn sink_side(side: u8, d: u8, x: i16) {
    G_ACC = G_ACC +% ((side as i16) +% (d as i16) +% x);
}

#[inline(never)]
pub fn check_proj_flipper(px: u8, flen: u8, bound: u8) {
    let mut side: u8 = 0u8;
    while side < 2u8 {
        let dist: u8 = if side == 0u8 {
            px -% 55u8
        } else {
            185u8 -% px
        };
        let x: i16 = (px as i16) +% (flen as i16) -% (bound as i16);
        sink_side(side, dist, x);
        side = side +% 1u8;
    }
}

pub fn main() -> u8 {
    G_ACC = 0i16;
    check_proj_flipper(100u8, 20u8, 30u8);
    // side 0: dist=45, x=90 -> 0+45+90 = 135
    // side 1: dist=85, x=90 -> 1+85+90 = 176
    // total = 311
    if G_ACC != 311i16 {
        return 1u8;
    }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #568");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #568");
    let body: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "check_proj_flipper:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("check_proj_flipper_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    // Before the loop label, we must NOT hoist 2-byte zero-extension spills (`ld (__aun_ram + N), hl`)
    // for `px as i16` / `flen as i16` / `bound as i16` or both arms of `px -% 55` / `185 -% px`.
    let preheader = body.split("check_proj_flipper_bb").next().unwrap_or("");
    let preheader_hl_spills = preheader
        .lines()
        .filter(|l| l.contains("ld (__aun_ram") && l.ends_with(", hl"))
        .count();
    assert!(
        preheader_hl_spills <= 1,
        "issue #568: LICM should not hoist widening u8->i16 casts into preheader spills:\n{body}"
    );
    assert!(
        !preheader.contains("sub 0x37") && !preheader.contains("ld a, 0xB9"),
        "issue #568: LICM should not hoist branch-local u8 immediate ops into preheader:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #568 Z80 runtime failed:\n{body}");
}

#[test]
fn z80_e2e_issue574_call_free_diamond_spill_and_multi_loop_iv_reg() {
    let src = r#"
extern "asm" {
    fn ext_push_mask(col: u8 in a, x: u8 in d, y: u8 in e, tag: u8 in c) @ 0x4000 clobbers(af, bc, de, hl);
    fn ext_update_reticle(slot: u8 in a, x: u8 in d, y: u8 in e, kind: u8 in c) @ 0x4020 clobbers(af, bc, de, hl);
}

static mut G_FLAG: u8 = 0u8;
static mut G_BOB_SEED: u8 = 10u8;
static mut G_LOG: [u8; 4] @ 0xE000 = [0u8; 4];
static mut G_RET_SUM: u16 @ 0xE010 = 0u16;

#[inline(never)]
pub fn clone_bob() -> u8 {
    G_BOB_SEED +% 3u8
}

#[inline(never)]
pub fn render_vfx_bob() {
    let sy: u8 = clone_bob();
    let col: u8 = if G_FLAG != 0u8 { 7u8 } else { 4u8 };
    ext_push_mask(col, 8u8, sy, 1u8);
}

#[inline(never)]
pub fn render_reticles() {
    let mut i: u8 = 0u8;
    while i < 4u8 {
        ext_update_reticle(i, 10u8, 20u8, 1u8);
        i = i +% 1u8;
    }
    let mut j: u8 = 0u8;
    while j < 3u8 {
        ext_update_reticle(j, 30u8, 40u8, 2u8);
        j = j +% 1u8;
    }
    let mut k: u8 = 0u8;
    while k < 2u8 {
        ext_update_reticle(k, 50u8, 60u8, 3u8);
        k = k +% 1u8;
    }
    let mut m: u8 = 0u8;
    while m < 4u8 {
        ext_update_reticle(m, 70u8, 80u8, 4u8);
        m = m +% 1u8;
    }
}

pub fn main() -> u8 {
    G_FLAG = 1u8;
    G_BOB_SEED = 20u8;
    render_vfx_bob();
    if G_LOG[0] != 7u8 || G_LOG[1] != 8u8 || G_LOG[2] != 23u8 || G_LOG[3] != 1u8 {
        return 1u8;
    }
    G_FLAG = 0u8;
    G_BOB_SEED = 40u8;
    render_vfx_bob();
    if G_LOG[0] != 4u8 || G_LOG[1] != 8u8 || G_LOG[2] != 43u8 || G_LOG[3] != 1u8 {
        return 2u8;
    }
    G_RET_SUM = 0u16;
    render_reticles();
    // loop 1: i=0..4, kind=1 -> sum(i+kind) = (1+2+3+4) = 10
    // loop 2: j=0..3, kind=2 -> (2+3+4) = 9
    // loop 3: k=0..2, kind=3 -> (3+4) = 7
    // loop 4: m=0..4, kind=4 -> (4+5+6+7) = 22
    // total = 48
    if G_RET_SUM != 48u16 {
        return 3u8;
    }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #574");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::default()).expect("z80 #574");

    let extract = |name: &str| -> String {
        let header = format!("{name}:");
        let prefix = format!("{name}_");
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != header)
            .skip(1)
            .take_while(|l| {
                let t = l.trim();
                !t.ends_with(':') || t.starts_with(&prefix)
            })
            .collect::<Vec<_>>()
            .join("\n")
    };

    let vfx_body = extract("render_vfx_bob");
    assert!(
        !vfx_body.contains("ld (__aun_ram"),
        "issue #574: call-free short-lived sy across 2-block diamond must not spill to __aun_ram:\n{vfx_body}"
    );

    let ret_body = extract("render_reticles");
    assert!(
        !ret_body.contains("__aun_ram"),
        "issue #574: 4 disjoint loops calling extern with C param must keep IV in reg + push/pop bc, not __aun_ram:\n{ret_body}"
    );
    assert!(
        (ret_body.contains("push bc") && ret_body.contains("pop bc"))
            || ret_body.contains("ex af, af'"),
        "issue #574: expected push bc / pop bc or AF' for loop IV across extern call:\n{ret_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    // Stub @ 0x4000: store A, D, E, C into 0xE000..0xE003 and clobber B, C, D, E, HL.
    let stub_mask: [u8; 25] = [
        0x32, 0x00, 0xE0, // ld (0xE000), a
        0x7A, // ld a, d
        0x32, 0x01, 0xE0, // ld (0xE001), a
        0x7B, // ld a, e
        0x32, 0x02, 0xE0, // ld (0xE002), a
        0x79, // ld a, c
        0x32, 0x03, 0xE0, // ld (0xE003), a
        0x01, 0xAA, 0xBB, // ld bc, 0xBBAA (clobber!)
        0x11, 0xCC, 0xDD, // ld de, 0xDDCC (clobber!)
        0x21, 0xEE, 0xFF, // ld hl, 0xFFEE (clobber!)
        0xC9, // ret
    ];
    cpu.ram[0x4000..0x4000 + stub_mask.len()].copy_from_slice(&stub_mask);

    // Stub @ 0x4020: G_RET_SUM (0xE010) += (A + C); clobber A, BC, DE, HL.
    let stub_ret: [u8; 22] = [
        0x81, // add a, c
        0x5F, // ld e, a
        0x16, 0x00, // ld d, 0
        0x2A, 0x10, 0xE0, // ld hl, (0xE010)
        0x19, // add hl, de
        0x22, 0x10, 0xE0, // ld (0xE010), hl
        0x01, 0x55, 0x66, // ld bc, 0x6655 (clobber!)
        0x11, 0x77, 0x88, // ld de, 0x8877 (clobber!)
        0x21, 0x99, 0xAA, // ld hl, 0xAA99 (clobber!)
        0x3E, 0xEE, // ld a, 0xEE
    ];
    cpu.ram[0x4020..0x4020 + stub_ret.len()].copy_from_slice(&stub_ret);
    cpu.ram[0x4020 + stub_ret.len()] = 0xC9; // ret

    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
    assert_eq!(
        cpu.a,
        0,
        "issue #574 Z80 runtime failed at check {} (G_RET_SUM={}):\nvfx:\n{vfx_body}\nret:\n{ret_body}",
        cpu.a,
        u16::from_le_bytes([cpu.ram[0xE010], cpu.ram[0xE011]])
    );
}

/// #504: the second loop nest's outer countdown reuses the first loop's counter slot. Stepping
/// `ld hl, __aun_ram + N` to `dec hl` inside the fixed-point peephole loop hid that slot from
/// dead-store elimination, which then dropped the `ld (slot), 2` init (4 rounds instead of 2).
#[test]
fn issue504_lifecycle_kernel_keeps_outer_countdown_init() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let source = fs::read_to_string(root.join("bench/kernels/lifecycle_aun.aun")).unwrap();
    let prog = aun_front::compile_str(0, &source).unwrap();
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["setup"], 0, 10_000_000);
    cpu.call(&mut hal, out.symbols["bench"], 0, 10_000_000);
    assert_eq!(cpu.hl(), 56710);
}

#[test]
fn z80_e2e_issue560_cold_branch_loop_calls_keep_hot_regs() {
    let src = r#"
        static mut G_CUR: [u8; 4] = [0u8; 4];
        static mut G_PREV: [u8; 4] = [0u8; 4];
        static mut G_TOG: u8 = 0u8;
        static mut G_LOG: [u8; 32] = [0u8; 32];
        static mut G_LOG_LEN: u8 = 0u8;

        // Force full BC+DE clobber via inline asm so calls genuinely clobber caller regs.
        #[inline(never)]
        fn vdp_spr(slot: u8, val: u8) {
            let idx: u8 = G_LOG_LEN;
            G_LOG[idx] = slot ^ val;
            G_LOG_LEN = idx +% 1u8;
            unsafe {
                asm!("ld bc, 0x5A5A\nld de, 0xA5A5", clobbers(bc, de));
            }
        }

        #[inline(never)]
        pub fn update_bits_sprites(force: u8) -> u8 {
            let tog: u8 = G_TOG;
            let mut c: u8 = 0u8;
            let mut drawn: u8 = 0u8;
            while c < 4u8 {
                let cur: u8 = G_CUR[c];
                if force == 0u8 && cur == G_PREV[c] {
                    c = c +% 1u8;
                    continue;
                }
                G_PREV[c] = cur;
                let base: u8 = c << 2u8;
                vdp_spr(base, 0x10u8);
                vdp_spr(base +% 1u8, cur);
                vdp_spr(base +% 2u8, tog);
                vdp_spr(base +% 3u8, cur ^ tog);
                drawn = drawn +% 1u8;
                c = c +% 1u8;
            }
            return drawn;
        }

        pub fn main() -> u8 {
            G_CUR[0] = 1u8;
            G_CUR[1] = 2u8;
            G_CUR[2] = 3u8;
            G_CUR[3] = 4u8;
            G_PREV[0] = 1u8;
            G_PREV[1] = 9u8; // differs -> 1 cold redraw, 3 hot skips
            G_PREV[2] = 3u8;
            G_PREV[3] = 4u8;
            G_TOG = 0x50u8;
            G_LOG_LEN = 0u8;

            let d1: u8 = update_bits_sprites(0u8);
            if d1 != 1u8 { return 1; }
            if G_LOG_LEN != 4u8 { return 2; }
            if G_PREV[1] != 2u8 { return 3; }
            // base = 1 << 2 = 4: entries are 4^0x10=0x14, 5^2=7, 6^0x50=0x56, 7^(2^0x50)=0x55
            if G_LOG[0] != 0x14u8 { return 4; }
            if G_LOG[1] != 0x07u8 { return 5; }
            if G_LOG[2] != 0x56u8 { return 6; }
            if G_LOG[3] != 0x55u8 { return 7; }

            // Second pass with force=0: all 4 iterations take the hot skip path.
            let d2: u8 = update_bits_sprites(0u8);
            if d2 != 0u8 { return 8; }
            if G_LOG_LEN != 4u8 { return 9; }

            // Third pass with force=1: all 4 iterations redraw (16 more log entries -> 20).
            let d3: u8 = update_bits_sprites(1u8);
            if d3 != 4u8 { return 10; }
            if G_LOG_LEN != 20u8 { return 11; }
            // Last entry (c=3, base=12, cur=4, tog=0x50): 15 ^ (4 ^ 0x50) = 15 ^ 0x54 = 0x5B
            if G_LOG[19] != 0x5Bu8 { return 12; }
            0
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #560");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let opts = CompileOptions {
        check_bounds: false,
        ..CompileOptions::default()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 #560");

    let fn_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "update_bits_sprites:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("update_bits_sprites_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let push_bc_count = fn_asm.lines().filter(|l| l.trim() == "push bc").count();
    let pop_bc_count = fn_asm.lines().filter(|l| l.trim() == "pop bc").count();
    let xfer_push_bc = fn_asm.contains("push bc\n    exx\n    pop ");
    assert!(
        push_bc_count <= 1
            && (pop_bc_count == push_bc_count || (xfer_push_bc && pop_bc_count == 0)),
        "issue #560: expected at most 1 coalesced push/pop bc across 4 cold calls in update_bits_sprites:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
    assert_eq!(cpu.a, 0, "issue #560 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue578_cold_branch_inline_asm_keeps_hot_loop_locals_in_regs() {
    // Follow-up to #560 (#578): `s3_update_bits_sprites` has an `asm!` block (`call _caps_overlap_rect;
    // sbc a, a`) inside a cold redraw branch. Hot loop locals (`i`, `tog`, `fl`, `drawn`) must stay
    // in `B`/`C`/`D`/`E` with `push`/`pop` around the cold `InlineAsm` instead of spilling to RAM.
    let src = r#"
extern "asm" {
    fn _caps_overlap_rect();
}
static mut G_TOG: u8 @ 0xE020 = 0u8;
static mut G_OVERLAP_HITS: u8 @ 0xE021 = 0u8;
static mut G_CUR_VAL: u8 @ 0xE022 = 0u8;
static mut G_PREV_VAL: u8 @ 0xE023 = 0u8;

#[inline(never)]
pub fn s3_update_bits_sprites(fl: u8) -> u8 {
    let tog: u8 = G_TOG;
    let mut drawn: u8 = 0u8;
    let mut i: u8 = 0u8;
    while i < 4u8 {
        let cur: u8 = G_CUR_VAL +% i;
        if fl == 0u8 && cur == G_PREV_VAL {
            i = i +% 1u8;
            continue;
        }
        G_PREV_VAL = cur;
        let mut hit: u8 = 0u8;
        asm!("call _caps_overlap_rect\nsbc a, a", in("a") (cur ^ tog) +% i, out("a") hit);
        if hit != 0u8 {
            G_OVERLAP_HITS = G_OVERLAP_HITS +% 1u8;
        }
        drawn = drawn +% 1u8;
        i = i +% 1u8;
    }
    return drawn;
}

pub fn main() -> u8 {
    G_CUR_VAL = 0x80u8;
    G_PREV_VAL = 0x80u8; // i=0 matches (skip), i=1..3 differ (redraw)
    G_TOG = 0x00u8;
    G_OVERLAP_HITS = 0u8;

    let d1: u8 = s3_update_bits_sprites(0u8);
    if d1 != 3u8 { return 1; }
    if G_OVERLAP_HITS != 3u8 { return 2; }
    if G_PREV_VAL != 0x83u8 { return 3; }

    G_CUR_VAL = 0x01u8;
    G_PREV_VAL = 0x01u8;
    let d2: u8 = s3_update_bits_sprites(1u8);
    if d2 != 4u8 { return 4; }
    // Bit 7 is 0 for all 4 iterations -> no new hits
    if G_OVERLAP_HITS != 3u8 { return 5; }
    0u8
}
"#;
    let ext_asm = r#"
_caps_overlap_rect:
    ; Set carry iff bit 7 of A is set; aggressively clobber BC, DE, HL!
    rlca
    ld bc, 0xCAFE
    ld de, 0xBEEF
    ld hl, 0x1234
    ret
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #578");
    prog.opt_goal = aun_ir::OptGoal::Size;
    aun_ir::opt::optimize_program_with_config(&mut prog, &aun_ir::opt::OptConfig::z80());
    let opts = CompileOptions {
        check_bounds: false,
        ..CompileOptions::default()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[ext_asm], opts).expect("z80 #578");

    let fn_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "s3_update_bits_sprites:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("s3_update_bits_sprites_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let ram_ops = fn_asm.lines().filter(|l| l.contains("__aun_ram")).count();
    assert!(
        ram_ops <= 4,
        "issue #578: expected hot loop locals in regs across cold InlineAsm (<= 4 __aun_ram ops), got {ram_ops}:\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("push bc")
            && fn_asm.contains("pop bc")
            && fn_asm.contains("push de")
            && fn_asm.contains("pop de"),
        "issue #578: expected caller-save push/pop bc & de around cold InlineAsm:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
    assert_eq!(
        cpu.a, 0,
        "issue #578 Z80 runtime failed at check {}:\n{fn_asm}",
        cpu.a
    );
}
