//! `IX`/`IY` pointers into arrays and structs.

use super::*;

#[test]
fn issue672_walk_array_params_in_hl_de_instead_of_ix_iy() {
    let p = aun_front::compile_str(
        0,
        r#"
        #[inline(never)]
        pub fn plain_loop(buf15: &mut [u8; 15] in HL) {
            for i in 0u8..15u8 {
                buf15[i] = !i;
            }
        }

        #[inline(never)]
        pub fn copy_two(a: &[u8; 8] in HL, b: &[u8; 8] in DE) {
            for i in 0u8..8u8 {
                io_out(0x54u8, a[i]);
                io_out(0x54u8, b[i]);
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
            plain_loop(&mut BUF);
            copy_two(&RB, &G);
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
    for name in ["plain_loop", "copy_two", "set_pal"] {
        let body = extract_fn(name);
        assert!(
            !body.contains("ix") && !body.contains("iy"),
            "issue #672: {name} should walk HL/DE instead of IX/IY:\n{body}"
        );
    }
}

#[test]
fn issue704_slice_reads_at_const_offsets_fold_into_ix_disp_and_drop_ram_iv() {
    let src = r#"
const DATA: [u8; 64] = [
    0u8, 1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8,
    8u8, 9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8,
    16u8, 17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8,
    24u8, 25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8,
    32u8, 33u8, 34u8, 35u8, 36u8, 37u8, 38u8, 39u8,
    40u8, 41u8, 42u8, 43u8, 44u8, 45u8, 46u8, 47u8,
    48u8, 49u8, 50u8, 51u8, 52u8, 53u8, 54u8, 55u8,
    56u8, 57u8, 58u8, 59u8, 60u8, 61u8, 62u8, 63u8,
];
static mut TL: [u8; 4] @ 0xD000;
fn out(reg: u8, val: u8) { io_out(0xF0u8, reg); io_out(0xF1u8, val); }
#[inline(never)]
fn load(data: &const [u8], ch: u8, base: u16) {
    let mut p: u16 = base;
    for op in 0u8..4u8 {
        let off: u8 = (op << 2u8) +% ch;
        out(0x30u8 +% off, data[p]);
        TL[op] = data[p +% 4u16];
        out(0x50u8 +% off, data[p +% 8u16]);
        out(0x60u8 +% off, data[p +% 12u16]);
        out(0x70u8 +% off, data[p +% 16u16]);
        p = p +% 1u16;
    }
}
pub fn main() {
    load(&DATA, 1u8, 2u16);
    load(&DATA, 2u8, 7u16);
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .unwrap();
    let asm = &out.asm_listing;
    let start = asm.find("\nload:").expect("load");
    let end = asm[start + 1..]
        .find("\nmain:")
        .map_or(asm.len(), |o| start + 1 + o);
    let body = &asm[start..end];
    for disp in [0, 4, 8, 12, 16] {
        assert!(
            body.contains(&format!("(ix + {disp})")),
            "issue #704: expected (ix + {disp}) in load:\n{body}"
        );
    }
    assert!(
        !body.contains("ld de, 0x0008")
            && !body.contains("ld de, 0x000C")
            && !body.contains("ld de, 0x0010"),
        "issue #704: should not recompute p + 8/12/16 via 16-bit add:\n{body}"
    );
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
            && (loop_e_body.contains("ld iy, SEGS") || loop_e_body.contains("ld ix, SEGS"))
            && loop_e_body.contains("(iy +")
            && loop_e_body.contains("(ix +")
            && !loop_e_body.contains(", ix")
            && !loop_e_body.contains(", iy"),
        "loop_e must keep Ball and SEGS in IX and IY with no outer spill:\n{loop_e_body}"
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
                ["ix", "iy"].iter().any(|r| {
                    iy124_fn.contains(&format!("({r} + 127)"))
                        && iy124_fn.contains(&format!("({r} + 124)"))
                }),
                "[release] inner_iy_and_outer_ix should use an index register at disp=124..127:\n{iy124_fn}"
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
fn z80_e2e_issue638_sequential_16bit_struct_loads_walk_hl_via_ld_de() {
    let src = r#"
target repro : z80 {
    space Rom : code @ 0x0000..0x7FFF;
    space Ram : ram  @ 0xC000..0xFFFF;
}

struct Pair {
    cos_a: i16,
    sin_a: i16,
}

static LUT_L: [Pair; 4] = [
    Pair { cos_a: 256i16, sin_a: 0i16 },
    Pair { cos_a: 240i16, sin_a: 88i16 },
    Pair { cos_a: 200i16, sin_a: 160i16 },
    Pair { cos_a: 128i16, sin_a: 222i16 },
];

static LUT_R: [Pair; 4] = [
    Pair { cos_a: -256i16, sin_a: 0i16 },
    Pair { cos_a: -240i16, sin_a: 88i16 },
    Pair { cos_a: -200i16, sin_a: 160i16 },
    Pair { cos_a: -128i16, sin_a: 222i16 },
];

static mut OUT_PAIR: i16 @ 0xC090;
static mut OUT_PARAM: i16 @ 0xC092;

#[inline(never)]
fn mix(x: i16, y: i16) -> i16 {
    (x +% y) >> 1i16
}

#[inline(never)]
fn pair_select_and_mix(side: u8, idx: u8, px: u8, dy: i16) -> i16 {
    let piv_x: i16 = if side == 0u8 { 66i16 } else { 174i16 };
    let e: &Pair = if side == 0u8 {
        &LUT_L[(idx & 3u8) as! u8 in 0..=3]
    } else {
        &LUT_R[(idx & 3u8) as! u8 in 0..=3]
    };
    let cos_a: i16 = e.cos_a;
    let sin_a: i16 = e.sin_a;
    let dx: i16 = (px as i16) -% piv_x;
    mix(dx, cos_a) +% mix(dy, sin_a) +% mix(dy, cos_a)
}

#[inline(never)]
fn pair_index_mix(idx: u8, x: i16) -> i16 {
    let e: &Pair = &LUT_L[(idx & 3u8) as! u8 in 0..=3];
    let a: i16 = e.cos_a;
    let b: i16 = e.sin_a;
    let d: i16 = x -% 10i16;
    mix(d, a) +% mix(d, b) +% mix(x, a)
}

pub fn main() {
    OUT_PAIR = pair_select_and_mix(0u8, 1u8, 80u8, 20i16)
        +% pair_select_and_mix(1u8, 2u8, 160u8, -10i16);
    OUT_PARAM = pair_index_mix(1u8, 50i16) +% pair_index_mix(3u8, -20i16);
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #638");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #638");

    let slice_fn = |name: &str, next: &str| -> String {
        let start = out
            .asm_listing
            .find(&format!("{name}:"))
            .unwrap_or_else(|| panic!("missing {name}:"));
        let rest = &out.asm_listing[start..];
        let end = rest.find(&format!("\n{next}:")).unwrap_or(rest.len());
        let mut body = rest[..end].to_string();
        // The outliner may move the field loads into a shared helper; look through it.
        while let Some(at) = body.find("call __aun_out_") {
            let name = body[at + 5..].lines().next().unwrap().to_string();
            let start = out.asm_listing.find(&format!("\n{name}:\n")).unwrap() + name.len() + 3;
            let shared = &out.asm_listing[start..];
            let shared = &shared[..shared.find("    ret").unwrap()];
            body = body.replace(&format!("    call {name}\n"), shared);
        }
        body
    };
    let walks_four_bytes =
        |body: &str| body.matches("(hl)").count() == 4 && body.matches("inc hl").count() == 3;

    // 1. `pair_select_and_mix`: either walks +0 -> +2 via `ld (__aun_ram...), de` + single `inc hl`
    //    or holds base pointer `e` directly in IX (`(ix + 0)..(ix + 3)`), without spilling or
    //    reloading the base pointer `e` between the two loads.
    let pair_body = slice_fn("pair_select_and_mix", "pair_index_mix");
    let pair_walks_hl = pair_body
        .contains("ld e, (hl)\n    inc hl\n    ld d, (hl)\n    ld (__aun_ram")
        && pair_body.contains(", de\n    inc hl\n    ld e, (hl)\n    inc hl\n    ld d, (hl)");
    let pair_walks_hl = pair_walks_hl || walks_four_bytes(&pair_body);
    let pair_direct_ix = pair_body.contains("(ix + 0)")
        && pair_body.contains("(ix + 1)")
        && pair_body.contains("(ix + 2)")
        && pair_body.contains("(ix + 3)");
    assert!(
        pair_walks_hl || pair_direct_ix,
        "issue #638: pair_select_and_mix must walk +0 -> +2 via ld (addr), de + inc hl or direct IX indexing:\n{pair_body}"
    );
    assert!(
        !pair_body.contains("inc hl\n    inc hl"),
        "issue #638: pair_select_and_mix must not reload base pointer and step by +2:\n{pair_body}"
    );

    // 2. `pair_index_mix`: indexed `&LUT_L[idx]` pointer walks +0 -> +2 via `ld (addr), de`
    //    + single `inc hl` or direct IX indexing with zero spill or reload of `e`.
    let idx_body = slice_fn("pair_index_mix", "main");
    let idx_loads = idx_body.matches("(hl)").count() == 4 && !idx_body.contains("ld hl, (LUT_L");
    let idx_walks_hl = idx_body
        .contains("ld e, (hl)\n    inc hl\n    ld d, (hl)\n    ld (__aun_ram")
        && idx_body.contains(", de\n    inc hl\n    ld e, (hl)\n    inc hl\n    ld d, (hl)");
    let idx_walks_hl = idx_walks_hl || walks_four_bytes(&idx_body);
    let idx_direct_ix = idx_body.contains("(ix + 0)")
        && idx_body.contains("(ix + 1)")
        && idx_body.contains("(ix + 2)")
        && idx_body.contains("(ix + 3)");
    assert!(
        idx_walks_hl || idx_direct_ix || idx_loads,
        "issue #638: pair_index_mix must read both fields through one element pointer:\n{idx_body}"
    );
    assert_eq!(
        idx_body.matches("LUT_L").count(),
        1,
        "issue #638: pair_index_mix must not recompute the element pointer:\n{idx_body}"
    );

    // Runtime verification on Z80 emulator.
    let mix = |x: i16, y: i16| -> i16 { x.wrapping_add(y) >> 1 };
    let exp_pair = (mix(80 - 66, 240)
        .wrapping_add(mix(20, 88))
        .wrapping_add(mix(20, 240)))
    .wrapping_add(
        mix(160 - 174, -200)
            .wrapping_add(mix(-10, 160))
            .wrapping_add(mix(-10, -200)),
    );
    let exp_idx = (mix(40, 240)
        .wrapping_add(mix(40, 88))
        .wrapping_add(mix(50, 240)))
    .wrapping_add(
        mix(-30, 128)
            .wrapping_add(mix(-30, 222))
            .wrapping_add(mix(-20, 128)),
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    let read_i16 = |addr: usize| i16::from_le_bytes([cpu.ram[addr], cpu.ram[addr + 1]]);
    assert_eq!(read_i16(0xC090), exp_pair);
    assert_eq!(read_i16(0xC092), exp_idx);
}

/// Issue #644: contiguous `IY -> IX` struct field copies (`>= 6` bytes in speed mode) must
/// coalesce into `push iy; pop hl; push ix; pop de; [inc/add]; [push bc]; ld bc, N; ldir; [pop bc]`,
/// including right before a `ptr_in_ix` call like `_sync_ball_px(b)`.
#[test]
fn z80_e2e_issue644_coalesce_iy_to_ix_struct_field_copies_into_ldir() {
    let src = r#"
struct CarryBall {
    x: i16,
    y: i16,
    vx: i16,
    vy: i16,
}

struct Ball {
    active: bool,
    x: i16,
    y: i16,
    vx: i16,
    vy: i16,
    in_shooter: bool,
}

struct State {
    balls: [Ball; 3],
}

struct BigSrc {
    pad0: i16,
    pad1: i16,
    pad2: i16,
    tag: u8,
    a: i16,
    b: i16,
    tail: u8,
}

struct BigDst {
    pad0: i16,
    pad1: i16,
    pad2: i16,
    pad3: i16,
    tag: u8,
    a: i16,
    b: i16,
    tail: u8,
}

const CARRY_BALLS: [CarryBall; 3] = [
    CarryBall { x: 100, y: 200, vx: 3, vy: -4 },
    CarryBall { x: 110, y: 210, vx: -5, vy: 6 },
    CarryBall { x: 120, y: 220, vx: 7, vy: -8 },
];

static mut G_STATE: State = State {
    balls: [
        Ball { active: false, x: 0, y: 0, vx: 0, vy: 0, in_shooter: true },
        Ball { active: false, x: 0, y: 0, vx: 0, vy: 0, in_shooter: true },
        Ball { active: false, x: 0, y: 0, vx: 0, vy: 0, in_shooter: true },
    ],
};

#[inline(never)]
fn sync_ball_px(b: &mut Ball) {
    b.x = b.x +% 1i16;
}

#[inline(never)]
pub fn restore_carry(nballs: u8) {
    for bi in 0u8..nballs {
        let c: &CarryBall = &CARRY_BALLS[bi as! u8 in 0..=2];
        let b: &mut Ball = &mut G_STATE.balls[bi as! u8 in 0..=2];
        b.active = true;
        b.x = c.x;
        b.y = c.y;
        b.vx = c.vx;
        b.vy = c.vy;
        b.in_shooter = false;
        sync_ball_px(b);
    }
}

#[inline(never)]
fn copy_offset_fields(dst: &mut BigDst, src: &BigSrc) {
    dst.tag = src.tag;
    dst.a = src.a;
    dst.b = src.b;
    dst.tail = src.tail;
}

pub fn main() -> i16 {
    restore_carry(3u8);
    let src = BigSrc { pad0: 0, pad1: 0, pad2: 0, tag: 7u8, a: 300, b: -50, tail: 9u8 };
    let mut dst = BigDst { pad0: 1, pad1: 2, pad2: 3, pad3: 4, tag: 0u8, a: 0, b: 0, tail: 0u8 };
    copy_offset_fields(&mut dst, &src);
    let balls_sum = G_STATE.balls[0].x
        +% G_STATE.balls[0].y
        +% G_STATE.balls[0].vx
        +% G_STATE.balls[0].vy
        +% G_STATE.balls[1].x
        +% G_STATE.balls[1].y
        +% G_STATE.balls[1].vx
        +% G_STATE.balls[1].vy
        +% G_STATE.balls[2].x
        +% G_STATE.balls[2].y
        +% G_STATE.balls[2].vx
        +% G_STATE.balls[2].vy;
    let big_sum = (dst.tag as i16) +% dst.a +% dst.b +% (dst.tail as i16);
    balls_sum +% big_sum
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #644");
    let (asm, _, _) = aun_z80::compile_z80_sdasz80("issue644", &prog, CompileOptions::release())
        .expect("sdasz80 #644");
    let restore_start = asm.find("restore_carry:\n").expect("restore_carry label");
    let restore_rest = &asm[restore_start..];
    let restore_end = restore_rest.find("\n\n").unwrap_or(restore_rest.len());
    let restore_asm = &restore_rest[..restore_end];
    assert!(
        restore_asm.contains("push ix")
            && restore_asm.contains("pop de")
            && restore_asm.contains("inc de")
            && restore_asm.contains("ld bc, #0x0008")
            && restore_asm.contains("ldir")
            && !restore_asm.contains("ld l, 0(iy)")
            && !restore_asm.contains("ld 1(ix), l"),
        "issue #644: restore_carry must coalesce 8-byte IY->IX field copies into ldir:\n{restore_asm}"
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
    .expect("bin #644");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    // balls_sum = (101 + 200 + 3 - 4) + (111 + 210 - 5 + 6) + (121 + 220 + 7 - 8)
    //           = 300 + 322 + 340 = 962
    // big_sum   = 7 + 300 - 50 + 9 = 266
    assert_eq!(cpu.hl() as i16, 962 + 266);
}

#[test]
fn issue891_indexed_alu_fold_unblocks_stride_hoisting() {
    let src = r#"
        struct Orb {
            active: u8,
            x: u8,
            y: u8,
        }

        static mut ORBS: [Orb; 4] = [
            Orb { active: 1u8, x: 10u8, y: 20u8 },
            Orb { active: 1u8, x: 50u8, y: 60u8 },
            Orb { active: 1u8, x: 100u8, y: 120u8 },
            Orb { active: 1u8, x: 150u8, y: 180u8 },
        ];
        static mut BX: u8 = 52u8;
        static mut BY: u8 = 61u8;

        #[inline(never)]
        pub fn check_orbs() -> u8 {
            let mut hit: u8 = 0u8;
            for i in 0u8..4u8 {
                let dx = BX -% ORBS[i].x +% 6u8;
                if dx < 13u8 {
                    let dy = BY -% ORBS[i].y +% 5u8;
                    if dy < 11u8 {
                        hit = hit +% 1u8;
                    }
                }
            }
            hit
        }

        pub fn main() -> u8 {
            if check_orbs() == 1u8 { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #891");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #891");
    let fn_asm = out
        .asm_listing
        .split("\ncheck_orbs:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        (fn_asm.contains("sub (ix + 1)") || fn_asm.contains("sub (iy + 1)"))
            && !fn_asm.contains("sub d\n"),
        "issue #891: check_orbs must fold `ld d,(ix/iy+1); ld a,(BX); sub d` to `sub (ix/iy+1)`:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #891: Z80 VM execution must return 1");
}

#[test]
fn issue889_2byte_strided_volatile_ix_demotes_to_hl() {
    let src = r#"
        static mut GVRAM: [u8; 1024] = [0u8; 1024];

        #[inline(never)]
        pub fn clear_2x_rows(off: u16, rows: u8) {
            if rows == 0u8 {
                return;
            }
            let mut p = addr_of(GVRAM) +% off;
            unsafe {
                for _r in 0u8..rows {
                    mem_write_u8_volatile(p, 0xFFu8);
                    mem_write_u8_volatile(p +% 1u16, 0xFFu8);
                    p = p +% 80u16;
                }
            }
        }

        pub fn main() -> u8 {
            clear_2x_rows(10u16, 3u8);
            let ok = GVRAM[10] == 0xFFu8
                && GVRAM[11] == 0xFFu8
                && GVRAM[12] == 0u8
                && GVRAM[90] == 0xFFu8
                && GVRAM[91] == 0xFFu8
                && GVRAM[170] == 0xFFu8
                && GVRAM[171] == 0xFFu8
                && GVRAM[172] == 0u8;
            if ok { 1u8 } else { 0u8 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #889");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #889");
    let fn_asm = out
        .asm_listing
        .split("\nclear_2x_rows:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        fn_asm.contains("ld (hl), 0xFF")
            && fn_asm.contains("add hl, de")
            && !fn_asm.contains("add ix, de"),
        "issue #889: 2-byte strided volatile IX clear loop must demote to HL with stride-1:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #889: Z80 VM execution must return 1");
}
