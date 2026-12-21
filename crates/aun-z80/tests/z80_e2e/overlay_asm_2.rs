use super::*;

#[test]
fn z80_e2e_issue65_smc_overlay_tables_no_vtbl_and_clean_prologue() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam   @ 0x0100..0x9FFF;
            stack MainStack @ 0x9E00..0x9FFF;

            on_swap(ops: &const [LoadOp]) => mock_swap(ops);
        }

        extern "asm" {
            fn hal_copy_blob(blob_id: u8 in A, dst: u16 in DE) clobbers(AF, BC, DE, HL);
            fn hal_set_copy_len(len: u16 in HL) clobbers(HL);
        }

        fn mock_swap(ops: &const [LoadOp]) {
            let n: u16 = ops.len();
            let mut i: u16 = 0u16;
            while i < n {
                let op: LoadOp = ops[i];
                hal_set_copy_len(op.size);
                hal_copy_blob(op.blob_id, op.dst);
                i = i +% 1u16;
            }
        }

        #[dispatch(patchable)]
        machine Game {
            state Title { cursor: u8 };
            #[swap_boundary]
            state Stage1 { hp: u8 };
            #[swap_boundary]
            state Stage2 { wave: u8 };

            transitions {
                Title -> Stage1;
                Stage1 -> Stage2;
                Stage2 -> Title;
            }

            on Title {
                fn init(&mut self) -> u8 { 1u8 }
                fn tick(&mut self) -> u8 { self.cursor +% 10u8 }
                fn draw(&mut self) -> u8 { 2u8 }
                fn hit(&mut self) -> u8 { 3u8 }
                fn bonus(&mut self) { }
            }

            on Stage1 {
                fn init(&mut self) -> u8 { 11u8 }
                fn tick(&mut self) -> u8 { self.hp +% 20u8 }
                fn draw(&mut self) -> u8 { 12u8 }
                fn hit(&mut self) -> u8 { 13u8 }
                fn bonus(&mut self) {
                    goto Stage2 { wave: 7u8 };
                }
            }

            on Stage2 {
                fn init(&mut self) -> u8 { 21u8 }
                fn tick(&mut self) -> u8 { self.wave +% 30u8 }
                fn draw(&mut self) -> u8 { 22u8 }
                fn hit(&mut self) -> u8 { 23u8 }
                fn bonus(&mut self) {
                    goto Title { cursor: 9u8 };
                }
            }
        }

        pub fn main() -> u16 {
            let mut g: Game = Game::new();
            let mut sum: u16 = 0u16;
            // Title (initial)
            sum = sum +% (g.init() as u16) +% (g.tick() as u16) +% (g.draw() as u16)
                +% (g.hit() as u16);
            g.bonus();
            // Dynamic transition Title -> Stage1
            g.goto(Stage1 { hp: 5u8 });
            sum = sum +% (g.init() as u16) +% (g.tick() as u16) +% (g.draw() as u16)
                +% (g.hit() as u16);
            // Static transition Stage1 -> Stage2 (tail-exiting Stage1 overlay)
            g.bonus();
            // Now in Stage2
            sum = sum +% (g.init() as u16) +% (g.tick() as u16) +% (g.draw() as u16)
                +% (g.hit() as u16);
            // Static transition Stage2 -> Title (tail-exiting Stage2 overlay)
            g.bonus();
            sum = sum +% (g.tick() as u16);
            sum
        }
    "#;

    let hal_asm = r#"
        .area _CODE
        .globl hal_set_copy_len
        .globl hal_copy_blob
    hal_set_copy_len:
        ld (_copy_len), hl
        ret
    hal_copy_blob:
        ; src = 0xA000 + blob_id * 0x0400
        ld l, #0
        add a, a
        add a, a
        add a, #0xA0
        ld h, a
        ld bc, (_copy_len)
        ld a, b
        or c
        ret z
        ldir
        ret
        .area _DATA
    _copy_len:
        .ds 2
    "#;

    let prog = aun_front::compile_str(0, src).expect("front compile");
    let ext = vec![aun_z80::ExternalAsm {
        name: "hal.s".to_string(),
        source: hal_asm.to_string(),
        owner_state: None,
        is_startup: false,
    }];
    let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
        .expect("compile_z80_with_external_asms");

    // 1. No unused *_vtbl_* emitted for #[dispatch(patchable)] machine!
    assert!(
        !out.symbols.keys().any(|k| k.contains("_vtbl_")),
        "expected zero *_vtbl_* symbols for #[dispatch(patchable)] machine, found: {:?}",
        out.symbols
            .keys()
            .filter(|k| k.contains("_vtbl_"))
            .collect::<Vec<_>>()
    );
    assert!(!out.asm_listing.contains("_vtbl_"));

    // 2. Contiguous Game_disp_base + Game_disp_* slots (3-byte stride) and shared binder!
    assert!(out.symbols.contains_key("Game_disp_base"));
    assert!(out.symbols.contains_key("__aun_smc_bind_Game"));
    let base = out.symbols["Game_disp_base"];
    let mut disp_addrs: Vec<u16> = ["bonus", "draw", "hit", "init", "tick"]
        .iter()
        .map(|m| out.symbols[&format!("Game_disp_{m}")])
        .collect();
    disp_addrs.sort_unstable();
    assert_eq!(disp_addrs[0], base);
    for w in disp_addrs.windows(2) {
        assert_eq!(
            w[1] - w[0],
            3,
            "SMC dispatch slots must be contiguous 3B JPs"
        );
    }

    // 3. Per-state SMC tables for Stage1 & Stage2 live in their overlay blobs, NOT Resident!
    assert!(
        out.symbols.contains_key("Game_smc_tbl_s0"),
        "Title (Resident) SMC table should live in Resident"
    );
    assert!(
        !out.symbols.contains_key("Game_smc_tbl_s1"),
        "Stage1 (overlay) SMC table must NOT live in Resident"
    );
    assert!(
        !out.symbols.contains_key("Game_smc_tbl_s2"),
        "Stage2 (overlay) SMC table must NOT live in Resident"
    );
    let has_s1_ovl = out
        .overlays
        .iter()
        .any(|o| o.symbols.contains_key("Game_smc_tbl_s1"));
    let has_s2_ovl = out
        .overlays
        .iter()
        .any(|o| o.symbols.contains_key("Game_smc_tbl_s2"));
    assert!(has_s1_ovl, "expected Game_smc_tbl_s1 inside Stage1 overlay");
    assert!(has_s2_ovl, "expected Game_smc_tbl_s2 inside Stage2 overlay");
    assert!(
        !out.asm_listing.contains("+1), hl"),
        "Resident should use __aun_smc_bind_Game instead of inline ld (disp+1), hl chains"
    );

    // 4. Dynamic transition prologue without on_exit should NOT emit redundant stack shuffles!
    assert!(
        !out.asm_listing
            .contains("pop de\n    pop af\n    push af\n    push de"),
        "redundant old_state reload should be omitted when machine has no on_exit"
    );

    // 5. Execute on Z80 emulator with mock overlay loader and verify exact results!
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for ovl in &out.overlays {
        let src_slot = 0xA000 + (ovl.id as usize) * 0x0400;
        cpu.ram[src_slot..src_slot + ovl.bin.len()].copy_from_slice(&ovl.bin);
    }
    cpu.sp = 0x9FFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout on #65");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0x9FFF);
    // Title: 1 + (0+10) + 2 + 3 = 16
    // Stage1 (hp=5): 11 + 25 + 12 + 13 = 61
    // Stage2 (wave=7): 21 + 37 + 22 + 23 = 103
    // Title (cursor=9): tick = 19
    // Total = 16 + 61 + 103 + 19 = 199
    assert_eq!(cpu.hl(), 199);
}

#[test]
fn z80_e2e_issue66_bndry256_gap_backfill_minimizes_padding() {
    let make_src = |extra_pad_bytes: usize| {
        let mut s = String::from(
            r#"
        extern "asm" {
            fn lut_read(idx: u8 in A) -> u8 in A clobbers(AF, HL);
        }

        const T1: [u8; 71] = [1u8; 71];
        const T2: [u8; 53] = [2u8; 53];
        const T3: [u8; 37] = [3u8; 37];
        const T4: [u8; 29] = [4u8; 29];
        const T5: [u8; 19] = [5u8; 19];
        const T6: [u8; 13] = [6u8; 13];
        const T7: [u8; 7] = [7u8; 7];
        const T8: [u8; 3] = [8u8; 3];
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str(&format!(
                "        const EXTRA: [u8; {extra_pad_bytes}] = [9u8; {extra_pad_bytes}];\n"
            ));
        }
        s.push_str(
            r#"
        pub fn helper_a(x: u8) -> u8 {
            T1[x as u16] +% T2[x as u16] +% T3[x as u16] +% T4[x as u16]
        }

        pub fn helper_b(x: u8) -> u8 {
            T5[x as u16] +% T6[x as u16] +% T7[x as u16] +% T8[x as u16]
        }

        pub fn main() -> u16 {
            let mut acc: u16 = 0u16;
            acc = acc +% (helper_a(1u8) as u16);
            acc = acc +% (helper_b(1u8) as u16);
            acc = acc +% (lut_read(0u8) as u16);
            acc = acc +% (lut_read(5u8) as u16);
            acc = acc +% (lut_read(255u8) as u16);
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str("            acc = acc +% (EXTRA[0] as u16);\n");
        }
        s.push_str(
            r#"            acc
        }
"#,
        );
        s
    };

    let mut lut_src = String::from(
        r#"
        .area _CODE
        .globl lut_read
        .globl _aligned_lut
        .bndry 256
    _aligned_lut:
"#,
    );
    for row in 0..16 {
        let vals: Vec<String> = (0..16)
            .map(|c| format!("0x{:02X}", ((row * 16 + c) & 0xFF) as u8))
            .collect();
        lut_src.push_str(&format!("        .db {}\n", vals.join(", ")));
    }
    lut_src.push_str(
        r#"    lut_read:
        ld h, #>_aligned_lut
        ld l, a
        ld a, (hl)
        ret
"#,
    );

    let ext = vec![aun_z80::ExternalAsm {
        name: "lut256.s".to_string(),
        source: lut_src,
        owner_state: None,
        is_startup: false,
    }];

    // Compile base version and +1B / +17B / +64B versions to verify smooth growth (no +256B jump!).
    let mut sizes = Vec::new();
    for extra in [0usize, 1, 17, 64] {
        let src = make_src(extra);
        let prog = aun_front::compile_str(0, &src).expect("front");
        let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
            .expect("compile_z80_with_external_asms");

        let lut_addr = out.symbols["_aligned_lut"];
        assert_eq!(
            lut_addr & 0x00FF,
            0,
            "_aligned_lut must remain 256B-aligned (got 0x{lut_addr:04X})"
        );
        // Backfilling should place _aligned_lut at 0x0200 (after filling the 0x0106..0x0200 gap
        // with relocatable Aun chunks), NOT after all code!
        assert_eq!(
            lut_addr, 0x0200,
            "expected gap-backfilling to place _aligned_lut at 0x0200, got 0x{lut_addr:04X}"
        );
        sizes.push(out.resident_bin.len());

        // Execute on Z80 emulator and verify runtime correctness!
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 50_000, "Z80 timeout on #66 (extra={extra})");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        // helper_a = 1+2+3+4 = 10, helper_b = 5+6+7+8 = 26, lut(0)+lut(5)+lut(255) = 0+5+255 = 260
        // base = 296; with EXTRA[0]=9 => 305
        let expected = if extra == 0 { 296 } else { 305 };
        assert_eq!(cpu.hl(), expected);
    }

    // Adding 1 byte of data (+small load in main) must NEVER cause a +256B boundary jump!
    let delta_1 = sizes[1].abs_diff(sizes[0]);
    assert!(
        delta_1 < 32,
        "expected smooth size growth when adding 1B of data (no +256B jump), got sizes={sizes:?}"
    );
    let delta_64 = sizes[3].abs_diff(sizes[0]);
    assert!(
        delta_64 < 96,
        "expected smooth size growth when adding 64B of data, got sizes={sizes:?}"
    );
}

#[test]
fn z80_e2e_gap_backfill_works_after_a_startup_that_uses_org() {
    let make_src = |extra_pad_bytes: usize| {
        let mut s = String::from(
            r#"
        extern "asm" {
            fn lut_read(idx: u8 in A) -> u8 in A clobbers(AF, HL);
        }

        const T1: [u8; 71] = [1u8; 71];
        const T2: [u8; 53] = [2u8; 53];
        const T3: [u8; 37] = [3u8; 37];
        const T4: [u8; 29] = [4u8; 29];
        const T5: [u8; 19] = [5u8; 19];
        const T6: [u8; 13] = [6u8; 13];
        const T7: [u8; 7] = [7u8; 7];
        const T8: [u8; 3] = [8u8; 3];
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str(&format!(
                "        const EXTRA: [u8; {extra_pad_bytes}] = [9u8; {extra_pad_bytes}];\n"
            ));
        }
        s.push_str(
            r#"
        pub fn helper_a(x: u8) -> u8 {
            T1[x as u16] +% T2[x as u16] +% T3[x as u16] +% T4[x as u16]
        }

        pub fn helper_b(x: u8) -> u8 {
            T5[x as u16] +% T6[x as u16] +% T7[x as u16] +% T8[x as u16]
        }

        pub fn main() -> u16 {
            let mut acc: u16 = 0u16;
            acc = acc +% (helper_a(1u8) as u16);
            acc = acc +% (helper_b(1u8) as u16);
            acc = acc +% (lut_read(0u8) as u16);
            acc = acc +% (lut_read(5u8) as u16);
            acc = acc +% (lut_read(255u8) as u16);
"#,
        );
        if extra_pad_bytes > 0 {
            s.push_str("            acc = acc +% (EXTRA[0] as u16);\n");
        }
        s.push_str(
            r#"            acc
        }
"#,
        );
        s
    };

    let mut lut_src = String::from(
        r#"
        .area _CODE
        .globl lut_read
        .globl _aligned_lut
        .bndry 256
    _aligned_lut:
"#,
    );
    for row in 0..16 {
        let vals: Vec<String> = (0..16)
            .map(|c| format!("0x{:02X}", ((row * 16 + c) & 0xFF) as u8))
            .collect();
        lut_src.push_str(&format!("        .db {}\n", vals.join(", ")));
    }
    lut_src.push_str(
        r#"    lut_read:
        ld h, #>_aligned_lut
        ld l, a
        ld a, (hl)
        ret
"#,
    );

    let crt0 = r#"
        .globl _vectors
        .area _HEADER (ABS)
        .org 0x0100
    _start:
        jp _boot
        .org 0x0200
    _vectors:
        .dw 0, 0, 0, 0, 0, 0, 0, 0
        .area _CODE
    _boot:
        call __aun_startup_init
        jp main
"#;

    let ext = vec![
        aun_z80::ExternalAsm {
            name: "crt0.s".to_string(),
            source: crt0.to_string(),
            owner_state: None,
            is_startup: true,
        },
        aun_z80::ExternalAsm {
            name: "lut256.s".to_string(),
            source: lut_src,
            owner_state: None,
            is_startup: false,
        },
    ];

    // Compile base version and +1B / +17B / +64B versions to verify smooth growth (no +256B jump!).
    let mut sizes = Vec::new();
    for extra in [0usize, 1, 17, 64] {
        let src = make_src(extra);
        let prog = aun_front::compile_str(0, &src).expect("front");
        let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
            .expect("compile_z80_with_external_asms");

        let lut_addr = out.symbols["_aligned_lut"];
        assert_eq!(
            lut_addr & 0x00FF,
            0,
            "_aligned_lut must remain 256B-aligned (got 0x{lut_addr:04X})"
        );
        // The startup ends past the vector table at 0x0210; relocatable chunks fill the rest of
        // that page, so the table lands on the very next boundary.
        assert_eq!(out.symbols["_vectors"], 0x0200);
        assert_eq!(
            lut_addr, 0x0300,
            "expected gap-backfilling to place _aligned_lut at 0x0300, got 0x{lut_addr:04X}"
        );
        sizes.push(out.resident_bin.len());

        // Execute on Z80 emulator and verify runtime correctness!
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(
                cpu.steps < 50_000,
                "Z80 timeout with org startup (extra={extra})"
            );
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        // helper_a = 1+2+3+4 = 10, helper_b = 5+6+7+8 = 26, lut(0)+lut(5)+lut(255) = 0+5+255 = 260
        // base = 296; with EXTRA[0]=9 => 305
        let expected = if extra == 0 { 296 } else { 305 };
        assert_eq!(cpu.hl(), expected);
    }

    // Adding 1 byte of data (+small load in main) must NEVER cause a +256B boundary jump!
    let delta_1 = sizes[1].abs_diff(sizes[0]);
    assert!(
        delta_1 < 32,
        "expected smooth size growth when adding 1B of data (no +256B jump), got sizes={sizes:?}"
    );
    let delta_64 = sizes[3].abs_diff(sizes[0]);
    assert!(
        delta_64 < 96,
        "expected smooth size growth when adding 64B of data, got sizes={sizes:?}"
    );
}

#[test]
fn z80_e2e_issue68_state_dispatch_canonical_param_slots_no_clobber() {
    let src = r#"
        static mut LAST_TIDX: u8 = 0u8;
        static mut LAST_PTR: u16 = 0u16;

        fn pad_s1(a: u16, b: u16) -> u16 { a +% b }
        fn pad_s2(a: u16) -> u16 { a +% 1u16 }

        #[dispatch(patchable)]
        machine Game {
            state Boot { x: u8 };
            state Stage1 { hp: u8 };
            state Stage2 { wave: u8 };
            state Stage3 { boss: u8 };

            transitions {
                Boot -> Stage1;
                Stage1 -> Stage2;
                Stage2 -> Stage3;
                Stage3 -> Boot;
            }

            on Boot {
                fn on_target_hit(&mut self, tidx: u8, b_addr: u16) -> u16 {
                    LAST_TIDX = tidx;
                    LAST_PTR = b_addr;
                    (tidx as u16) +% b_addr
                }
            }

            on Stage1 {
                fn on_target_hit(&mut self, tidx: u8, b_addr: u16) -> u16 {
                    let t: u16 = pad_s1(b_addr, self.hp as u16);
                    LAST_TIDX = tidx;
                    LAST_PTR = b_addr;
                    t +% (tidx as u16)
                }
            }

            on Stage2 {
                fn on_target_hit(&mut self, tidx: u8, b_addr: u16) -> u16 {
                    let t: u16 = pad_s2(b_addr);
                    LAST_TIDX = tidx;
                    LAST_PTR = b_addr;
                    t +% (tidx as u16) +% (self.wave as u16)
                }
            }

            on Stage3 {
                fn on_target_hit(&mut self, tidx: u8, b_addr: u16) -> u16 {
                    LAST_TIDX = tidx;
                    LAST_PTR = b_addr;
                    (tidx as u16) +% b_addr +% (self.boss as u16)
                }
            }
        }

        static mut G_GAME: Game;

        pub fn dispatch_hit(tidx: u8, b_addr: u16) -> u16 {
            G_GAME.on_target_hit(tidx, b_addr)
        }

        pub fn main() -> u16 {
            G_GAME = Game::new();
            let mut ok: u16 = 0u16;
            // Boot
            let r0: u16 = dispatch_hit(1u8, 0xEC00u16);
            if LAST_TIDX == 1u8 && LAST_PTR == 0xEC00u16 && r0 == 0xEC01u16 { ok = ok +% 1u16; }
            // Stage1
            G_GAME.goto(Stage1 { hp: 3u8 });
            let r1: u16 = dispatch_hit(2u8, 0xEC00u16);
            if LAST_TIDX == 2u8 && LAST_PTR == 0xEC00u16 && r1 == 0xEC05u16 { ok = ok +% 1u16; }
            // Stage2 (exact scenario from #68 where Stage3's b_addr high byte 0xEC clobbered Stage2's tidx!)
            G_GAME.goto(Stage2 { wave: 4u8 });
            let r2: u16 = dispatch_hit(3u8, 0xEC00u16);
            if LAST_TIDX == 3u8 && LAST_PTR == 0xEC00u16 && r2 == 0xEC08u16 { ok = ok +% 1u16; }
            // Stage3
            G_GAME.goto(Stage3 { boss: 5u8 });
            let r3: u16 = dispatch_hit(4u8, 0xEC00u16);
            if LAST_TIDX == 4u8 && LAST_PTR == 0xEC00u16 && r3 == 0xEC09u16 { ok = ok +% 1u16; }
            ok
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    // Verify dispatch_hit writes each argument ONCE (canonical shared param slots), not 4 times!
    let start = out
        .asm_listing
        .find("dispatch_hit:")
        .expect("missing dispatch_hit");
    let rest = &out.asm_listing[start..];
    // Stop at the next top-level label (another function or outlined helper) rather than
    // assuming `main:` immediately follows `dispatch_hit:`.
    let body: String = rest
        .lines()
        .enumerate()
        .take_while(|&(i, l)| {
            i == 0
                || !(!l.starts_with(' ')
                    && !l.starts_with('\t')
                    && l.trim_end().ends_with(':')
                    && !l.starts_with("dispatch_hit_"))
        })
        .map(|(_, l)| l)
        .collect::<Vec<_>>()
        .join("\n");
    let store_a_cnt = body
        .lines()
        .filter(|l| l.trim().starts_with("ld (") && l.trim().ends_with(", a"))
        .count();
    let store_hl_cnt = body
        .lines()
        .filter(|l| {
            let l = l.trim();
            l.starts_with("ld (") && (l.ends_with(", hl") || l.ends_with(", de"))
        })
        .count();
    assert_eq!(
        store_a_cnt, 1,
        "expected exactly 1 store for arg0 (u8) in dispatch_hit, got {store_a_cnt}:\n{body}"
    );
    assert_eq!(
        store_hl_cnt, 1,
        "expected exactly 1 store for arg1 (u16) in dispatch_hit, got {store_hl_cnt}:\n{body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #68");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    assert_eq!(
        cpu.hl(),
        4,
        "all 4 state dispatches must receive exact unclobbered (tidx, 0xEC00)"
    );
}

#[test]
fn z80_e2e_issue88_sdasz80_enforces_cycle_and_stack_budgets() {
    let cycles = r#"
        static mut A: u16 = 0u16;
        #[budget(10T)]
        pub fn f() { A = A +% 1u16; A = A +% A; }
        pub fn main() { f(); }
    "#;
    let unbounded = r#"
        static mut A: u8 = 0u8;
        #[budget(10000T)]
        pub fn f() { while A != 0u8 { A = A -% 1u8; } }
        pub fn main() { f(); }
    "#;
    let stack = r#"
        target t : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0x7FFC..0x7FFF;
        }
        static mut A: u8 = 0u8;
        #[inline(never)] fn d() { A = A +% 1u8; }
        #[inline(never)] fn c() { d(); d(); A = A +% 1u8; }
        #[inline(never)] fn b() { c(); c(); A = A +% 1u8; }
        #[inline(never)] fn a() { b(); b(); A = A +% 1u8; }
        pub fn main() { a(); }
    "#;
    for (src, diagnostic) in [
        (cycles, "exceeds cycle budget"),
        (unbounded, "contains unbounded loop"),
        (stack, "exceeds stack `MainStack` budget (4 bytes)"),
    ] {
        let prog = aun_front::compile_str(0, src).expect("front");
        for opts in [CompileOptions::debug(), CompileOptions::release()] {
            let bin_err = aun_z80::compile_z80_with_options(&prog, &[], opts.clone()).unwrap_err();
            assert!(bin_err.contains(diagnostic), "bin: {bin_err}");
            let err = compile_z80_sdasz80("budget", &prog, opts).unwrap_err();
            assert!(err.contains(diagnostic), "sdasz80: {err}");
        }
    }
    // Accept sufficiently large limits as well as rejecting small ones.
    for src in [
        cycles.replace("10T", "10000T"),
        stack.replace("0x7FFC", "0x7F00"),
    ] {
        let prog = aun_front::compile_str(0, &src).expect("front");
        compile_z80_sdasz80("budget_ok", &prog, CompileOptions::release())
            .expect("adequate budget");
    }
}

#[test]
fn z80_e2e_issue88_sdasz80_requires_external_budget_contracts() {
    let source = |attr: &str, budget: u32| {
        format!(
            r#"
        extern "asm" {{ {attr} fn ext(); }}
        #[budget({budget}T)] pub fn f() {{ ext(); }}
        pub fn main() {{ f(); }}
    "#
        )
    };
    for attr in ["", "#[max_iters(8)]"] {
        let prog = aun_front::compile_str(0, &source(attr, 10000)).expect("front");
        let err = compile_z80_sdasz80("unknown", &prog, CompileOptions::release()).unwrap_err();
        assert!(err.contains("supply #[wcet(...)]"), "{err}");
    }
    let prog = aun_front::compile_str(0, &source("#[wcet(1200T)]", 100)).expect("front");
    let err = compile_z80_sdasz80("tight", &prog, CompileOptions::release()).unwrap_err();
    assert!(err.contains("exceeds cycle budget"), "{err}");
    let prog = aun_front::compile_str(0, &source("#[wcet(1200T)]", 2000)).expect("front");
    compile_z80_sdasz80("contract", &prog, CompileOptions::release()).expect("WCET contract");
    // An unavailable external body must not make a declared stack limit look verified.
    let src = format!(
        r#"
        target t : z80 {{
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0x7E00..0x7FFF;
        }}
        {}
    "#,
        source("#[wcet(1200T)]", 2000)
    );
    let prog = aun_front::compile_str(0, &src).expect("front");
    let (_, _, stack) =
        compile_z80_sdasz80("unknown_stack", &prog, CompileOptions::release()).unwrap();
    assert!(stack.max_stack_bytes.is_none());
    assert!(stack.unknowns.iter().any(|unknown| unknown.symbol == "ext"));
    // Without a declared budget, external assembly remains usable without a contract.
    let prog = aun_front::compile_str(0, "extern \"asm\" { fn ext(); } pub fn main() { ext(); }")
        .expect("front");
    compile_z80_sdasz80("no_budget", &prog, CompileOptions::release()).expect("no budget");
}

#[test]
fn z80_e2e_issue86_nominal_enums_keep_integer_layout_and_asm_abi() {
    let src = r#"
        enum Sfx: u8 { None = 0, Flip = 7 }
        enum Code: u16 { Start = 257, Next = 258 }
        struct Packet { tag: Sfx, code: Code }
        static INIT: Packet = Packet { tag: Sfx::Flip, code: Code::Next };
        static mut RESULT: u16;
        extern "asm" { fn _echo(v: Sfx in A) -> Sfx in A; }
        fn get_code() -> Code { INIT.code }
        pub fn main() {
            let s: Sfx = _echo(INIT.tag);
            RESULT = (get_code() as u16) +% (s as u16);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&p, &["_echo:\n ret\n"], opts).expect("z80");
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        for g in &p.globals {
            if let Some(loc) = out.globals.iter().find(|o| o.name == g.name) {
                cpu.ram[loc.addr as usize..loc.addr as usize + g.init.len()]
                    .copy_from_slice(&g.init);
            }
        }
        cpu.call(&mut hal, out.symbols["main"], 0, 10000);
        let r = out
            .globals
            .iter()
            .find(|g| g.name == "RESULT")
            .unwrap()
            .addr;
        assert_eq!(u16::from_le_bytes([cpu.read8(r), cpu.read8(r + 1)]), 265);
    }
}

#[test]
fn z80_e2e_issue75_overlay_ptr_in_ix_abi() {
    let src = r#"
        target ovl_ix : z80 {
            space MainRam : flat @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => copy_swap(ops);
        }

        struct Ball {
            x: i16,
            y: i16,
            vx: i16,
            vy: i16,
            flags: u8,
            pad: [u8; 24],
        }
        static mut BALLS: [Ball; 3] = [Ball { x: 0i16, y: 0i16, vx: 0i16, vy: 0i16, flags: 0u8, pad: [0u8; 24] }; 3];

        fn copy_swap(ops: &const [LoadOp]) {
            let _ = ops.len();
        }

        #[inline(never)]
        fn resident_bump(bi: u16) -> i16 {
            BALLS[bi].x = BALLS[bi].x +% BALLS[bi].vx;
            BALLS[bi].y = BALLS[bi].y +% BALLS[bi].vy;
            BALLS[bi].x +% BALLS[bi].y
        }

        #[inline(never)]
        fn stage1_check_target(bi: u16) -> i16 {
            BALLS[bi].vx = BALLS[bi].vx +% 1i16;
            BALLS[bi].vy = BALLS[bi].vy +% 2i16;
            BALLS[bi].x +% BALLS[bi].vx +% BALLS[bi].vy
        }

        #[inline(never)]
        fn stage1_driver(bi: u16) -> i16 {
            let a: i16 = stage1_check_target(bi);
            let b: i16 = resident_bump(bi);
            BALLS[bi].x = BALLS[bi].x +% 1i16;
            a +% b
        }

        machine Game {
            state Idle;
            #[swap_boundary]
            state Stage1;
            transitions {
                Idle -> Stage1;
                Stage1 -> Idle;
            }
            on Idle {}
            on Stage1 {
                fn step_ball(&mut self, bi: u16) -> i16 {
                    stage1_driver(bi)
                }
            }
        }
        static mut G: Game = Game::Idle;

        pub fn init_ball(bi: u16, x: i16, y: i16, vx: i16, vy: i16) {
            BALLS[bi].x = x;
            BALLS[bi].y = y;
            BALLS[bi].vx = vx;
            BALLS[bi].vy = vy;
        }

        pub fn resident_use(bi: u16) -> i16 {
            resident_bump(bi)
        }

        pub fn run_step(bi: u16) -> i16 {
            G.goto(Stage1);
            G.step_ball(bi)
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release");
    let ovl = out
        .overlays
        .iter()
        .find(|o| o.state_name.contains("Stage1"))
        .expect("Stage1 overlay");
    // Overlay caller `step_ball` has `IX = &BALLS[bi]` (via static-elem hoisting or forwarding):
    // both overlay->resident (`resident_bump__ix`) and same-overlay (`stage1_check_target`)
    // must receive `IX` directly without recomputing `bi * 33`.
    assert!(
        ovl.asm_listing.contains("call resident_bump__ix"),
        "overlay should call resident_bump__ix:\nRES:\n{}\nOVL:\n{}",
        out.asm_listing,
        ovl.asm_listing
    );
    let check_body = ovl
        .asm_listing
        .split("stage1_check_target:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !check_body.contains("push ix") && !check_body.contains("add a, a"),
        "same-overlay private stage1_check_target should use direct IX-only fast ABI:\n{}",
        ovl.asm_listing
    );
}

#[test]
fn z80_e2e_issue152_secondary_overlay_origin_excludes_sibling_state_buffers() {
    // #152: Mutually exclusive sibling states with differently sized state_buffers in a
    // shared secondary space must compute each state's secondary overlay origin from only
    // the globals simultaneously live with that state (not the global max across siblings).
    let src = r#"
        target pc88_i152 : z80 {
            space MainRam : flat @ 0x0100..0x03FF;
            space HighMainRam : flat @ 0xC000..0xEFFF;
            stack MainStack @ 0xBF00..0xBFFF;
            on_swap(ops: &const [LoadOp]) => noop_swap(ops);
        }

        fn noop_swap(ops: &const [LoadOp]) {
            let _ = ops.len();
        }

        const BIG_LUT: [u8; 768] = [42u8; 768];

        machine Game {
            state Play {
                #[swap_boundary]
                state Stage1 {
                    #[space(HighMainRam)]
                    static mut ANIM_PACK: [u8; 6656];
                }
                #[swap_boundary(MainRam, HighMainRam)]
                state Stage5A {
                    #[space(HighMainRam)]
                    static mut ANIM_PACK: [u8; 2560];
                }
                initial Stage1;
            }
            initial Play;

            on Play::Stage1 {
                fn tick(&mut self) -> u8 {
                    ANIM_PACK[0u16] = 1u8;
                    ANIM_PACK[0u16]
                }
            }

            on Play::Stage5A {
                fn tick(&mut self) -> u8 {
                    ANIM_PACK[0u16] = BIG_LUT[ANIM_PACK[1u16] as u16];
                    ANIM_PACK[0u16]
                }
            }
        }

        static mut G: Game;

        pub fn main_entry() -> u8 {
            G.goto(Play::Stage5A);
            G.tick()
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");
    let sec_blob = out
        .overlays
        .iter()
        .find(|b| b.state_name.contains("Stage5A") && b.space_name == "HighMainRam")
        .expect("Stage5A should spill into HighMainRam");
    assert_eq!(
        sec_blob.origin, 0xCA00,
        "Stage5A secondary overlay should start right after Stage5A::ANIM_PACK (0xC000 + 2560 = 0xCA00), not after sibling Stage1::ANIM_PACK (0xDA00); got 0x{:04X}",
        sec_blob.origin
    );
}

#[test]
fn z80_e2e_issue161_size_goal_shares_resident_memzero_across_overlays() {
    let src = r#"
        struct BigState {
            flag: u8 = 0u8,
            buf: [u8; 24],
            tail: u8 = 0u8,
        }
        static mut A_STATE: BigState;
        static mut B_STATE: BigState;
        static mut C_STATE: BigState;

        pub fn reset_a(v: u8) {
            A_STATE = BigState { flag: v, .. };
        }
        pub fn reset_b(v: u8) {
            B_STATE = BigState { flag: v, .. };
        }
        pub fn reset_c(v: u8) {
            C_STATE = BigState { flag: v, .. };
        }
        pub fn check() -> u8 {
            A_STATE.flag +% A_STATE.buf[12] +% B_STATE.flag +% B_STATE.buf[23] +% C_STATE.flag +% C_STATE.tail
        }
    "#;
    let mut prog_size = aun_front::compile_str(0, src).expect("front");
    prog_size.opt_goal = aun_ir::OptGoal::Size;
    let out_size = aun_z80::compile_z80_with_options(&prog_size, &[], CompileOptions::release())
        .expect("z80 size");

    let mut prog_speed = aun_front::compile_str(0, src).expect("front speed");
    prog_speed.opt_goal = aun_ir::OptGoal::Speed;
    let out_speed = aun_z80::compile_z80_with_options(&prog_speed, &[], CompileOptions::release())
        .expect("z80 speed");

    assert!(
        out_size.asm_listing.contains("__aun_memzero8"),
        "OptGoal::Size with 3 reset sites should emit shared __aun_memzero8:\n{}",
        out_size.asm_listing
    );
    assert!(
        !out_speed.asm_listing.contains("__aun_memzero8"),
        "OptGoal::Speed should keep inline ldir:\n{}",
        out_speed.asm_listing
    );
    assert!(
        out_size.resident_bin.len() <= out_speed.resident_bin.len(),
        "size mode ({} B) should be <= speed mode ({} B)",
        out_size.resident_bin.len(),
        out_speed.resident_bin.len()
    );

    // Execute on Z80 emulator: pre-fill RAM with 0xFF and verify all 3 resets zero the padding.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out_size.code_origin as usize
        ..out_size.code_origin as usize + out_size.resident_bin.len()]
        .copy_from_slice(&out_size.resident_bin);
    for sym in ["A_STATE", "B_STATE", "C_STATE"] {
        let addr = out_size.symbols[sym] as usize;
        for b in &mut cpu.ram[addr..addr + 26] {
            *b = 0xFF;
        }
    }
    cpu.a = 3;
    cpu.call(&mut hal, out_size.symbols["reset_a"], 0, 20_000);
    cpu.a = 5;
    cpu.call(&mut hal, out_size.symbols["reset_b"], 0, 20_000);
    cpu.a = 7;
    cpu.call(&mut hal, out_size.symbols["reset_c"], 0, 20_000);
    cpu.call(&mut hal, out_size.symbols["check"], 0, 20_000);
    assert_eq!(cpu.a, 15);
}

#[test]
fn z80_e2e_issue159_cross_unit_extern_static_exports_global_in_sdasz80() {
    let owner_src = r#"
        target Demo : z80 {
            space MainRam @ 0xC000..0xFFFF;
            space HighMainRam @ 0xC600..0xCFFF;
        }
        #[export_asm_layout]
        #[space(HighMainRam)]
        static mut STAGE_TEXT_BUF: [u8; 16];
        pub static mut PUB_RAM: u8 = 0u8;
        pub const PUB_LUT: [u8; 4] = [10u8, 20u8, 30u8, 40u8];

        pub fn owner_init() {
            STAGE_TEXT_BUF[0] = 1u8;
        }
    "#;
    let owner_prog = aun_front::compile_str(0, owner_src).expect("owner front");
    let (owner_sdas, owner_ram, _) =
        aun_z80::compile_z80_sdasz80("owner", &owner_prog, CompileOptions::release())
            .expect("owner sdasz80");

    assert!(
        owner_sdas.contains(".globl  STAGE_TEXT_BUF"),
        "owner must export .globl STAGE_TEXT_BUF:\n{owner_sdas}"
    );
    assert!(
        owner_sdas.contains("STAGE_TEXT_BUF == 0xC600"),
        "owner must emit global equate STAGE_TEXT_BUF == 0xC600:\n{owner_sdas}"
    );
    assert!(
        !owner_sdas.contains("STAGE_TEXT_BUF = 0xC600"),
        "owner must not emit conflicting local equate STAGE_TEXT_BUF = 0xC600:\n{owner_sdas}"
    );
    assert!(
        owner_sdas.contains(".globl  PUB_RAM")
            && owner_sdas.contains("PUB_RAM == __aun_ram + 0x0000"),
        "owner must export relocatable pub static PUB_RAM:\n{owner_sdas}"
    );
    assert!(
        owner_ram >= 1,
        "unreferenced pub static in _DATA must stay live (owner_ram={owner_ram})"
    );
    assert!(
        owner_sdas.contains(".globl  PUB_LUT") && owner_sdas.contains("\nPUB_LUT::\n"),
        "owner must export pub const ROM table PUB_LUT:\n{owner_sdas}"
    );

    let consumer_src = r#"
        target Demo : z80 {
            space MainRam @ 0xC000..0xFFFF;
            space HighMainRam @ 0xC600..0xCFFF;
        }
        extern {
            #[space(HighMainRam)]
        static mut STAGE_TEXT_BUF: [u8; 16];
            static mut PUB_RAM: u8;
            const PUB_LUT: [u8; 4];
        }

        pub fn consumer_step(i: u8) -> u8 {
            if i < 16u8 {
                STAGE_TEXT_BUF[i as u16] = PUB_RAM;
            }
            PUB_LUT[(i & 3u8) as u16]
        }
    "#;
    let consumer_prog = aun_front::compile_str(0, consumer_src).expect("consumer front");
    let (consumer_sdas, _, _) =
        aun_z80::compile_z80_sdasz80("consumer", &consumer_prog, CompileOptions::release())
            .expect("consumer sdasz80");

    for sym in ["STAGE_TEXT_BUF", "PUB_RAM", "PUB_LUT"] {
        assert!(
            consumer_sdas.contains(&format!(".globl  {sym}")),
            "consumer must import .globl {sym}:\n{consumer_sdas}"
        );
    }
    assert!(
        consumer_sdas.contains("STAGE_TEXT_BUF"),
        "consumer must reference STAGE_TEXT_BUF:\n{consumer_sdas}"
    );
}

#[test]
fn z80_e2e_issue171_entry_attr_pins_function_at_code_origin() {
    let src = r#"
        #[inline(never)]
        fn helper_above(x: u8) -> u8 {
            x +% 10u8
        }

        #[entry]
        pub fn scene_entry(x: u8) -> u8 {
            helper_above(x) +% 2u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0xC000,
            ram_base: 0xD000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80");
    assert_eq!(
        out.symbols.get("scene_entry").copied(),
        Some(0xC000),
        "#[entry] must pin scene_entry at code_origin 0xC000:\n{}",
        out.asm_listing
    );
    assert_ne!(
        out.symbols.get("helper_above").copied(),
        Some(0xC000),
        "helper_above must not displace scene_entry at 0xC000"
    );

    // Execute starting directly at 0xC000 with A = 5 -> expects A = 17.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[0xC000..0xC000 + out.resident_bin.len()].copy_from_slice(&out.resident_bin);
    cpu.sp = 0xEFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.a = 5;
    cpu.pc = 0xC000;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 10_000);
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 17);
}

#[test]
fn z80_e2e_issue174_pub_crate_fn_and_static_not_exported_in_sdasz80() {
    let src = r#"
        #[inline]
        pub(crate) fn disk_toc_valid(x: u8) -> bool {
            x == 0x42u8
        }
        pub(crate) static mut INTERNAL_STATE: u8 = 0u8;

        pub fn unit_entry(x: u8) -> u8 {
            if disk_toc_valid(x) {
                INTERNAL_STATE = 1u8;
                1u8
            } else {
                0u8
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let (sdas, _, _) =
        aun_z80::compile_z80_sdasz80("unit_a", &prog, CompileOptions::release()).expect("sdasz80");
    assert!(
        sdas.contains(".globl  _unit_entry"),
        "pub fn must still be exported:\n{sdas}"
    );
    assert!(
        !sdas.contains("_disk_toc_valid") && !sdas.contains(".globl  disk_toc_valid"),
        "pub(crate) fn must not export a linker symbol:\n{sdas}"
    );
    assert!(
        !sdas.contains(".globl  INTERNAL_STATE"),
        "pub(crate) static must not export a linker symbol:\n{sdas}"
    );
}

#[test]
fn z80_e2e_issue177_phase_a_asm_operands_labels_and_interpolation() {
    let src = r#"
        struct Ball {
            x: u8,
            y: u8,
            vx: u8,
        }

        const STEP_BONUS: u8 = 5u8;

        static mut G_BALL: Ball;

        pub fn main() -> u16 {
            G_BALL.x = 10u8;
            G_BALL.y = 20u8;
            G_BALL.vx = 4u8;
            let k: u8 = 3u8;
            let mut out_a: u8 = 0u8;
            let mut out_sz: u8 = 0u8;
            unsafe {
                asm!(
                    "; add vx + STEP_BONUS k times into A\n",
                    "ld b, a\n",
                    "ld a, ({G_BALL.vx})\n",
                    "ld c, a\n",
                    "xor a\n",
                    "1$:\n",
                    "add a, c\n",
                    "djnz 1$\n",
                    "add a, {STEP_BONUS}\n",
                    "ld l, {offset_of(Ball, vx)}\n",
                    "add a, l\n",
                    "ld l, {sizeof(Ball)}\n",
                    "jr .Ldone\n",
                    ".Ldone:\n",
                    in("a") k,
                    out("a") out_a,
                    out("l") out_sz,
                    clobbers(B, C, L, F),
                );
            }
            // out_a = 4 * 3 + 5 + offset_of(Ball, vx)=2 = 19 (0x13)
            // out_sz = sizeof(Ball) = 3 (0x03)
            return ((out_sz as u16) << 8u16) | (out_a as u16);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #177 Phase A");
    let out = compile_z80(&prog).expect("z80 compile #177 Phase A");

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
            "Z80 timeout on #177 Phase A:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x0313,
        "Z80 mismatch on #177 Phase A:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue177_phase_c_naked_state_method_direct_dispatch() {
    let src = r#"
        struct Ball {
            x: u8,
            vx: u8,
        }

        #[dispatch(patchable)]
        machine Game {
            state Stage1;
            state Stage2;
            transitions {
                Stage1 -> Stage2;
            }
            on Stage1 {
                #[naked]
                #[stack(2)]
                #[wcet(60T)]
                fn step_ball_fast(b: &mut Ball in HL) -> u8 in A clobbers(A, C, H, L, F) {
                    asm!(
                        "ld c, (hl)\n",
                        "inc hl\n",
                        "ld a, (hl)\n",
                        "add a, c\n",
                        "dec hl\n",
                        "ld (hl), a\n",
                        "ret\n",
                    );
                }
            }
            on Stage2 {
                #[naked]
                #[stack(2)]
                #[wcet(60T)]
                fn step_ball_fast(b: &mut Ball in HL) -> u8 in A clobbers(A, C, H, L, F) {
                    asm!(
                        "ld c, (hl)\n",
                        "inc hl\n",
                        "ld a, (hl)\n",
                        "add a, a\n",
                        "add a, c\n",
                        "dec hl\n",
                        "ld (hl), a\n",
                        "ret\n",
                    );
                }
            }
        }

        static mut G_GAME: Game;
        static mut G_BALL: Ball;

        pub fn main() -> u16 {
            G_GAME = Game::new();
            G_BALL.x = 10u8;
            G_BALL.vx = 4u8;
            // Stage1: x = 10 + 4 = 14 (0x0E)
            let r1: u8 = G_GAME.step_ball_fast(&mut G_BALL);
            G_GAME.goto(Stage2);
            // Stage2: x = 14 + 2*4 = 22 (0x16)
            let r2: u8 = G_GAME.step_ball_fast(&mut G_BALL);
            ((r1 as u16) << 8u16) | (r2 as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #177 Phase C");
    let out = compile_z80(&prog).expect("z80 compile #177 Phase C");
    assert!(
        out.asm_listing
            .contains("Game_disp_step_ball_fast:\n    jp Game__Stage1__step_ball_fast"),
        "SMC dispatch vector must jump directly to #[naked] state impl:\n{}",
        out.asm_listing
    );
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "#[naked] state method with #[stack(2)] must remain stack-bounded, unknowns={:?}",
        out.stack_analysis.unknowns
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
            "Z80 timeout on #177 Phase C:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x0E16,
        "Z80 mismatch on #177 Phase C:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue179_overlay_pub_fn_called_only_from_linked_asm() {
    let ext_src = r#"
        .area _CODE
        .globl _a_step
_a_step::
        ld a, #1
        jp _a_on_hit
"#;
    {
        let extra_attr = "#[export_name = \"_a_on_hit\"]";
        let src = format!(
            r#"
            target t : z80 {{
                space MainRam @ 0x0100..0xBFFF;
                stack MainStack @ 0xBF80..0xBFFF;
                on_swap(ops: &const [LoadOp]) => swap(ops);
            }}
            fn swap(ops: &const [LoadOp]) {{ let _n: u16 = ops.len(); }}
            static mut HITS: u8 = 0u8;
            impl M::A {{
                #[no_callback]
                extern "asm" {{
                    fn _a_step() clobbers(A, B, C, D, E, H, L, F);
                }}
                fn a_helper() {{ HITS = HITS +% 1u8; }}
                {extra_attr}
                fn a_on_hit(k: u8) {{
                    HITS = HITS +% k;
                    a_helper();
                }}
            }}
            machine M {{
                #[swap_boundary]
                state A;
                #[swap_boundary]
                state B;
                transitions {{ A -> B; B -> A; }}
                on A {{ fn step(&mut self) {{ _a_step(); }} }}
                on B {{ fn step(&mut self) {{}} }}
                initial A;
            }}
            static mut G_M: M = M::new();
            pub fn main() {{
                loop {{ G_M.step(); }}
            }}
        "#
        );
        let mut prog = aun_front::compile_str(0, &src).expect("front compile #179");
        let ext_syms: std::collections::HashSet<String> = ext_src
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .filter(|s| !s.is_empty() && !s.as_bytes()[0].is_ascii_digit())
            .map(str::to_string)
            .collect();
        let elim = aun_ir::opt::eliminate_dead_whole_program_bin(&mut prog, &ext_syms, None);
        assert!(
            !elim.iter().any(|e| e.name == "a_on_hit"),
            "issue #179 ({extra_attr}): a_on_hit must not be eliminated by DCE: {elim:?}"
        );
        let ext = aun_z80::ExternalAsm {
            name: "a.s".to_string(),
            source: ext_src.to_string(),
            owner_state: Some("M::A".to_string()),
            is_startup: false,
        };
        let out = aun_z80::compile_z80_with_external_asms(&prog, &[ext], CompileOptions::release())
            .unwrap_or_else(|e| panic!("issue #179 ({extra_attr}) compile failed: {e}"));
        assert!(
            !out.symbols.contains_key("a_on_hit"),
            "issue #179 ({extra_attr}): #[overlay(M::A)] a_on_hit must be placed in M::A overlay, not Resident"
        );
    }
}

#[test]
fn z80_e2e_issue180_multi_space_spilled_fn_calls_primary_overlay_asm() {
    // Primary space `MainRam` is tightly sized so `enter_stage_asm` (which calls
    // `[overlay_asm]` symbol `_stage5a_phys_enter` residing in primary `MainRam`)
    // spills into secondary space `HighMainRam`.
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0x0228;
            space HighMainRam @ 0xD000..0xDFFF;
            stack MainStack @ 0xBF80..0xBFFF;
            on_swap(ops: &const [LoadOp]) => swap(ops);
        }
        fn swap(ops: &const [LoadOp]) { let _n: u16 = ops.len(); }

        static mut ACC: u8 = 0u8;

        impl Game::Stage5A {
            #[no_callback]
            extern "asm" {
                fn _stage5a_phys_enter() clobbers(A, H, L);
            }

            #[inline(never)]
            fn big_stage5a_helper(x: u8) -> u8 {
                _stage5a_phys_enter();
                let mut a: u8 = x +% 1u8;
            a = a +% 2u8;
            a = a +% 3u8;
            a = a +% 4u8;
            a = a +% 5u8;
            a = a +% 6u8;
            a = a +% 7u8;
            a = a +% 8u8;
            ACC = ACC +% a;
            a
        }
        }

        machine Game {
            #[swap_boundary(MainRam, HighMainRam)]
            state Stage5A;
            #[swap_boundary(MainRam, HighMainRam)]
            state Stage5B;
            transitions { Stage5A -> Stage5B; Stage5B -> Stage5A; }
            on Stage5A {
                fn enter_stage_asm(&mut self) {
                    _stage5a_phys_enter();
                    let _r: u8 = big_stage5a_helper(1u8);
                }
            }
            on Stage5B {
                fn enter_stage_asm(&mut self) {}
            }
            initial Stage5A;
        }

        static mut G_GAME: Game = Game::new();

        pub fn main() {
            loop { G_GAME.enter_stage_asm(); }
        }
    "#;
    // Pad the `[overlay_asm]` in `MainRam` so `MainRam` cannot hold both the `.s`
    // and `big_stage5a_helper`, forcing `big_stage5a_helper` (which calls `_stage5a_phys_enter`)
    // to spill into `HighMainRam`.
    let mut ext_src = String::from(
        "        .area _CODE\n        .globl _stage5a_phys_enter\n_stage5a_phys_enter::\n",
    );
    for _ in 0..240 {
        ext_src.push_str("        nop\n");
    }
    ext_src.push_str("        ret\n");

    let prog = aun_front::compile_str(0, src).expect("front compile #180");
    let ext = aun_z80::ExternalAsm {
        name: "stage5a_phys.s".to_string(),
        source: ext_src,
        owner_state: Some("Game::Stage5A".to_string()),
        is_startup: false,
    };
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[ext],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("issue #180: multi-space spilled fn calling primary [overlay_asm] must link cleanly");
    assert!(
        out.overlays
            .iter()
            .any(|ov| ov.space_name == "HighMainRam" && !ov.bin.is_empty()),
        "expected Stage5A to spill at least one fn into HighMainRam"
    );
}

#[test]
fn z80_e2e_issue179_probe_blob_emits_overlay_pub_fn_aliases() {
    // Regression for reopened #179: when a machine has a multi-space sibling state
    // (`#[swap_boundary(MainRam, HighMainRam)]`), `probe_blob` assembles overlay blobs
    // during multi-space spill sizing and must inject `ovl_fn_aliases` (`_name` and
    // `#[export_name]`) before assembling `[overlay_asm]`.
    let src = r#"
        target t : z80 {
            space MainRam     @ 0x0100..0x0600;
            space HighMainRam @ 0xD800..0xDFFF;
            stack MainStack   @ 0xBF80..0xBFFF;
            on_swap(ops: &const [LoadOp]) => swap(ops);
        }
        fn swap(ops: &const [LoadOp]) { let _n: u16 = ops.len(); }
        static mut HITS: u8 = 0u8;

        impl Game::Play::Stage1 {
            #[no_callback]
            extern "asm" {
                fn _s1_step() clobbers(A, B, C, D, E, H, L, F);
            }

            #[export_name = "_stage1_asm_on_target_hit"]
            fn stage1_asm_on_target_hit(v: u8) {
                HITS = HITS +% v;
            }

            #[export_name = "_stage1_exp_hit"]
            fn stage1_exp_hit_impl(v: u8) {
                HITS = HITS +% v;
            }
        }

        machine Game {
            state Boot;
            state Play {
                #[swap_boundary]
                state Stage1;
                #[swap_boundary(MainRam, HighMainRam)]
                state Stage5A;
            }
            transitions {
                Boot -> Play::Stage1;
                Boot -> Play::Stage5A;
                Play::Stage1 -> Play::Stage5A;
            }
            on Boot {
                fn go(&mut self) { goto Play::Stage1; }
                fn go5a(&mut self) { goto Play::Stage5A; }
                fn tick(&mut self) {}
            }
            on Play::Stage1 {
                fn go(&mut self) {}
                fn go5a(&mut self) { goto Play::Stage5A; }
                fn tick(&mut self) { unsafe { _s1_step(); } }
            }
            on Play::Stage5A {
                fn go(&mut self) {}
                fn go5a(&mut self) {}
                fn tick(&mut self) { HITS = HITS +% 1u8; }
            }
        }

        static mut G: Game = Game::Boot;
        pub fn main() -> u8 {
            G.go();
            G.tick();
            G.go5a();
            G.tick();
            HITS
        }
    "#;
    let ext = aun_z80::ExternalAsm {
        name: "stage1_phys.s".to_string(),
        source: r#"
            .area _CODE
            .globl _s1_step
        _s1_step::
            ld a, #3
            call _stage1_asm_on_target_hit
            ld a, #4
            jp _stage1_exp_hit
        "#
        .to_string(),
        owner_state: Some("Game::Play::Stage1".to_string()),
        is_startup: false,
    };
    let prog = aun_front::compile_str(0, src).expect("front compile #179 probe_blob");
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[ext],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("reopened #179: probe_blob must emit overlay pub fn and #[export_name] aliases");
    assert!(
        out.overlays
            .iter()
            .any(|ov| ov.state_name == "Play::Stage1"),
        "expected Play::Stage1 overlay"
    );
}

#[test]
fn z80_e2e_issue193_smc_dispatch_binds_directly_to_tail_called_extern_asm() {
    let src = r#"
        extern "asm" {
            #[stack(2)]
            #[wcet(20T)]
            fn _asm_step_s1(x: u8 in A) -> u8 in A clobbers(A, F);
            #[stack(2)]
            #[wcet(20T)]
            fn _asm_step_s2(x: u8 in A) -> u8 in A clobbers(A, F);
        }

        #[dispatch(patchable)]
        machine Stage {
            state S1;
            state S2;
            transitions {
                S1 -> S2;
                S2 -> S1;
            }
            on S1 {
                fn step(&mut self, x: u8) -> u8 {
                    _asm_step_s1(x)
                }
            }
            on S2 {
                #[naked]
                #[stack(2)]
                #[wcet(20T)]
                fn step(x: u8 in A) -> u8 in A clobbers(A, F) {
                    asm!("jp {_asm_step_s2}\n");
                }
            }
        }

        static mut G_STAGE: Stage;

        pub fn main() -> u8 {
            G_STAGE = Stage::new();
            let a: u8 = G_STAGE.step(10u8); // S1: 10 + 1 = 11
            if a != 11u8 { return 1u8; }
            G_STAGE.goto(S2);
            let b: u8 = G_STAGE.step(10u8); // S2: 10 + 5 = 15
            if b != 15u8 { return 2u8; }
            G_STAGE.goto(S1);
            let c: u8 = G_STAGE.step(20u8); // S1: 20 + 1 = 21
            if c != 21u8 { return 3u8; }
            0u8
        }
    "#;
    let ext = aun_z80::ExternalAsm {
        name: "stage_ext.s".to_string(),
        source: r#"
            .area _CODE
            .globl _asm_step_s1
            .globl _asm_step_s2
        _asm_step_s1::
            inc a
            ret
        _asm_step_s2::
            add a, #5
            ret
        "#
        .to_string(),
        owner_state: None,
        is_startup: false,
    };
    let prog = aun_front::compile_str(0, src).expect("front compile #193");
    let out = aun_z80::compile_z80_with_external_asms(&prog, &[ext], CompileOptions::release())
        .expect("z80 compile #193");
    assert!(
        out.asm_listing
            .contains("Stage_disp_step:\n    jp _asm_step_s1"),
        "issue #193: initial SMC dispatch vector must jump directly to _asm_step_s1:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("Stage__S1__step:")
            && !out.asm_listing.contains("Stage__S2__step:"),
        "issue #193: redundant 3-byte forwarding stubs must be omitted:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("_asm_step_s2"),
        "issue #193: SMC transition/table must reference _asm_step_s2 directly:\n{}",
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #193");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #193 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue269_inline_asm_inlining_and_clobber_aware_regalloc() {
    let src = r#"
        struct Node {
            a: u8,
            b: u8,
            c: u8,
            d: u8,
        }
        static mut NODES: [Node; 4] = [
            Node { a: 0x84u8, b: 0x05u8, c: 0u8, d: 0u8 }; 4
        ];

        #[inline]
        fn rrca_labeled(x: u8) -> u8 {
            let mut r: u8 = 0u8;
            asm!(
                "or a\n jr z, 1$\n rrca\n1$:",
                in("a") x,
                out("a") r,
                clobbers(F),
            );
            r
        }

        #[inline]
        fn add_bc_asm(x: u8, y: u8) -> u8 {
            let mut r: u8 = 0u8;
            asm!(
                "ld a, b\n add a, c",
                in("b") x,
                in("c") y,
                out("a") r,
                clobbers(A, F),
            );
            r
        }

        #[inline(never)]
        pub fn run_precise(n: &mut Node) -> u8 {
            let x: u8 = rrca_labeled(n.a);
            let y: u8 = rrca_labeled(n.b);
            n.c = x;
            n.d = y;
            add_bc_asm(x, y)
        }

        #[inline(never)]
        pub fn run_conservative(n: &mut Node) -> u8 {
            let x: u8 = n.a;
            asm!("nop");
            let y: u8 = n.b;
            x +% y
        }

        pub fn main() -> u8 {
            NODES[0u16].a = 0x84u8;
            NODES[0u16].b = 0x05u8;
            let r1: u8 = run_precise(&mut NODES[0u16]);
            let r2: u8 = run_conservative(&mut NODES[0u16]);
            r1 ^ r2
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #269");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #269");

    // 1. #[inline] asm! helpers are inlined at both sites (no `call rrca_labeled` / `call add_bc_asm`).
    assert!(
        !out.asm_listing.contains("call rrca_labeled")
            && !out.asm_listing.contains("call add_bc_asm"),
        "issue #269: #[inline] asm! helpers must be inlined:\n{}",
        out.asm_listing
    );

    // 2. `run_precise` retains IX promotion for `n: &mut Node` despite explicit `clobbers(F)` / `clobbers(A, F)`.
    let precise_body = out
        .asm_listing
        .split("run_precise:")
        .nth(1)
        .unwrap_or("")
        .split("\nrun_conservative:")
        .next()
        .unwrap_or("");
    assert!(
        precise_body.contains("(ix"),
        "issue #269: run_precise should preserve IX promotion across explicit-clobber asm!:\n{precise_body}"
    );

    // 3. `run_conservative` (omitted `clobbers(...)`) conservatively disables IX.
    let cons_body = out
        .asm_listing
        .split("run_conservative:")
        .nth(1)
        .unwrap_or("")
        .split("\nmain:")
        .next()
        .unwrap_or("");
    assert!(
        !cons_body.contains("(ix"),
        "issue #269: omitted clobbers(...) must conservatively avoid IX:\n{cons_body}"
    );

    // 4. Execute on Z80 VM and verify exact runtime result.
    // 0x84 rrca = 0x42; 0x05 rrca = 0x82; r1 = 0x42 + 0x82 = 0xC4; r2 = 0x84 + 0x05 = 0x89; r1 ^ r2 = 0x4D.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 10_000);
    assert_eq!(cpu.a, 0x4D, "issue #269 runtime mismatch");
}

#[test]
fn z80_e2e_issue274_inline_asm_no_dead_spills_or_reloads() {
    let src = r#"
        struct Vec2 {
            x: i16,
            y: i16,
            vx: i16,
        }
        static mut VEC: Vec2 = Vec2 { x: 10i16, y: 20i16, vx: 0i16 };

        #[inline]
        fn rrca_u8(x: u8) -> u8 {
            let mut r: u8 = 0u8;
            unsafe {
                asm!("rrca", in("a") x, out("a") r, clobbers(A, F));
            }
            r
        }

        #[inline]
        fn oct_add(x: i16, y: i16) -> u16 {
            let mut d: u16 = 0u16;
            unsafe {
                asm!(
                    "add hl, de",
                    in("hl") x,
                    in("de") y,
                    out("hl") d,
                    clobbers(H, L, F),
                );
            }
            d
        }

        #[inline]
        fn combine_al(f: u8, i: u8) -> u8 {
            let mut r: u8 = 0u8;
            unsafe {
                asm!("add a, l", in("a") f, in("l") i, out("a") r, clobbers(A, L, F));
            }
            r
        }

        #[inline(never)]
        pub fn test_rrca(x: u8) -> u8 {
            rrca_u8(x)
        }

        #[inline(never)]
        pub fn test_oct(b: &mut Vec2) -> u16 {
            let d: u16 = oct_add(b.x, b.y);
            b.vx = d as i16;
            d
        }

        #[inline(never)]
        pub fn test_loop_reg_in(base: u8) -> u8 {
            let mut acc: u8 = base;
            let mut i: u8 = 0u8;
            while i < 4u8 {
                acc = combine_al(acc, i);
                i = i +% 1u8;
            }
            acc
        }

        pub fn main() -> u16 {
            VEC.x = 10i16;
            VEC.y = 20i16;
            let r1: u8 = test_rrca(0x84u8);
            let r2: u16 = test_oct(&mut VEC);
            let r3: u8 = test_loop_reg_in(10u8);
            (r1 as u16) +% r2 +% (r3 as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #274");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #274");

    // 1. `test_rrca` must not spill `a` to `__aun_ram` before/after `rrca`.
    let rrca_body = out
        .asm_listing
        .split("test_rrca:")
        .nth(1)
        .unwrap_or("")
        .split("\ntest_oct:")
        .next()
        .unwrap_or("");
    assert!(
        !rrca_body.contains("__aun_ram"),
        "issue #274: test_rrca must have zero RAM spills:\n{rrca_body}"
    );

    // 2. `test_oct` must load `b.x`/`b.y` directly from `(ix + disp)` into HL/DE and keep `d` in HL with zero `__aun_ram` spills/reloads.
    let oct_body = out
        .asm_listing
        .split("test_oct:")
        .nth(1)
        .unwrap_or("")
        .split("\ntest_loop_reg_in:")
        .next()
        .unwrap_or("");
    assert!(
        !oct_body.contains("__aun_ram"),
        "issue #274: test_oct must have zero RAM spills/reloads:\n{oct_body}"
    );
    assert!(
        oct_body.contains("ld e, (ix") && oct_body.contains("ld d, (ix"),
        "issue #274: test_oct must load DE directly from (ix + disp):\n{oct_body}"
    );

    // 3. `test_loop_reg_in` must pass loop counter directly into `l` without spilling to `__aun_ram`.
    let loop_body = out
        .asm_listing
        .split("test_loop_reg_in:")
        .nth(1)
        .unwrap_or("")
        .split("\nmain:")
        .next()
        .unwrap_or("");
    assert!(
        !loop_body.contains("__aun_ram"),
        "issue #274: test_loop_reg_in must have zero RAM spills:\n{loop_body}"
    );

    // 4. Execute on Z80 VM and verify exact runtime result.
    // r1 = 0x84 rrca = 0x42 (66); r2 = 10 + 20 = 30; r3 = 10 + 0 + 1 + 2 + 3 = 16; total = 112.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 10_000);
    assert_eq!(cpu.hl(), 112, "issue #274 runtime mismatch");
}

#[test]
fn z80_e2e_issue277_asm_local_label_preserves_live_prologue_store_and_drops_trailing_dead_stores() {
    let src = r#"
        #[inline]
        fn count_down_asm(n: u8) -> u16 {
            let mut spins: u16 = 0u16;
            unsafe {
                asm!(
                    "ld c, a",
                    "ld de, 0",
                    "1$:",
                    "inc de",
                    "dec c",
                    "jr nz, 1$",
                    in("a") n,
                    out("de") spins,
                    clobbers(A, C, D, E, F),
                );
            }
            spins
        }

        #[inline(never)]
        pub fn test_caller_two_asm(p1: u8, p2: u8) -> u16 {
            let a: u16 = count_down_asm(p1);
            let b: u16 = count_down_asm(p2);
            a +% b
        }

        pub fn main() -> u16 {
            test_caller_two_asm(3u8, 5u8)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #277");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #277");

    // Verify on Z80 VM that `p2 = 5` survives the first `asm!` block with local label `1$:`:
    // a = 3, b = 5 -> a +% b = 8.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 10_000);
    assert_eq!(
        cpu.hl(),
        8,
        "issue #277: p2 must survive first asm! block with local label:\n{}",
        out.asm_listing
    );

    // Verify trailing dead store right before `ret` in `test_caller_two_asm` is eliminated.
    let fn_body = out
        .asm_listing
        .split("test_caller_two_asm:")
        .nth(1)
        .unwrap_or("")
        .split("\nmain:")
        .next()
        .unwrap_or("");
    let insts: Vec<&str> = fn_body
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with(';'))
        .collect();
    if let Some(ret_idx) = insts.iter().position(|&l| l == "ret")
        && ret_idx > 0
    {
        assert!(
            !insts[ret_idx - 1].starts_with("ld (__aun_ram"),
            "issue #277: trailing dead store before ret should be eliminated:\n{fn_body}"
        );
    }
}

#[test]
fn z80_e2e_issue283_static_field_interpolation_no_outer_parens() {
    let src = r#"
        struct State {
            pad: [u8; 4],
            val: u8,
        }
        static mut S: State = State { pad: [1u8, 2u8, 3u8, 4u8], val: 0x5Au8 };

        #[inline(never)]
        fn read_via_imm_addr() -> u8 {
            let mut out: u8 = 0u8;
            unsafe {
                asm!(
                    "ld hl, {S.val}",
                    "ld a, (hl)",
                    out("a") out,
                    clobbers(a, hl)
                );
            }
            out
        }

        #[inline(never)]
        fn read_via_indirect() -> u8 {
            let mut out: u8 = 0u8;
            unsafe {
                asm!(
                    "ld a, ({S.val})",
                    out("a") out,
                    clobbers(a)
                );
            }
            out
        }

        pub fn main() -> u8 {
            S.val = 0x42u8;
            let a: u8 = read_via_imm_addr();
            let b: u8 = read_via_indirect();
            if a == 0x42u8 && b == 0x42u8 { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #283");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #283");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 10_000);
    assert_eq!(
        cpu.a, 1,
        "issue #283: both `ld hl, {{S.val}}` and `ld a, ({{S.val}})` must read 0x42:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue286_align_on_immutable_rom_table_emits_bndry() {
    let src = r#"
        #[align(256)]
        #[export_name = "_QSQ_LO0"]
        pub static QSQ_LUT: [u8; 16] = [
            0u8, 1u8, 4u8, 9u8, 16u8, 25u8, 36u8, 49u8,
            64u8, 81u8, 100u8, 121u8, 144u8, 169u8, 196u8, 225u8,
        ];

        pub fn main() -> u8 {
            QSQ_LUT[5]
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #286");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #286");
    let addr = *out
        .symbols
        .get("_QSQ_LO0")
        .or_else(|| out.symbols.get("QSQ_LUT"))
        .expect("QSQ_LUT symbol must exist");
    assert_eq!(
        addr & 0xFF,
        0,
        "issue #286: #[align(256)] ROM table must resolve to 256-byte boundary, got 0x{addr:04X}\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains(".bndry 256"),
        "issue #286: Zilog listing must emit `.bndry 256`:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue288_naked_asm_callback_preserves_caller_uchiguri_locals() {
    let src = r#"
        static mut LOG: u16 = 0u16;

        #[inline(never)]
        #[export_name = "_on_hit_cb"]
        pub fn on_hit_cb(x: u8) {
            // Multiple locals that would overwrite caller's Uchiguri frame if callback edge is missed.
            let mut a: u16 = (x as u16) +% 0x1111u16;
            let mut b: u16 = a +% 0x2222u16;
            let mut c: u16 = b +% 0x3333u16;
            LOG = LOG +% a +% b +% c;
        }

        #[naked]
        pub fn naked_runner(v: u8 in a) clobbers(af, hl) {
            unsafe {
                asm!(
                    "push bc",
                    "call _on_hit_cb",
                    "pop bc",
                    "ret"
                );
            }
        }

        #[inline(never)]
        fn caller_with_locals(seed: u16) -> u16 {
            let mut acc: u16 = seed;
            let mut prev: u16 = seed +% 0x100u16;
            for i in 0u8..4u8 {
                naked_runner(i);
                acc = acc +% prev +% (i as u16);
                prev = prev +% 1u16;
            }
            acc
        }

        pub fn main() -> u16 {
            caller_with_locals(0x0010u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #288");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #288");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 50_000);
    // Expected: acc = 0x10 + (0x110+0) + (0x111+1) + (0x112+2) + (0x113+3) = 0x10 + 0x446 + 6 = 0x45C.
    assert_eq!(
        cpu.hl(),
        0x045C,
        "issue #288: caller locals must not be corrupted by callback invoked from #[naked] asm!\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue294_naked_overlay_stays_in_primary_and_spills_aun_fn() {
    // Regression test for #294: a multi-space overlay state with #[naked] functions
    // must keep #[naked] bodies exclusively in the primary space (MainRam) and spill
    // only bank-safe Aun functions into the secondary space (HighMainRam).
    let mut nops = String::new();
    for _ in 0..240 {
        nops.push_str("nop\n");
    }
    let src = format!(
        r#"
        target t : z80 {{
            space MainRam @ 0x0100..0x0238;
            space HighMainRam @ 0xD000..0xDFFF;
            stack MainStack @ 0xBF80..0xBFFF;
            on_swap(ops: &const [LoadOp]) => swap(ops);
        }}
        fn swap(ops: &const [LoadOp]) {{ let _n: u16 = ops.len(); }}

        static mut ACC: u8 = 0u8;

        impl Game::Stage3 {{
            #[naked]
            fn stage3_naked_gvram() clobbers(A, H, L) {{
                asm!("{nops}ret");
            }}

            #[inline(never)]
            fn s3_impulse_jiggle(x: u8) -> u8 {{
                stage3_naked_gvram();
                let mut a: u8 = x +% 1u8;
            a = a +% 2u8;
            a = a +% 3u8;
            a = a +% 4u8;
            a = a +% 5u8;
            a = a +% 6u8;
            a = a +% 7u8;
            a = a +% 8u8;
            ACC = ACC +% a;
            a
        }}
        }}

        machine Game {{
            #[swap_boundary(MainRam, HighMainRam)]
            state Stage3;
            #[swap_boundary(MainRam, HighMainRam)]
            state Stage4;
            transitions {{ Stage3 -> Stage4; Stage4 -> Stage3; }}
            on Stage3 {{
                fn tick(&mut self) {{
                    stage3_naked_gvram();
                    let _r: u8 = s3_impulse_jiggle(1u8);
                }}
            }}
            on Stage4 {{
                fn tick(&mut self) {{}}
            }}
            initial Stage3;
        }}

        static mut G_GAME: Game = Game::new();

        pub fn main() {{
            loop {{ G_GAME.tick(); }}
        }}
    "#
    );
    let prog = aun_front::compile_str(0, &src).expect("front compile #294");
    let out = aun_z80::compile_z80_with_external_asms(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("issue #294: multi-space Stage3 with #[naked] must spill pure Aun fn to HighMainRam");

    let primary_ov = out
        .overlays
        .iter()
        .find(|ov| ov.state_name.contains("Stage3") && ov.space_name == "MainRam")
        .expect("Stage3 primary MainRam overlay");
    let high_ov = out
        .overlays
        .iter()
        .find(|ov| ov.state_name.contains("Stage3") && ov.space_name == "HighMainRam")
        .expect("Stage3 should spill s3_impulse_jiggle into HighMainRam");
    assert!(
        !high_ov.bin.is_empty(),
        "HighMainRam overlay must contain spilled Aun function"
    );
    assert!(
        high_ov.bin.len() < 200,
        "HighMainRam overlay must NOT duplicate the 241-byte #[naked] function (got {} bytes)",
        high_ov.bin.len()
    );
    assert!(
        primary_ov.bin.len() >= 240,
        "primary MainRam overlay must keep the #[naked] function (got {} bytes)",
        primary_ov.bin.len()
    );
}

#[test]
fn z80_e2e_issue295_naked_body_bypasses_lir_optimizers() {
    // Regression test for #295: #[naked] function bodies must bypass peephole, outliner,
    // superopt, and jp->jr relaxation (appended as opaque raw assembly like external .s files).
    // Here we emit repeated `ld a, #0` + `jp .done` sequences that peephole/outliner/relax
    // would otherwise rewrite or spend quadratic time scanning.
    let mut body = String::new();
    for i in 0..40 {
        body.push_str(&format!(
            "    ld a, #0\n    ld b, #0\n    ld c, #0\n    inc a\n    inc b\n    inc c\n    jp __bn_l{i}\n__bn_l{i}:\n"
        ));
    }
    body.push_str("    ld hl, #0x1234\n    ret\n");
    let src = format!(
        r#"
        target t : z80 {{}}

        #[naked]
        fn big_naked() -> u16 in HL clobbers(A, B, C) {{
            asm!("{body}");
        }}

        pub fn main() -> u16 {{
            big_naked()
        }}
    "#
    );
    let prog = aun_front::compile_str(0, &src).expect("front compile #295");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 compile #295");

    // Peephole must NOT have rewritten `ld a, #0` -> `xor a` inside #[naked],
    // outliner must NOT have created `__aun_out_` calls from #[naked],
    // and relax_jp_to_jr must NOT have rewritten `jp __bn_l0` -> `jr __bn_l0`.
    assert!(
        out.asm_listing.contains("ld a, #0"),
        "issue #295: #[naked] body must not be rewritten by peephole:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("jp __bn_l0"),
        "issue #295: #[naked] body must not be rewritten by relax_jp_to_jr:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("__aun_out_"),
        "issue #295: #[naked] body must not be processed by outliner:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 50_000);
    assert_eq!(cpu.hl(), 0x1234);
}
