//! Hierarchical state machines: dispatch, exit hooks and swap boundaries.

use super::*;

#[test]
fn z80_e2e_issue104_child_machine_on_exit_and_pool_free() {
    let src = r#"
        static mut TRACE: [u16; 32];
        static mut LEN: u8;

        fn log(code: u16) {
            let i: u8 = LEN;
            TRACE[i as u16] = code;
            LEN = i +% 1u8;
        }

        machine Child {
            id: u8,
            state A;
            state B { v: u8 };
            initial A;
            transitions { A -> B; B -> A; }
            on A {
                fn on_enter(&mut self) { log(10u16 +% (self.id as u16)); }
                fn on_exit(&mut self) { log(20u16 +% (self.id as u16)); }
            }
            on B {
                fn on_exit(&mut self) { log(30u16 +% (self.id as u16) +% (self.v as u16)); }
            }
        }

        fn mk_child(id: u8) -> Child {
            let mut c: Child = Child::new();
            c.id = id;
            c
        }

        struct Wrapper {
            mid: Child,
            arr: [Child; 2],
        }

        machine Parent {
            shared_c: Child,
            state Idle;
            state Busy {
                first: Child,
                wrap: Wrapper,
            };
            state InGame {
                hud: Child,
                state Stage1 { boss: Child };
                state Stage2;
                initial Stage1;
            };
            initial Idle;
            transitions {
                Idle -> Busy;
                Busy -> Idle;
                Idle -> InGame::Stage1;
                InGame::Stage1 -> InGame::Stage2;
                InGame -> Idle;
            }
            on Busy {
                fn on_exit(&mut self) { log(900u16); }
            }
            on InGame {
                fn on_exit(&mut self) { log(901u16); }
            }
            on InGame::Stage1 {
                fn on_exit(&mut self) { log(902u16); }
                fn next(&mut self) { transit InGame::Stage2; }
            }
            on InGame::Stage2 {
                fn on_exit(&mut self) { log(903u16); }
            }
        }

        static mut P_PARENT: Pool<Parent, 2>;
        static mut P_WRAP: Pool<Wrapper, 2>;

        pub fn main() {
            let mut p: Parent = Parent::new();
            p.shared_c = mk_child(9u8);
            p.transit(Busy {
                first: mk_child(1u8),
                wrap: Wrapper {
                    mid: mk_child(2u8),
                    arr: [mk_child(3u8), mk_child(4u8)],
                },
            });
            LEN = 0u8;
            // Transition Busy -> Idle: first(21), mid(22), arr[0](23), arr[1](24), Busy(900)
            p.transit(Idle);
            // HSM LCA preservation: Stage1 -> Stage2 exits boss(26), Stage1(902) only
            p.transit(InGame::Stage1 {
                hud: mk_child(5u8),
                boss: mk_child(6u8),
            });
            // Skip constructor logs by recording only from here:
            p.next();
            // Stage2 -> Idle exits Stage2(903), hud(25), InGame(901)
            p.transit(Idle);

            // Pool<Parent, 2> free: exits Busy children + Busy(900) BEFORE shared_c(27)
            let mut pm: Parent = Parent::new();
            pm.shared_c = mk_child(7u8);
            let h = P_PARENT.alloc_or_panic(pm);
            P_PARENT.get_mut(h).transit(Busy {
                first: mk_child(8u8),
                wrap: Wrapper {
                    mid: mk_child(1u8),
                    arr: [mk_child(2u8), mk_child(3u8)],
                },
            });
            P_PARENT.free(h);

            // Pool<Wrapper, 2> free: exits mid(24), arr[0](25), arr[1](26)
            let hw = P_WRAP.alloc_or_panic(Wrapper {
                mid: mk_child(4u8),
                arr: [mk_child(5u8), mk_child(6u8)],
            });
            P_WRAP.free(hw);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&p).expect("verify");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let read16 = |cpu: &Z80, a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
        cpu.call(&mut hal, out.code_origin, 0, 400_000);
        let len = cpu.read8(addr("LEN")) as usize;
        let trace: Vec<u16> = (0..len)
            .map(|i| read16(&cpu, addr("TRACE") + (i as u16) * 2))
            .collect();
        // Filter out Child::new() on_enter(10) logs to check exact exit sequence:
        let exits: Vec<u16> = trace.iter().copied().filter(|&v| v != 10).collect();
        assert_eq!(
            exits,
            vec![
                // Busy -> Idle
                21, 22, 23, 24, 900, // InGame::Stage1 -> InGame::Stage2
                26, 902, // InGame::Stage2 -> Idle
                903, 25, 901, // P_PARENT.free (Busy -> shared_c)
                28, 21, 22, 23, 900, 27, // P_WRAP.free
                24, 25, 26,
            ],
            "[{mode}] full trace={trace:?}"
        );
    }
}

#[test]
fn z80_e2e_issue104_swap_boundary_child_machine_on_exit() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam   @ 0x0100..0x9FFF;
            stack MainStack @ 0x9E00..0x9FFF;
            on_swap(ops: &const [LoadOp]) => mock_swap(ops);
        }
        static mut TRACE: [u16; 8];
        static mut TRACE_LEN: u8;

        extern "asm" {
            fn hal_copy_blob(blob_id: u8 in A, dst: u16 in DE) clobbers(AF, BC, DE, HL);
            fn hal_set_copy_len(len: u16 in HL) clobbers(HL);
        }

        fn log_step(v: u16) {
            let idx: u8 = TRACE_LEN;
            TRACE[idx as u16] = v;
            TRACE_LEN = idx +% 1u8;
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

        machine Sub {
            state Active { tag: u8 };
            initial Active;
            on Active {
                fn on_exit(&mut self) { log_step(200u16 +% (self.tag as u16)); }
            }
        }

        machine App {
            state Home;
            #[swap_boundary]
            state Screen { sub: Sub };
            initial Home;
            transitions {
                Home -> Screen;
                Screen -> Home;
            }
            on Screen {
                fn on_enter(&mut self) { log_step(100u16); }
                fn on_exit(&mut self) { log_step(900u16); }
            }
        }

        pub fn main() {
            let mut app: App = App::new();
            let mut s: Sub = Sub::new();
            s.transit(Active { tag: 7u8 });
            app.transit(Screen { sub: s });
            app.transit(Home);
        }
    "#;
    let hal_res_s = r#"
__mock_copy_len:
    .dw 0
hal_set_copy_len:
    ld (__mock_copy_len), hl
    ret
hal_copy_blob:
    add a, a
    add a, a
    add a, 0xA0
    ld h, a
    ld l, 0
    ld bc, (__mock_copy_len)
    ld a, b
    or c
    ret z
    ldir
    ret
"#;
    let prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");
    let ext_asms = vec![aun_z80::ExternalAsm {
        name: "hal_disk.s".to_string(),
        source: hal_res_s.to_string(),
        owner_state: None,
        is_startup: false,
    }];
    let out = aun_z80::compile_z80_with_external_asms(&prog, &ext_asms, CompileOptions::release())
        .expect("z80 overlay compile");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for ovl in &out.overlays {
        let disk_addr = 0xA000usize + (ovl.id as usize) * 0x0400;
        cpu.ram[disk_addr..disk_addr + ovl.bin.len()].copy_from_slice(&ovl.bin);
    }
    cpu.sp = 0x9FFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout");
        cpu.step(&mut hal);
    }
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let read16 = |a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
    let len = cpu.read8(addr("TRACE_LEN")) as usize;
    let trace: Vec<u16> = (0..len)
        .map(|i| read16(addr("TRACE") + (i as u16) * 2))
        .collect();
    // 200: s.transit(Active { tag: 7 }) self-exits initial Active(tag=0)
    // 100: App::Screen::on_enter
    // 207: Sub::Active::on_exit (tag=7) inside Screen before overlay swap
    // 900: App::Screen::on_exit
    assert_eq!(trace, vec![200, 100, 207, 900]);
}

#[test]
fn z80_e2e_issue183_smc_singleton_methods_drop_self_and_use_reg_args() {
    let src = r#"
        static mut HITS: u8 = 0u8;

        #[dispatch(patchable)]
        machine M {
            acc: u8,
            state A;
            state B;
            transitions { A -> B; B -> A; }
            on A {
                fn nudge(&mut self, dir: u8) { HITS = HITS +% dir; }
                fn tick(&mut self) { HITS = HITS +% 1u8; }
                fn add2(&mut self, x: u8, y: u8) {
                    self.acc = self.acc +% x +% y;
                }
                fn flip(&mut self) { transit B; }
            }
            on B {
                fn nudge(&mut self, dir: u8) { HITS = HITS -% dir; }
                fn tick(&mut self) {}
                fn add2(&mut self, x: u8, y: u8) {
                    self.acc = self.acc -% x +% y;
                }
                fn flip(&mut self) { transit A; }
            }
            initial A;
        }

        static mut G_M: M = M::new();

        #[inline(never)]
        pub fn asm_nudge(dir: u8) { G_M.nudge(dir); }
        #[inline(never)]
        pub fn asm_tick() { G_M.tick(); }
        #[inline(never)]
        pub fn asm_add2(x: u8, y: u8) { G_M.add2(x, y); }

        pub fn main() -> u8 {
            asm_tick();           // A: HITS = 1
            asm_nudge(10u8);      // A: HITS = 11
            asm_add2(4u8, 7u8);   // A: acc = 11
            G_M.flip();           // A -> B
            asm_tick();           // B: HITS = 11
            asm_nudge(3u8);       // B: HITS = 8
            asm_add2(2u8, 5u8);   // B: acc = 11 - 2 + 5 = 14
            if HITS != 8u8 { return 1u8; }
            if G_M.acc != 14u8 { return 2u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #183");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #183");

    let extract_fn = |name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        let label = format!("{name}:");
        let prefix = format!("{name}_");
        for line in out.asm_listing.lines() {
            if line == label {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&prefix)
                    && line.ends_with(':')
                {
                    break;
                }
                if !line.trim().is_empty() {
                    body.push(line.trim());
                }
            }
        }
        body.join("\n")
    };

    let nudge_asm = extract_fn("asm_nudge");
    let tick_asm = extract_fn("asm_tick");
    assert_eq!(
        nudge_asm, "jp M_disp_nudge",
        "issue #183: asm_nudge must tail-call directly without self load or arg spill:\n{nudge_asm}"
    );
    assert_eq!(
        tick_asm, "jp M_disp_tick",
        "issue #183: asm_tick must tail-call directly without self load:\n{tick_asm}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #183");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #183 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue651_uchiguri_isolates_main_frame_across_naked_machine_dispatch() {
    let src = r#"
static mut G_TICK: u8 = 0;
static mut G_SINK: u16 = 0;
static mut G_ARR: [u16; 4] = [0xEF01, 0xEF02, 0xEF03, 0xEF04];

#[inline(never)]
fn s3_bits(p: &mut [u16; 4], x: u8, y: u8, z: u8) -> u16 {
    // A dynamically indexed local array makes `s3_bits` write into its own Uchiguri RAM frame
    // (analogous to `ld (__aun_ram + 799), hl` with 0xEFxx).
    let a: u16 = p[0] +% (x as u16);
    let b: u16 = p[1] +% (y as u16);
    let c: u16 = p[2] +% (z as u16);
    let d: u16 = p[3] +% a +% b;
    let mut t: [u16; 4] = [a, b, c, d];
    t[(x & 3u8)] = t[(x & 3u8)];
    s3_leaf(t[(y & 3u8)], t[1], t[2], t[3])
}

#[inline(never)]
fn s3_leaf(a: u16, b: u16, c: u16, d: u16) -> u16 {
    G_SINK = a +% b +% c +% d;
    G_SINK
}

#[dispatch(patchable)]
machine Game {
    state Stage1;
    state Stage3;
    transitions { Stage1 -> Stage3; }
    initial Stage1;
}

impl Game {
    on Stage1 {
        fn step_ball_fast() {
            G_SINK = 1;
        }
        fn render_reticles() {
            G_SINK = G_SINK +% 1;
        }
    }
    on Stage3 {
        fn step_ball_fast() {
            G_SINK = s3_bits(&mut G_ARR, 3u8, 5u8, 7u8);
        }
        fn render_reticles() {
            let v: u16 = s3_bits(&mut G_ARR, 11u8, 13u8, 17u8);
            G_SINK = v;
        }
    }
}

static mut G_GAME: Game = Game::Stage1;

#[naked]
fn physics_step_frame() {
    asm!(
        "call {Game::step_ball_fast}",
        "jp {Game::render_reticles}",
    );
}

pub fn main() -> u8 {
    G_ARR[0] = 0xEF01;
    G_ARR[1] = 0xEF02;
    G_ARR[2] = 0xEF03;
    G_ARR[3] = 0xEF04;
    G_TICK = 0x2A;
    G_GAME.transit(Stage3);
    // Keep an address-taken local array + live scalars in `main()` across `physics_step_frame()`
    // so `main()` allocates an Uchiguri RAM frame; `s3_bits` must NOT overlap or clobber it!
    let frame_start_tick: u8 = G_TICK;
    let mut keep_arr: [u8; 4] = [
        frame_start_tick +% 1u8,
        frame_start_tick +% 2u8,
        frame_start_tick +% 3u8,
        frame_start_tick +% 4u8,
    ];
    let idx: u8 = (frame_start_tick & 3u8);
    keep_arr[idx] = keep_arr[idx];
    physics_step_frame();
    // The dynamic read needs the whole array in RAM until here.
    let sum: u8 = keep_arr[(G_TICK & 3u8)] -% 3u8 +% keep_arr[0] +% keep_arr[1] +% keep_arr[2] +% keep_arr[3];
    sum
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #651");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("bin #651");

    // Verify `main`'s Uchiguri RAM frame is strictly above (disjoint from) `s3_bits` and
    // `Game::Stage3::step_ball_fast` / `Game::Stage3::render_reticles`.
    let main_frame = out
        .fn_frames
        .iter()
        .find(|f| f.name == "main")
        .expect("main frame");
    let main_lo = main_frame.locals_base;
    let main_hi = main_frame.scratch_base + main_frame.scratch_size;
    assert!(
        main_hi > main_lo,
        "issue #651 test must spill live locals in main(): {main_frame:?}"
    );
    let mut checked_s3_bits = false;
    for callee_name in [
        "s3_bits",
        "s3_leaf",
        "Game::Stage3::step_ball_fast",
        "Game::Stage3::render_reticles",
    ] {
        if let Some(cf) = out.fn_frames.iter().find(|f| f.name == callee_name) {
            let c_lo = cf.locals_base;
            let c_hi = cf.scratch_base + cf.scratch_size;
            if callee_name == "s3_bits" {
                assert!(
                    c_hi > c_lo,
                    "issue #651 test must allocate Uchiguri frame for s3_bits: {cf:?}"
                );
                checked_s3_bits = true;
            }
            if c_hi > c_lo {
                assert!(
                    main_lo >= c_hi,
                    "issue #651: main Uchiguri frame [0x{main_lo:04X}..0x{main_hi:04X}) must not overlap `{callee_name}` frame [0x{c_lo:04X}..0x{c_hi:04X})"
                );
            }
        }
    }
    assert!(checked_s3_bits, "expected s3_bits frame in RamLayout");

    // Execute on Z80 VM and confirm live locals in `main()` survive `physics_step_frame()`!
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    // Run via startup (`__aun_start` / `code_origin`) so SMC dispatch vectors initialize.
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    // Expected: 0x2A + 0x2B + 0x2C + 0x2D + 0x2E = 5 * 42 + 10 = 220 (0xDC)
    assert_eq!(
        cpu.a, 220u8,
        "issue #651: main()'s live locals were clobbered across #[naked] machine dispatch!"
    );
}

#[test]
fn z80_e2e_issue765_prunes_unreachable_patchable_hsm_methods() {
    let make_src = |debug_flag: bool| {
        format!(
            r#"
        const DEBUG: bool = {debug_flag};
        static mut OUT: [u8; 4] @ 0xC000;

        #[dispatch(patchable)]
        #[strict_transitions]
        machine Game {{
            state S1;
            state S2;
            transitions {{
                S1 -> S2;
                S2 -> S1;
            }}
            on S1 {{
                fn tick(&mut self) -> u8 {{ 10u8 }}
                fn debug_draw(&mut self) -> u8 {{ 91u8 }}
                fn flip(&mut self) {{ transit S2; }}
            }}
            on S2 {{
                fn tick(&mut self) -> u8 {{ 20u8 }}
                fn debug_draw(&mut self) -> u8 {{ 92u8 }}
                fn flip(&mut self) {{ transit S1; }}
            }}
            initial S1;
        }}

        static mut G: Game = Game::new();

        pub fn main() {{
            OUT[0] = G.tick();
            if DEBUG {{
                OUT[1] = G.debug_draw();
            }}
            G.flip();
            OUT[2] = G.tick();
            if DEBUG {{
                OUT[3] = G.debug_draw();
            }}
        }}
    "#
        )
    };

    // 1. DEBUG = false: `debug_draw` dispatch stub and both state implementations must be pruned!
    let prog_off = aun_front::compile_str(0, &make_src(false)).expect("front #765 off");
    let out_off = aun_z80::compile_z80_with_options(
        &prog_off,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC100,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #765 off");
    assert!(
        !out_off.asm_listing.contains("debug_draw"),
        "issue #765: unreachable patchable method `debug_draw` must be pruned when DEBUG=false:\n{}",
        out_off.asm_listing
    );
    assert!(
        out_off.asm_listing.contains("Game_disp_tick"),
        "issue #765: live method `tick` must remain:\n{}",
        out_off.asm_listing
    );

    // 2. DEBUG = true: `debug_draw` dispatch works across S1 -> S2 on Z80 VM!
    let prog_on = aun_front::compile_str(0, &make_src(true)).expect("front #765 on");
    let out_on = aun_z80::compile_z80_with_options(
        &prog_on,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC100,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #765 on");
    assert!(
        out_on.asm_listing.contains("Game_disp_debug_draw"),
        "issue #765: `debug_draw` must be present when DEBUG=true:\n{}",
        out_on.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out_on.code_origin as usize..out_on.code_origin as usize + out_on.resident_bin.len()]
        .copy_from_slice(&out_on.resident_bin);
    cpu.call(&mut hal, out_on.symbols["__aun_start"], 0, 200_000);
    assert_eq!(cpu.ram[0xC000], 10);
    assert_eq!(cpu.ram[0xC001], 91);
    assert_eq!(cpu.ram[0xC002], 20);
    assert_eq!(cpu.ram[0xC003], 92);
}

#[test]
fn issue809_state_dispatch_preserves_caller_ix_pinning() {
    let src = r#"
target t : z80 {
    space Ram @ 0x8000..0xFFFF;
}

struct Ball {
    active: bool,
    x: i16,
    y: i16,
    vx: i16,
    vy: i16,
    x_px: u8,
    y_px: u16,
}

#[dispatch(patchable)]
machine Game {
    state Boot;
    state Stage1;
    initial Boot;
    transitions { Boot -> Stage1; Stage1 -> Boot; }
    on Boot {
        fn step_ball_fast(_b: &mut Ball, _bi: u8) {}
    }
    on Stage1 {
        fn step_ball_fast(b: &mut Ball, bi: u8) {
            b.x = b.x +% (bi as i16);
        }
    }
}

static mut G_GAME: Game;
static mut G_BALLS: [Ball; 3];

#[inline(never)]
fn helper(b: &mut Ball) {
    b.x = b.x +% b.vx;
    b.y = b.y +% b.vy;
}

#[inline(never)]
fn step_ball(b: &mut Ball, bi: u8) {
    b.x = b.x +% b.vx;
    b.y = b.y +% b.vy;
    b.vx = b.vx +% 1i16;
    b.vy = b.vy +% 1i16;
    helper(b);
    G_GAME.step_ball_fast(b, bi);
    b.x_px = (b.x >> 6i16) as u8;
    b.y_px = (b.y >> 6i16) as u16;
}

pub fn main() {
    G_GAME = Game::new();
    G_GAME.transit(Stage1 {});
    for i in 0u8..3u8 {
        G_BALLS[i].x = 64i16;
        G_BALLS[i].y = 128i16;
        G_BALLS[i].vx = 32i16;
        G_BALLS[i].vy = 64i16;
        step_ball(&mut G_BALLS[i], i);
    }
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #809");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #809");
    let step_asm = out
        .asm_listing
        .split("\nstep_ball:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    assert!(
        step_asm.contains("(ix +") && !step_asm.contains("push iy"),
        "issue #809: `step_ball` must keep `b` pinned in IX across `G_GAME.step_ball_fast(b, bi)` without falling back to IY:\n{step_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let balls = out.symbols["G_BALLS"] as usize;
    // sizeof(Ball) = 1 + 2 + 2 + 2 + 2 + 1 + 2 = 12 bytes
    for i in 0usize..3 {
        let base = balls + i * 12;
        let x = i16::from_le_bytes([cpu.ram[base + 1], cpu.ram[base + 2]]);
        let y = i16::from_le_bytes([cpu.ram[base + 3], cpu.ram[base + 4]]);
        let x_px = cpu.ram[base + 9];
        let y_px = u16::from_le_bytes([cpu.ram[base + 10], cpu.ram[base + 11]]);
        // x: 64 + 32 = 96; vx = 33; helper: x = 96 + 33 = 129; step_ball_fast: x = 129 + i
        // y: 128 + 64 = 192; vy = 65; helper: y = 192 + 65 = 257
        let exp_x = 129 + (i as i16);
        let exp_y = 257i16;
        assert_eq!(x, exp_x);
        assert_eq!(y, exp_y);
        assert_eq!(x_px, (exp_x >> 6) as u8);
        assert_eq!(y_px, (exp_y >> 6) as u16);
    }
}

#[test]
fn issue821_swap_boundary_on_enter_preserves_static_stack_analysis() {
    let src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
}

static mut ENTER_LOG: u8 = 0u8;

#[strict_transitions]
#[dispatch(patchable)]
machine Game {
    initial Boot;
    state Boot;
    #[swap_boundary(MainRam)]
    state Stage1;
    #[swap_boundary(MainRam)]
    state Stage2;

    transitions {
        Boot -> Stage1;
        Stage1 -> Stage2;
        Stage2 -> Boot;
    }

    on Boot {
        fn tick(&mut self) {}
    }

    on Stage1 {
        fn on_enter(&mut self) {
            ENTER_LOG = ENTER_LOG +% 1u8;
        }
        fn on_exit(&mut self) {
            ENTER_LOG = ENTER_LOG +% 10u8;
        }
        fn tick(&mut self) {}
    }

    on Stage2 {
        fn on_enter(&mut self) {
            ENTER_LOG = ENTER_LOG +% 2u8;
        }
        fn tick(&mut self) {}
    }
}

static mut G_GAME: Game = Game::new();

fn on_swap(_ops: &const [LoadOp]) {}

pub fn main() {
    match G_GAME {
        Boot(s) => s.transit(Stage1 {}),
        _ => {}
    }
    match G_GAME {
        Stage1(s) => s.transit(Stage2 {}),
        _ => {}
    }
    G_GAME.tick();
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #821");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xB000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #821");
    assert!(
        out.stack_analysis.unknowns.is_empty(),
        "issue #821: overlay on_enter/on_exit must resolve cleanly in static stack analysis, got unknowns: {:?}\nwarnings: {:?}",
        out.stack_analysis.unknowns,
        out.memory_report.layout_warnings
    );
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "issue #821: expected statically verified max_stack_bytes, got None"
    );
    assert!(
        !out.memory_report
            .layout_warnings
            .iter()
            .any(|w| w.contains("outside the analyzed code") || w.contains("unknown")),
        "issue #821: unexpected stack warnings: {:?}",
        out.memory_report.layout_warnings
    );
}

#[test]
fn issue820_skip_patchable_dispatch_stubs_and_smc_entries_for_narrowed_methods() {
    let src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
}

static mut LOG: u8 = 0u8;

#[strict_transitions]
#[dispatch(patchable)]
machine M {
    initial Boot;
    state Boot;
    #[swap_boundary(MainRam)]
    state A;
    #[swap_boundary(MainRam)]
    state B;

    transitions {
        Boot -> A;
        Boot -> B;
        A -> Boot;
        B -> Boot;
    }

    on Boot {
        fn common(&mut self) { LOG = LOG +% 1u8; }
        fn only_b(&mut self) {}
    }
    on A {
        fn common(&mut self) { LOG = LOG +% 2u8; }
    }
    on B {
        fn common(&mut self) { LOG = LOG +% 4u8; }
        fn only_b(&mut self) { LOG = LOG +% 8u8; }
    }
}

static mut G: M = M::new();

fn on_swap(_ops: &const [LoadOp]) {}

pub fn main() {
    match G {
        Boot(s) => s.transit(B {}),
        _ => {}
    }
    match G {
        B(s) => s.only_b(),
        _ => {}
    }
    G.common();
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #820");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xB000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #820");
    // `only_b` is only called through narrowed `B(s) => s.only_b()`, so `M_disp_only_b`
    // must be omitted while `M_disp_common` is still emitted.
    assert!(
        !out.symbols.contains_key("M_disp_only_b") && !out.asm_listing.contains("M_disp_only_b"),
        "issue #820: M_disp_only_b stub should be omitted:\n{}",
        out.asm_listing
    );
    assert!(
        out.symbols.contains_key("M_disp_common"),
        "issue #820: M_disp_common stub should still exist"
    );
    // And overlay A's SMC table (if emitted) should only have 1 entry (`common`), not 2!
    for ovl in &out.overlays {
        assert!(
            !ovl.asm_listing.contains("only_b") || ovl.state_name.contains('B'),
            "issue #820: sibling overlay {} should not reference `only_b`:\n{}",
            ovl.state_name,
            ovl.asm_listing
        );
    }
    // Static stack analysis must also stay clean (thanks to #821 resolving direct overlay calls).
    assert!(
        out.stack_analysis.unknowns.is_empty(),
        "issue #820: stack analysis should stay resolved: {:?}",
        out.stack_analysis.unknowns
    );
}

#[test]
fn issue830_nested_swap_boundary_child_packs_at_parent_payload_end() {
    let src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF80..0xBFFF;
    on_swap(ops: &const [LoadOp]) => app_swap(ops);
}

fn app_swap(_ops: &const [LoadOp]) {}

static mut RET: u8 = 0u8;

#[dispatch(patchable)]
machine App {
    initial OpEd;
    #[swap_boundary(MainRam)]
    state OpEd;
    #[swap_boundary(MainRam)]
    state Play {
        initial Stage1;
        #[swap_boundary(MainRam)]
        state Stage1;
        #[swap_boundary(MainRam)]
        state Stage2;
    }

    transitions {
        OpEd -> Play::Stage1;
        Play::Stage1 -> Play::Stage2;
    }

    on OpEd {
        fn tick(&mut self) {
            RET = 1u8;
            transit Play::Stage1;
        }
    }
    on Play {
        #[inline(never)]
        fn helper(&mut self, x: u8) -> u8 { x +% 2u8 }
    }
    on Play::Stage1 {
        fn tick(&mut self) {
            let v = self.helper(3u8);
            RET = v;
            transit Play::Stage2;
        }
    }
    on Play::Stage2 {
        fn tick(&mut self) {
            RET = self.helper(4u8);
        }
    }
}

static mut G_APP: App = App::new();

pub fn main() -> u8 {
    G_APP.tick();
    RET
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #830");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            overlay_load_align: 256,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #830");

    let play = out
        .overlays
        .iter()
        .find(|o| o.state_name == "Play")
        .expect("Play overlay");
    let stage1 = out
        .overlays
        .iter()
        .find(|o| o.state_name == "Play::Stage1")
        .expect("Play::Stage1 overlay");
    assert_eq!(play.aligned_size % 256, 0);
    assert_eq!(stage1.aligned_size % 256, 0);
    assert_eq!(
        stage1.origin,
        play.origin.wrapping_add(play.bin.len() as u16),
        "issue #830: child overlay should pack at parent.origin + parent.size (got 0x{:04X}, expected 0x{:04X})",
        stage1.origin,
        play.origin.wrapping_add(play.bin.len() as u16)
    );
}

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
                    transit Stage2 { wave: 7u8 };
                }
            }

            on Stage2 {
                fn init(&mut self) -> u8 { 21u8 }
                fn tick(&mut self) -> u8 { self.wave +% 30u8 }
                fn draw(&mut self) -> u8 { 22u8 }
                fn hit(&mut self) -> u8 { 23u8 }
                fn bonus(&mut self) {
                    transit Title { cursor: 9u8 };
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
            g.transit(Stage1 { hp: 5u8 });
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
            G_GAME.transit(Stage1 { hp: 3u8 });
            let r1: u16 = dispatch_hit(2u8, 0xEC00u16);
            if LAST_TIDX == 2u8 && LAST_PTR == 0xEC00u16 && r1 == 0xEC05u16 { ok = ok +% 1u16; }
            // Stage2 (exact scenario from #68 where Stage3's b_addr high byte 0xEC clobbered Stage2's tidx!)
            G_GAME.transit(Stage2 { wave: 4u8 });
            let r2: u16 = dispatch_hit(3u8, 0xEC00u16);
            if LAST_TIDX == 3u8 && LAST_PTR == 0xEC00u16 && r2 == 0xEC08u16 { ok = ok +% 1u16; }
            // Stage3
            G_GAME.transit(Stage3 { boss: 5u8 });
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
            G_GAME.transit(Stage2);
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
            G_STAGE.transit(S2);
            let b: u8 = G_STAGE.step(10u8); // S2: 10 + 5 = 15
            if b != 15u8 { return 2u8; }
            G_STAGE.transit(S1);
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
