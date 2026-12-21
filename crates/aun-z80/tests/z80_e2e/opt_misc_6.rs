use super::*;

#[test]
fn issue840_narrowed_match_dispatch_from_ancestor_swap_boundary_to_descendant_state() {
    let src = r#"
#[dispatch(patchable)]
machine Game {
    state Boot;
    #[swap_boundary]
    state Front {
        #[swap_boundary]
        state Oped;
        initial Oped;
    }
    #[swap_boundary]
    state Play {
        #[swap_boundary]
        state System;
        #[swap_boundary]
        state Stage1;
        initial System;
    }
    initial Boot;
    transitions {
        Boot -> Front;
        Boot -> Play;
        Play::System -> Play::Stage1;
    }

    on Boot {
        fn tick(&mut self) -> u8 { 0u8 }
    }
    on Play {
        fn tick(&mut self) -> u8 { play_run() }
    }
    on Play::System {
        fn sys_boot_init(&mut self, mode: u8) -> u8 { mode +% 1u8 }
    }
}

static mut G_GAME: Game;

#[overlay(Game::Play)]
fn play_run() -> u8 {
    match G_GAME {
        Play::System(s) => s.sys_boot_init(41u8),
        _ => 0u8,
    }
}

pub fn main() -> u8 {
    G_GAME.goto(Play);
    G_GAME.tick()
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #840");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    aun_z80::compile_z80_with_options(&prog, &[], opts.clone()).expect(
        "issue #840: ancestor #[swap_boundary] narrowed match into descendant state must compile",
    );

    // Negative check: sibling #[swap_boundary] (Game::Front) calling into Game::Play::System
    // must still be rejected as an illegal cross-overlay call.
    let bad_src = r#"
#[dispatch(patchable)]
machine Game {
    state Boot;
    #[swap_boundary]
    state Front {
        #[swap_boundary]
        state Oped;
        initial Oped;
    }
    #[swap_boundary]
    state Play {
        #[swap_boundary]
        state System;
        initial System;
    }
    initial Boot;
    transitions {
        Boot -> Front;
        Boot -> Play;
    }

    on Boot {
        fn tick(&mut self) -> u8 { 0u8 }
    }
    on Front {
        fn tick(&mut self) -> u8 { front_bad() }
    }
    on Play::System {
        fn sys_boot_init(&mut self, mode: u8) -> u8 { mode +% 1u8 }
    }
}

static mut G_GAME: Game;

#[overlay(Game::Front)]
fn front_bad() -> u8 {
    match G_GAME {
        Play::System(s) => s.sys_boot_init(1u8),
        _ => 0u8,
    }
}

pub fn main() -> u8 {
    G_GAME.goto(Front);
    G_GAME.tick()
}
"#;
    let bad_prog = aun_front::compile_str(0, bad_src).expect("front #840 bad");
    let err = aun_z80::compile_z80_with_options(&bad_prog, &[], opts)
        .expect_err("issue #840: sibling #[swap_boundary] cross-overlay call must still fail");
    assert!(
        err.contains("illegal cross-overlay call"),
        "expected illegal cross-overlay call, got: {err}"
    );
}

#[test]
fn issue841_preserve_parent_state_smc_forwarding_stubs_for_child_swap_boundary_tables() {
    // Case 1: Resident parent state (`Play`) with child `#[swap_boundary]` states inheriting
    // a 3-byte tail-call forwarding method (`app_run -> play_run`).
    let src_resident_parent = r#"
#[dispatch(patchable)]
machine Game {
    state Boot;
    state Play {
        #[swap_boundary]
        state System;
        #[swap_boundary]
        state Stage1;
        initial System;
    }
    initial Boot;

    on Boot {
        fn app_run(&mut self) -> u8 { 0u8 }
    }
    on Play {
        fn app_run(&mut self) -> u8 { play_run() }
    }
}

static mut G_GAME: Game;

#[inline(never)]
fn play_run() -> u8 { 7u8 }

pub fn main() -> u8 {
    G_GAME.goto(Play);
    G_GAME.app_run()
}
"#;
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let prog1 = aun_front::compile_str(0, src_resident_parent).expect("front #841 case 1");
    aun_z80::compile_z80_with_options(&prog1, &[], opts.clone()).expect(
        "issue #841: Resident parent SMC forwarding stub must stay defined for child overlays",
    );

    // Case 2: Nested `#[swap_boundary]` parent state (`Play`) with child `#[swap_boundary]` states.
    let src_nested_parent = r#"
#[dispatch(patchable)]
machine Game {
    state Boot;
    #[swap_boundary]
    state Play {
        #[swap_boundary]
        state System;
        #[swap_boundary]
        state Stage1;
        initial System;
    }
    initial Boot;

    on Boot {
        fn app_run(&mut self) -> u8 { 0u8 }
    }
    on Play {
        fn app_run(&mut self) -> u8 { play_run() }
    }
}

static mut G_GAME: Game;

#[overlay(Game::Play)]
#[inline(never)]
fn play_run() -> u8 { 9u8 }

pub fn main() -> u8 {
    G_GAME.goto(Play);
    G_GAME.app_run()
}
"#;
    let prog2 = aun_front::compile_str(0, src_nested_parent).expect("front #841 case 2");
    aun_z80::compile_z80_with_options(&prog2, &[], opts)
        .expect("issue #841: nested #[swap_boundary] parent SMC forwarding stub must stay defined");
}

#[test]
fn issue842_sibling_swap_boundary_runtime_helpers_do_not_break_stack_analysis() {
    let src = r#"
#[dispatch(patchable)]
machine App {
    state Boot;
    #[swap_boundary]
    state ModeA;
    #[swap_boundary]
    state ModeB;
    initial Boot;

    on Boot {
        fn run(&mut self, x: u8, y: u8) -> u8 { x +% y }
    }
    on ModeA {
        fn run(&mut self, x: u8, y: u8) -> u8 {
            if y == 0u8 { return 0u8; }
            (x / y) +% ((x as u16 / (y as u16)) as u8)
        }
    }
    on ModeB {
        fn run(&mut self, x: u8, y: u8) -> u8 {
            if y == 0u8 { return 0u8; }
            (x % y) +% ((x as u16 % (y as u16)) as u8)
        }
    }
}

static mut G_APP: App;

pub fn main() -> u8 {
    G_APP.goto(ModeA);
    let a = G_APP.run(17u8, 5u8);
    G_APP.goto(ModeB);
    a +% G_APP.run(17u8, 5u8)
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #842");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80 #842");
    assert!(
        out.stack_analysis.unknowns.is_empty(),
        "issue #842: sibling overlay runtime helpers must not cause duplicate-symbol stack unknowns: {:?}",
        out.stack_analysis.unknowns
    );
    assert!(
        !out.memory_report
            .layout_warnings
            .iter()
            .any(|w| w.contains("defined more than once")),
        "issue #842: unexpected duplicate symbol warning: {:?}",
        out.memory_report.layout_warnings
    );
}

#[test]
fn issue839_bresenham_xmajor_and_ymajor_de_sy_ix_17byte_kernels() {
    let src = r#"
volatile static mut GVRAM_ALU: [u8; 16000] @ 0xC000;

#[inline(never)]
#[requires(di)]
fn xl_xmajor_solid(off0: u16, mask0: u8, dx: u8, dy: u8, sy: u16) {
    let mut off: u16 = off0;
    let mut mask: u8 = mask0;
    let mut err: u8 = dx >> 1u8;
    let mut rem: u8 = dx;
    loop {
        GVRAM_ALU[off] = mask;
        mask = (mask >> 1u8) | (mask << 7u8);
        if (mask & 0x80u8) != 0u8 {
            off = off +% 1u16;
        }
        if err < dy {
            err = (err -% dy) +% dx;
            off = off +% sy;
        } else {
            err = err -% dy;
        }
        if rem == 0u8 {
            break;
        }
        rem = rem -% 1u8;
    }
}

#[inline(never)]
#[requires(di)]
fn xl_ymajor_solid(off0: u16, mask0: u8, dx: u8, dy: u8, sy: u16) {
    let mut off: u16 = off0;
    let mut mask: u8 = mask0;
    let mut err: u8 = dy >> 1u8;
    let mut rem: u8 = dy;
    loop {
        GVRAM_ALU[off] = mask;
        off = off +% sy;
        if err < dx {
            err = (err -% dx) +% dy;
            mask = (mask >> 1u8) | (mask << 7u8);
            if (mask & 0x80u8) != 0u8 {
                off = off +% 1u16;
            }
        } else {
            err = err -% dx;
        }
        if rem == 0u8 {
            break;
        }
        rem = rem -% 1u8;
    }
}

pub fn main() -> u8 {
    critical {
        xl_xmajor_solid(100u16, 0x80u8, 9u8, 3u8, 80u16);
        xl_ymajor_solid(2000u16, 0x80u8, 3u8, 9u8, 80u16);
    }
    GVRAM_ALU[100u16] +% GVRAM_ALU[2000u16]
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #839");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("z80 #839");

    let xm_asm = out
        .asm_listing
        .split("\nxl_xmajor_solid:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    let ym_asm = out
        .asm_listing
        .split("\nxl_ymajor_solid:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();

    assert!(
        xm_asm.contains("ld (hl), c")
            && xm_asm.contains("rrc c\n    jr nc,")
            && xm_asm.contains("sub (ix + 0)\n    jr nc,")
            && xm_asm.contains("add hl, de")
            && !xm_asm.contains("push de"),
        "issue #839: xl_xmajor_solid must use HL=off, DE=sy, C=mask, A=err, IX=&params without push/pop de:\n{xm_asm}"
    );
    assert!(
        ym_asm.contains("ld (hl), c")
            && ym_asm.contains("add hl, de\n    sub (ix + 0)\n    jr nc,")
            && ym_asm.contains("rrc c\n    jr nc,")
            && ym_asm.contains("djnz xl_ymajor_solid_"),
        "issue #839: xl_ymajor_solid must use HL=off, DE=sy, C=mask, A=err, IX=&params with djnz:\n{ym_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);

    // Verify Y-major Bresenham (off=2000, mask=0x80, dx=3, dy=9, sy=80)
    let mut off: usize = 2000;
    let mut mask: u8 = 0x80;
    let mut err: u8 = 9 >> 1;
    let mut expected_y = [0u8; 1000];
    for _ in 0..=9 {
        expected_y[off - 2000] = mask;
        off += 80;
        if err < 3 {
            err = err.wrapping_sub(3).wrapping_add(9);
            mask = mask.rotate_right(1);
            if (mask & 0x80) != 0 {
                off += 1;
            }
        } else {
            err = err.wrapping_sub(3);
        }
    }
    for (i, &exp) in expected_y.iter().enumerate() {
        if exp != 0 {
            assert_eq!(cpu.ram[0xC000 + 2000 + i], exp, "Y-major mismatch at +{i}");
        }
    }
}
