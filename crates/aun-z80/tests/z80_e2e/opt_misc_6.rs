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

impl Game::Play {
    fn play_run() -> u8 {
        match G_GAME {
            Play::System(s) => s.sys_boot_init(41u8),
            _ => 0u8,
        }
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

impl Game::Front {
    fn front_bad() -> u8 {
        match G_GAME {
            Play::System(s) => s.sys_boot_init(1u8),
            _ => 0u8,
        }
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

impl Game::Play {
    #[inline(never)]
    fn play_run() -> u8 { 9u8 }
}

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

#[test]
fn issue848_default_minimal_cover_cloning_and_retire_overlay_clone() {
    let src = r#"
#[dispatch(patchable)]
machine Game {
    state Boot;
    #[swap_boundary]
    state Front {
        #[swap_boundary]
        state Oped;
        #[swap_boundary]
        state AnimTest;
        initial Oped;
    }
    #[swap_boundary]
    state Play {
        #[swap_boundary]
        state System;
        #[swap_boundary]
        state Stage5B;
        initial System;
    }
    initial Boot;
    transitions {
        Boot -> Front;
        Boot -> Play;
        Front::Oped -> Front::AnimTest;
        Play::System -> Play::Stage5B;
    }

    on Boot {
        fn tick(&mut self) -> u8 { 0u8 }
    }
    on Front::Oped {
        fn tick(&mut self) -> u8 { gvram_put_row(5u8) }
    }
    on Front::AnimTest {
        fn tick(&mut self) -> u8 { r2p_load(11u8) }
    }
    on Play {
        fn tick(&mut self) -> u8 {
            let base: u8 = play_shared(3u8);
            let sub: u8 = match G_GAME {
                Play::System(s) => s.sys_run(),
                Play::Stage5B(s) => s.stage_run(),
                _ => 0u8,
            };
            base +% sub
        }
    }
    on Play::System {
        fn sys_run(&mut self) -> u8 {
            r2p_load(22u8) +% play_shared(4u8) +% explicit_play_helper(1u8)
        }
    }
    on Play::Stage5B {
        fn stage_run(&mut self) -> u8 {
            let mut stage_buf: [u8; 64] = [0u8; 64];
            let mut i: u8 = 0u8;
            while i < 64u8 {
                stage_buf[i] = i +% 7u8;
                i = i +% 1u8;
            }
            stage_buf[63u8] +% explicit_play_helper(2u8)
        }
    }
}

static mut G_GAME: Game;

// Declared BEFORE `r2p_load` (lower fn_id) to test fixed-point / caller-before-callee order (#847/#848).
#[inline(never)]
fn gvram_put_row(v: u8) -> u8 {
    (v +% 9u8) ^ 0x5Au8
}

#[inline(never)]
fn r2p_decode_row(seed: u8) -> u8 {
    let mut row: [u8; 64] = [0u8; 64];
    let mut i: u8 = 0u8;
    let mut acc: u8 = seed;
    while i < 64u8 {
        acc = acc +% i +% 3u8;
        row[i] = acc;
        i = i +% 1u8;
    }
    gvram_put_row(row[63u8] ^ row[0u8])
}

#[inline(never)]
fn r2p_load(seed: u8) -> u8 {
    let a: u8 = r2p_decode_row(seed);
    let b: u8 = r2p_decode_row(seed +% 1u8);
    a +% b
}

// Called from both `Play` and `Play::System` (`Play ∈ S`): must NOT be cloned, single copy in `Play`.
#[inline(never)]
fn play_shared(x: u8) -> u8 {
    x +% 17u8
}

// Explicitly pinned to `Play` via `impl Game::Play`: must NOT be cloned.
impl Game::Play {
    #[inline(never)]
    fn explicit_play_helper(x: u8) -> u8 {
        x +% 31u8
    }
}

pub fn main() -> u8 {
    G_GAME.goto(Front);
    let a: u8 = G_GAME.tick();
    G_GAME.goto(Front::AnimTest);
    let b: u8 = G_GAME.tick();
    G_GAME.goto(Play);
    let c: u8 = G_GAME.tick();
    G_GAME.goto(Play::Stage5B);
    let d: u8 = G_GAME.tick();
    a +% b +% c +% d
}
"#;

    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let prog = aun_front::compile_str(0, src).expect("front #848");
    let res = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #848");

    assert!(
        res.max_stack_bytes.is_some(),
        "issue #848: default minimal-cover cloning must preserve static stack analysis"
    );
    for forbidden in [
        "r2p_load",
        "r2p_decode_row",
        "gvram_put_row",
        "play_shared",
        "explicit_play_helper",
    ] {
        assert!(
            !res.asm_listing.contains(forbidden),
            "issue #848: `{forbidden}` must not be hoisted into Resident:\n{}",
            res.asm_listing
        );
    }

    let mut oped_ok = false;
    let mut anim_ok = false;
    let mut play_ok = false;
    let mut sys_ok = false;
    let mut stage5b_ok = false;
    for blob in &res.overlays {
        if blob.state_name.contains("Oped") {
            oped_ok = blob.asm_listing.contains("gvram_put_row__ovlclone_")
                && !blob.asm_listing.contains("r2p_load");
        } else if blob.state_name.contains("AnimTest") {
            anim_ok = blob.asm_listing.contains("r2p_load__ovlclone_")
                && blob.asm_listing.contains("r2p_decode_row__ovlclone_")
                && blob.asm_listing.contains("gvram_put_row__ovlclone_");
        } else if blob.state_name == "Play" {
            play_ok = blob.asm_listing.contains("play_shared:")
                && !blob.asm_listing.contains("play_shared__ovlclone_")
                && blob
                    .asm_listing
                    .contains("Game__Play__explicit_play_helper:")
                && !blob.asm_listing.contains("explicit_play_helper__ovlclone_")
                && !blob.asm_listing.contains("r2p_load");
        } else if blob.state_name.contains("System") {
            sys_ok = blob.asm_listing.contains("r2p_load__ovlclone_")
                && blob.asm_listing.contains("r2p_decode_row__ovlclone_")
                && blob.asm_listing.contains("gvram_put_row__ovlclone_")
                && !blob.asm_listing.contains("play_shared__ovlclone_");
        } else if blob.state_name.contains("Stage5B") {
            stage5b_ok = !blob.asm_listing.contains("r2p_load")
                && !blob.asm_listing.contains("r2p_decode_row")
                && !blob.asm_listing.contains("gvram_put_row")
                && !blob.asm_listing.contains("explicit_play_helper__ovlclone_");
        }
    }
    assert!(
        oped_ok && anim_ok && play_ok && sys_ok && stage5b_ok,
        "issue #848: unexpected overlay placement (oped={oped_ok}, anim={anim_ok}, play={play_ok}, sys={sys_ok}, stage5b={stage5b_ok})"
    );

    // Retired `#[overlay(clone)]` and `#[overlay_clone]` must now be rejected.
    assert!(
        aun_front::compile_str(0, "#[overlay(clone)]\nfn f() -> u8 { 1u8 }").is_err(),
        "issue #848: retired #[overlay(clone)] must be rejected"
    );
    assert!(
        aun_front::compile_str(0, "#[overlay_clone]\nfn f() -> u8 { 1u8 }").is_err(),
        "issue #848: retired #[overlay_clone] must be rejected"
    );
}

#[test]
fn issue844_probe_blob_and_narrowed_match_forwarding_stub_preservation() {
    let src = r#"
target Custom : z80 {
    space MainRam @ 0x0100..0x7FFF;
    space HighRam @ 0x8000..0xBFFF;
    stack MainStack @ 0xDF00..0xDFFF;
}

#[dispatch(patchable)]
machine Game {
    state Boot;
    #[swap_boundary]
    state Play {
        #[swap_boundary(MainRam, HighRam)]
        state System;
        #[swap_boundary(MainRam, HighRam)]
        state Stage1;
        initial System;
    }
    initial Boot;
    transitions {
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
        // State-only 1-line forwarding stub (not in Boot / not in SMC table),
        // called exclusively via narrowed `match` from ancestor `Game::Play`.
        fn sys_stage_end(&mut self, mode: u8) -> u8 {
            sys_stage_end_impl(mode)
        }
    }
    on Play::Stage1 {
        fn tick(&mut self) -> u8 { 7u8 }
    }
}

static mut G_GAME: Game;

impl Game::Play::System {
    #[inline(never)]
    fn sys_stage_end_impl(mode: u8) -> u8 {
        mode +% 13u8
    }
}

impl Game::Play {
    fn play_run() -> u8 {
        match G_GAME {
            Play::System(s) => s.sys_stage_end(29u8),
            _ => 0u8,
        }
    }
}

pub fn main() -> u8 {
    G_GAME.goto(Play);
    G_GAME.tick()
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #844");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0xC000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
        .expect("issue #844: probe_blob and narrowed-match 1-line forwarding stub must compile");
    let sys_blob = out
        .overlays
        .iter()
        .find(|b| b.state_name.contains("System"))
        .expect("System overlay");
    assert!(
        sys_blob
            .asm_listing
            .contains("Game__Play__System__sys_stage_end:"),
        "issue #844: 1-line narrowed-match stub label must be preserved:\n{}",
        sys_blob.asm_listing
    );
}

#[test]
fn issue845_preserve_inherited_parent_boundary_smc_forwarding_stub() {
    let src = r#"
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
    transitions {
        Boot -> Play;
        Play::System -> Play::Stage1;
    }

    on Boot {
        fn app_run(&mut self) -> u8 { 0u8 }
    }
    on Play {
        // 1-line forwarding stub inherited by child boundaries Play::System and Play::Stage1.
        fn app_run(&mut self) -> u8 { play_run() }
    }
    on Play::System {
        fn sys_step(&mut self) -> u8 { 10u8 }
    }
    on Play::Stage1 {
        fn stage_step(&mut self) -> u8 { 20u8 }
    }
}

static mut G_GAME: Game;

impl Game::Play {
    #[inline(never)]
    fn play_run() -> u8 {
        match G_GAME {
            Play::System(s) => s.sys_step(),
            Play::Stage1(s) => s.stage_step(),
            _ => 0u8,
        }
    }
}

pub fn main() -> u8 {
    G_GAME.goto(Play);
    let a: u8 = G_GAME.app_run();
    G_GAME.goto(Play::Stage1);
    let b: u8 = G_GAME.app_run();
    a +% b
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #845");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect(
        "issue #845: inherited parent-boundary 1-line SMC forwarding stub must not be stripped",
    );
    let play_blob = out
        .overlays
        .iter()
        .find(|b| b.state_name == "Play")
        .expect("Play overlay");
    assert!(
        play_blob.asm_listing.contains("Game__Play__app_run:"),
        "issue #845: Game__Play__app_run must be preserved for child SMC tables:\n{}",
        play_blob.asm_listing
    );
}

#[test]
fn issue846_child_overlay_inherits_scoped_runtime_helper_and_overlay_panic_stack() {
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
        state Stage1;
        initial Stage1;
    }
    initial Boot;
    transitions {
        Boot -> Front;
        Boot -> Play;
    }

    on Boot {
        fn tick(&mut self, a: u16, b: u16) -> u16 { a +% b }
    }
    on Front::Oped {
        fn tick(&mut self, a: u16, b: u16) -> u16 {
            assert!(b != 0u16);
            a / b
        }
    }
    on Play {
        fn tick(&mut self, a: u16, b: u16) -> u16 {
            let q: u16 = a / b;
            match G_GAME {
                Play::Stage1(s) => s.stage_div(q, b),
                _ => q,
            }
        }
    }
    on Play::Stage1 {
        fn stage_div(&mut self, a: u16, b: u16) -> u16 {
            // Inherits `__aun_udiv16` from ancestor `Play`, which also duplicates with `Front::Oped`.
            a / b
        }
    }
}

static mut G_GAME: Game;

pub fn main() -> u16 {
    G_GAME.goto(Front);
    let x: u16 = G_GAME.tick(100u16, 7u16);
    G_GAME.goto(Play);
    let y: u16 = G_GAME.tick(200u16, 3u16);
    x +% y
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #846");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        check_asserts: true,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #846");
    assert!(
        out.max_stack_bytes.is_some(),
        "issue #846: child overlay calling ancestor's scoped __aun_udiv16 and overlay __aun_panic must resolve stack cleanly; unknowns: {:?}",
        out.stack_analysis
    );
}

#[test]
fn issue849_state_scoped_private_helpers_in_state_and_impl_blocks() {
    let src = r#"
#[dispatch(patchable)]
machine Game {
    state Boot;
    #[swap_boundary]
    state Play {
        static mut G_RND: u8 = 0u8;

        #[inline(never)]
        fn play_rng() -> u8 {
            G_RND = G_RND +% 3u8;
            G_RND
        }

        #[swap_boundary]
        state Stage1;
        #[swap_boundary]
        state Stage2;
        initial Stage1;
    }
    initial Boot;
    transitions {
        Boot -> Play;
        Play::Stage1 -> Play::Stage2;
    }

    on Boot {
        fn tick(&mut self) -> u8 { 0u8 }
    }
    on Play::Stage1 {
        fn tick(&mut self) -> u8 { stage1_helper(10u8) +% ext_stage1_add(2u8) }
    }
    on Play::Stage2 {
        fn tick(&mut self) -> u8 { play_rng() +% PLAY_LUT[1u8] }
    }
}

impl Game::Play {
    const PLAY_LUT: [u8; 4] = [1u8, 2u8, 3u8, 4u8];
}

impl Game::Play::Stage1 {
    extern "asm" {
        fn ext_stage1_add(x: u8 in A) -> u8 in A clobbers(A, F);
    }

    #[inline(never)]
    fn stage1_helper(x: u8) -> u8 {
        x +% play_rng() +% PLAY_LUT[0u8]
    }
}

static mut G_GAME: Game;

pub fn main() -> u8 {
    G_GAME.goto(Play);
    let a: u8 = G_GAME.tick();
    G_GAME.goto(Play::Stage2);
    let b: u8 = G_GAME.tick();
    a +% b
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #849");
    // Verify private helpers did NOT pollute the machine's dispatch method tables.
    let game = &prog.machines[0];
    for st in &game.states {
        assert!(
            !st.methods.contains_key("play_rng") && !st.methods.contains_key("stage1_helper"),
            "issue #849: state-private helpers must not enter machine dispatch tables"
        );
    }

    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let ext_asm = aun_z80::ExternalAsm {
        name: "stage1.s".into(),
        source: ".area _CODE\n.globl ext_stage1_add\next_stage1_add::\n add a, #5\n ret\n".into(),
        owner_state: Some("Game::Play::Stage1".into()),
        is_startup: false,
    };
    let out =
        aun_z80::compile_z80_with_external_asms(&prog, &[ext_asm], opts).expect("compile #849");
    assert!(
        !out.asm_listing.contains("play_rng") && !out.asm_listing.contains("stage1_helper"),
        "issue #849: state-private helpers must not be placed in Resident:\n{}",
        out.asm_listing
    );
    let play_blob = out
        .overlays
        .iter()
        .find(|b| b.state_name == "Play")
        .expect("Play overlay");
    assert!(
        play_blob.asm_listing.contains("Game__Play__play_rng:"),
        "issue #849: state Play helper must live in Play overlay:\n{}",
        play_blob.asm_listing
    );
    let s1_blob = out
        .overlays
        .iter()
        .find(|b| b.state_name.contains("Stage1"))
        .expect("Stage1 overlay");
    assert!(
        s1_blob
            .asm_listing
            .contains("Game__Play__Stage1__stage1_helper:"),
        "issue #849: impl Game::Play::Stage1 helper must live in Stage1 overlay:\n{}",
        s1_blob.asm_listing
    );

    // Negative check 1: Resident calling state-private helper must fail.
    let bad_res = r#"
machine Game {
    state Play {
        fn secret() -> u8 { 1u8 }
    }
    initial Play;
}
pub fn main() -> u8 { secret() }
"#;
    assert!(
        aun_front::compile_str(0, bad_res).is_err(),
        "issue #849: Resident must not be able to call state-private helper"
    );

    // Negative check 2: Sibling state calling another state's private helper must fail.
    let bad_sib = r#"
machine Game {
    state A { fn a_priv() -> u8 { 1u8 } }
    state B;
    initial A;
    on B { fn tick(&mut self) -> u8 { a_priv() } }
}
pub fn main() -> u8 { 0u8 }
"#;
    assert!(
        aun_front::compile_str(0, bad_sib).is_err(),
        "issue #849: sibling state must not be able to call another state's private helper"
    );

    // Negative check 3: `pub fn` and `&mut self` inside `impl Machine::State` must fail.
    let bad_pub = r#"
machine Game { state A; initial A; }
impl Game::A { pub fn nope() -> u8 { 1u8 } }
pub fn main() -> u8 { 0u8 }
"#;
    assert!(
        aun_front::compile_str(0, bad_pub).is_err(),
        "issue #849: pub fn in impl Machine::State must be rejected"
    );
    let bad_self = r#"
machine Game { state A; initial A; }
impl Game::A { fn nope(&mut self) -> u8 { 1u8 } }
pub fn main() -> u8 { 0u8 }
"#;
    assert!(
        aun_front::compile_str(0, bad_self).is_err(),
        "issue #849: self receiver in impl Machine::State must be rejected"
    );
}

#[test]
fn issue850_bypass_single_jp_thunks_preserves_cross_blob_smc_state_methods() {
    // Reproduces #850: inside `Game::Play`, an unrelated single-`jp` thunk (`play_wrap -> play_core`)
    // triggers `bypass_single_jp_thunks` (`rewrote = true`). The same blob also defines the 1-line
    // SMC state method `Game__Play__app_run: jp Game__Play__play_run`, which is referenced ONLY by
    // child `#[swap_boundary]` SMC tables (`Play::System`, `Play::Stage1`).
    // `bypass_single_jp_thunks` must NOT delete `Game__Play__app_run`.
    let src = r#"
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
    transitions {
        Boot -> Play;
        Play::System -> Play::Stage1;
    }

    on Boot {
        fn app_run(&mut self) -> u8 { 0u8 }
    }
    on Play {
        fn app_run(&mut self) -> u8 { play_run() }
    }
    on Play::System {
        fn sys_step(&mut self) -> u8 { 11u8 }
    }
    on Play::Stage1 {
        fn stage_step(&mut self) -> u8 { 22u8 }
    }
}

static mut G_GAME: Game;

impl Game::Play {
    #[inline(never)]
    fn play_core(x: u8) -> u8 {
        x +% 3u8
    }

    // Unrelated single-`jp` thunk in `Game::Play` that forces `bypass_single_jp_thunks`
    // to set `rewrote = true` and enter its dead-thunk pruning pass.
    #[inline(never)]
    fn play_wrap(x: u8) -> u8 {
        play_core(x)
    }

    #[inline(never)]
    fn play_run() -> u8 {
        let base: u8 = play_wrap(5u8);
        let sub: u8 = match G_GAME {
            Play::System(s) => s.sys_step(),
            Play::Stage1(s) => s.stage_step(),
            _ => 0u8,
        };
        base +% sub
    }
}

pub fn main() -> u8 {
    G_GAME.goto(Play);
    let a: u8 = G_GAME.app_run();
    G_GAME.goto(Play::Stage1);
    let b: u8 = G_GAME.app_run();
    a +% b
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #850");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
        .expect("issue #850: bypass_single_jp_thunks must not delete cross-blob SMC state methods");
    let play_blob = out
        .overlays
        .iter()
        .find(|b| b.state_name == "Play")
        .expect("Play overlay");
    assert!(
        play_blob.asm_listing.contains("Game__Play__app_run:"),
        "issue #850: Game__Play__app_run must survive bypass_single_jp_thunks:\n{}",
        play_blob.asm_listing
    );
}

#[test]
fn issue851_nested_swap_boundary_preserves_wpo_register_abi_and_ancestor_inlining() {
    let src = r#"
struct Obj {
    x: u8,
    y: u8,
    vx: u8,
    vy: u8,
    flags: u8,
}

static mut OBJ: Obj = Obj { x: 1u8, y: 2u8, vx: 3u8, vy: 4u8, flags: 0u8 };
static mut OBJ2: Obj = Obj { x: 1u8, y: 2u8, vx: 3u8, vy: 4u8, flags: 0u8 };
static mut ACC: u8 = 0u8;

#[dispatch(patchable)]
machine Game {
    state Boot;
    #[swap_boundary]
    state Play {
        #[swap_boundary]
        state Stage1;
        #[swap_boundary]
        state Stage2;
        initial Stage1;
    }
    initial Boot;
    transitions {
        Boot -> Play;
        Play::Stage1 -> Play::Stage2;
    }

    on Boot {
        fn tick(&mut self) -> u8 { 0u8 }
    }
    on Play::Stage1 {
        fn tick(&mut self) -> u8 {
            let a: u8 = play_five_args(1u8, 2u8, 3u8, 4u8, 5u8);
            let b: u8 = play_mut_obj(&mut OBJ, 2u8);
            let c: u8 = play_tiny_inline(a);
            a +% b +% c
        }
    }
    on Play::Stage2 {
        fn tick(&mut self) -> u8 {
            let a: u8 = play_five_args(6u8, 7u8, 8u8, 9u8, 10u8);
            let b: u8 = play_mut_obj(&mut OBJ2, 3u8);
            let c: u8 = play_tiny_inline(b);
            a +% b +% c
        }
    }
}

impl Game::Play {
    #[inline(never)]
    fn play_five_args(a: u8, b: u8, c: u8, d: u8, e: u8) -> u8 {
        ACC = ACC +% a +% b +% c +% d +% e;
        ACC
    }

    #[inline(never)]
    fn play_mut_obj(p: &mut Obj, k: u8) -> u8 {
        p.x = p.x +% k;
        p.y = p.y +% p.vx;
        p.vx = p.vx +% 1u8;
        p.vy = p.vy +% k;
        p.flags = p.flags ^ k;
        p.x +% p.y +% p.vx +% p.vy +% p.flags
    }

    #[inline(always)]
    fn play_tiny_inline(x: u8) -> u8 {
        (x +% 1u8) ^ 0x5Au8
    }
}

static mut G_GAME: Game;

pub fn main() -> u8 {
    G_GAME.goto(Play);
    let a: u8 = G_GAME.tick();
    G_GAME.goto(Play::Stage2);
    let b: u8 = G_GAME.tick();
    a +% b
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #851");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let opt = aun_ir::pipeline::prepare(
        &prog,
        aun_ir::TargetArch::Z80,
        &aun_ir::pipeline::PrepareOptions::from_checks(
            true, false, false, false, false, false, false,
        ),
    )
    .into_program();
    let analysis = aun_z80::analysis::ProgramAnalysis::analyze(&opt);

    let find_fa = |suffix: &str| {
        let idx = opt
            .functions
            .iter()
            .position(|f| f.name.ends_with(suffix))
            .unwrap_or_else(|| panic!("missing fn {suffix}"));
        &analysis.fns[idx]
    };

    let fa_five = find_fa("::play_five_args");
    assert!(
        fa_five.uses_reg_param2,
        "issue #851: parent-boundary play_five_args called by child boundaries must keep uses_reg_param2"
    );
    assert!(
        !fa_five.extra_reg_params.is_empty(),
        "issue #851: parent-boundary play_five_args called by child boundaries must keep extra_reg_params"
    );

    let fa_obj = find_fa("::play_mut_obj");
    assert!(
        fa_obj.ix_in_reg,
        "issue #851: parent-boundary play_mut_obj called by child boundaries must pass &mut Obj in IX"
    );

    // Ancestor `#[inline(always)]` helper must inline into child boundaries `Stage1` and `Stage2`.
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #851");
    for blob in &out.overlays {
        if blob.state_name.contains("Stage1") || blob.state_name.contains("Stage2") {
            assert!(
                !blob
                    .asm_listing
                    .contains("call Game__Play__play_tiny_inline"),
                "issue #851: ancestor #[inline(always)] helper must inline into {}:\n{}",
                blob.state_name,
                blob.asm_listing
            );
        }
    }
}

#[test]
fn issue852_deduplicate_loadop_prefixes_and_compact_hsm_trampolines() {
    let src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBE00..0xBFFF;
    on_swap(ops: &const [LoadOp]) => app_swap(ops);
}

static mut SWAP_CNT: u8 = 0u8;
fn app_swap(ops: &const [LoadOp]) {
    SWAP_CNT = SWAP_CNT +% (ops.len() as u8);
}

#[dispatch(patchable)]
machine Game {
    state Boot;
    #[swap_boundary]
    state Play {
        #[swap_boundary]
        state System;
        #[swap_boundary]
        state Stage1;
        #[swap_boundary]
        state Stage2;
        #[swap_boundary]
        state Stage3;
        #[swap_boundary]
        state Stage4;
        initial System;
    }
    initial Boot;
    transitions {
        Boot -> Play;
        Play::System -> Play::Stage1 | Play::Stage2 | Play::Stage3 | Play::Stage4;
        Play::Stage1 -> Play::System;
        Play::Stage2 -> Play::System;
        Play::Stage3 -> Play::System;
        Play::Stage4 -> Play::System;
    }

    on Boot {
        fn tick(&mut self, sel: u8) -> u8 {
            if sel == 0u8 { goto Play; }
            0u8
        }
    }
    on Play::System {
        fn tick(&mut self, sel: u8) -> u8 {
            if sel == 1u8 { goto Play::Stage1; }
            if sel == 2u8 { goto Play::Stage2; }
            if sel == 3u8 { goto Play::Stage3; }
            if sel == 4u8 { goto Play::Stage4; }
            10u8
        }
    }
    on Play::Stage1 {
        fn tick(&mut self, _sel: u8) -> u8 { goto Play::System; }
    }
    on Play::Stage2 {
        fn tick(&mut self, _sel: u8) -> u8 { goto Play::System; }
    }
    on Play::Stage3 {
        fn tick(&mut self, _sel: u8) -> u8 { goto Play::System; }
    }
    on Play::Stage4 {
        fn tick(&mut self, _sel: u8) -> u8 { goto Play::System; }
    }
}

static mut G_GAME: Game;

pub fn main() -> u8 {
    let a: u8 = G_GAME.tick(0u8);
    let b: u8 = G_GAME.tick(1u8);
    let c: u8 = G_GAME.tick(0u8);
    a +% b +% c +% SWAP_CNT
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #852");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #852");
    assert!(
        out.max_stack_bytes.is_some(),
        "issue #852: compact table-driven HSM trampoline must resolve static stack cleanly"
    );
    assert!(
        out.asm_listing.contains("__aun_tr_exec_m0:"),
        "issue #852: OptGoal::Size must emit shared __aun_tr_exec_m0 helper:\n{}",
        out.asm_listing
    );
    // Stage1..Stage4 are only entered from Play::System (lca == Play), so their LoadOp tables
    // must each contain only 1 LoadOp (6 bytes = 1 .db line + 1 .dw line), NOT 2!
    for sid in 3..=6 {
        let lbl = format!("__aun_swap_m0_t{sid}:");
        let pos = out
            .asm_listing
            .find(&lbl)
            .unwrap_or_else(|| panic!("missing {lbl}"));
        let slice = &out.asm_listing[pos + lbl.len()..];
        let next_lbl = slice.find("\n__aun_").unwrap_or(slice.len());
        let tbl_body = &slice[..next_lbl];
        let db_count = tbl_body.matches(".db ").count();
        assert_eq!(
            db_count, 1,
            "issue #852: unreachable Play LoadOp prefix must be trimmed for {lbl}:\n{tbl_body}"
        );
    }
}

#[test]
fn issue853_overlay_reuses_resident_and_ancestor_outliner_helpers() {
    // Resident creates an `__aun_out_*` helper for a repeated sequence (`sink_mix` setup +
    // global stores). The child `#[swap_boundary]` overlay uses the exact same sequence once
    // (or twice) and must reuse Resident's `__aun_out_*` helper at 0 B new helper cost instead
    // of duplicating it as `__aun_out_ovl*`.
    let src = r#"
target TestTgt : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBE00..0xBFFF;
    on_swap(ops: &const [LoadOp]) => my_swap(ops);
}

static mut G_A: u8 = 0u8;
static mut G_B: u8 = 0u8;
static mut G_C: u8 = 0u8;
static mut G_D: u8 = 0u8;
static mut G_ACC: u8 = 0u8;

#[inline(never)]
fn sink_mix(x: u8) {
    G_ACC = G_ACC +% x;
}

#[inline(never)]
fn res_seq_a() {
    G_A = 0x11u8;
    G_B = 0x22u8;
    G_C = 0x33u8;
    G_D = 0x44u8;
    sink_mix(0x55u8);
}

#[inline(never)]
fn res_seq_b() {
    G_A = 0x11u8;
    G_B = 0x22u8;
    G_C = 0x33u8;
    G_D = 0x44u8;
    sink_mix(0x55u8);
}

#[inline(never)]
fn res_seq_c() {
    G_A = 0x11u8;
    G_B = 0x22u8;
    G_C = 0x33u8;
    G_D = 0x44u8;
    sink_mix(0x55u8);
}

fn my_swap(ops: &const [LoadOp]) {
    G_ACC = G_ACC +% (ops.len() as u8);
}

#[dispatch(patchable)]
machine Mode {
    state Idle;
    #[swap_boundary]
    state Active {
        #[inline(never)]
        fn child_work() {
            G_A = 0x11u8;
            G_B = 0x22u8;
            G_C = 0x33u8;
            G_D = 0x44u8;
            sink_mix(0x55u8);
        }
    }
    initial Idle;
    transitions {
        Idle -> Active;
    }
    on Idle {
        fn run(&mut self) -> u8 {
            goto Active;
        }
    }
    on Active {
        fn run(&mut self) -> u8 {
            child_work();
            G_ACC
        }
    }
}

static mut G_MODE: Mode;

pub fn main() -> u8 {
    res_seq_a();
    res_seq_b();
    res_seq_c();
    let _ = G_MODE.run();
    G_MODE.run()
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #853");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #853");
    assert!(
        out.asm_listing.contains("__aun_out_0:"),
        "expected Resident to emit __aun_out_0:\n{}",
        out.asm_listing
    );
    let active_ovl = out
        .overlays
        .iter()
        .find(|o| o.state_name.contains("Active"))
        .expect("Active overlay");
    assert!(
        active_ovl.asm_listing.contains("call __aun_out_0")
            || active_ovl.asm_listing.contains("jp __aun_out_0"),
        "issue #853: Active overlay must reuse Resident's __aun_out_0 helper:\n{}",
        active_ovl.asm_listing
    );
    assert!(
        !active_ovl.asm_listing.contains("__aun_out_ovl"),
        "issue #853: Active overlay should not duplicate Resident's outliner locally:\n{}",
        active_ovl.asm_listing
    );
    assert!(
        out.max_stack_bytes.is_some(),
        "issue #853: cross-blob outliner call must resolve static stack depth cleanly"
    );
}

#[test]
fn issue854_nested_swap_boundary_overlaps_non_concurrent_resident_frames() {
    // Resident's `swap_loader` (called only during `on_swap`) has a 48-byte local array frame
    // that is non-concurrent with `Play`'s `physics_step` (48-byte local array) and `Stage1`'s
    // `stage_work` (48-byte local array). With #854, 2-level `#[swap_boundary]` must reuse
    // Resident's dead frame pool instead of stacking 48 + 48 + 48 non-overlapping bytes!
    let make_src = |parent_boundary: &str| {
        format!(
            r#"
target pc88sr : z80 {{
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBE00..0xBFFF;
    on_swap(ops: &const [LoadOp]) => app_swap(ops);
}}

static mut G_OUT: u8 = 0u8;

#[inline(never)]
fn app_swap(ops: &const [LoadOp]) {{
    let mut buf: [u8; 48] = [0u8; 48];
    let n: u8 = ops.len() as u8;
    let mut i: u8 = 0u8;
    while i < 48u8 {{
        buf[i as u16] = i +% n;
        i = i +% 1u8;
    }}
    G_OUT = G_OUT +% buf[47];
}}

#[dispatch(patchable)]
machine Game {{
    state Boot;
    {parent_boundary}
    state Play {{
        #[inline(never)]
        fn physics_step(seed: u8) -> u8 {{
            let mut work: [u8; 48] = [0u8; 48];
            let mut i: u8 = 0u8;
            while i < 48u8 {{
                work[i as u16] = seed +% i;
                i = i +% 1u8;
            }}
            work[0] +% work[47]
        }}
        #[swap_boundary]
        state Stage1 {{
            #[inline(never)]
            fn stage_work(seed: u8) -> u8 {{
                let mut tmp: [u8; 48] = [0u8; 48];
                let mut i: u8 = 0u8;
                while i < 48u8 {{
                    tmp[i as u16] = seed ^ i;
                    i = i +% 1u8;
                }}
                tmp[1] +% tmp[46]
            }}
        }}
        initial Stage1;
    }}
    initial Boot;
    transitions {{
        Boot -> Play;
    }}
    on Boot {{
        fn tick(&mut self, seed: u8) -> u8 {{
            let _ = seed;
            goto Play;
        }}
    }}
    on Play::Stage1 {{
        fn tick(&mut self, seed: u8) -> u8 {{
            let a: u8 = physics_step(seed);
            let b: u8 = stage_work(seed);
            a +% b +% G_OUT
        }}
    }}
}}

static mut G_GAME: Game;

pub fn main() -> u8 {{
    let _ = G_GAME.tick(1u8);
    G_GAME.tick(7u8)
}}
"#
        )
    };

    let compile_case = |parent_boundary: &str| {
        let src = make_src(parent_boundary);
        let prog = aun_front::compile_str(0, &src).expect("front #854");
        let opts = CompileOptions {
            code_origin: 0x0100,
            auto_ram_base: true,
            ..CompileOptions::release()
        };
        aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #854")
    };

    let out_1lvl = compile_case("");
    let out_2lvl = compile_case("#[swap_boundary]");

    let floor_1lvl = out_1lvl
        .overlays
        .iter()
        .find(|o| o.state_name.contains("Stage1"))
        .expect("1lvl Stage1")
        .budget_end;
    let floor_2lvl = out_2lvl
        .overlays
        .iter()
        .find(|o| o.state_name.contains("Stage1"))
        .expect("2lvl Stage1")
        .budget_end;

    // Adding `#[swap_boundary]` on `Play` must NOT lower `Stage1`'s MainRam ceiling by 48+ B!
    assert!(
        floor_2lvl + 16 >= floor_1lvl,
        "issue #854: 2-level Stage1 budget_end (0x{floor_2lvl:04X}) regressed below 1-level (0x{floor_1lvl:04X}); 1lvl ram_base=0x{:04X}, 2lvl ram_base=0x{:04X}",
        out_1lvl.ram_base,
        out_2lvl.ram_base
    );

    // Also verify Play::physics_step and Stage1::stage_work reuse Resident's dead frame pool
    // (their frames sit >= out_2lvl.ram_base instead of pushing Stage1's ceiling down by 96 B).
    let phys_frame = out_2lvl
        .fn_frames
        .iter()
        .find(|f| f.name.contains("physics_step"))
        .expect("physics_step frame");
    let stage_frame = out_2lvl
        .fn_frames
        .iter()
        .find(|f| f.name.contains("stage_work"))
        .expect("stage_work frame");
    assert!(
        phys_frame.locals_base >= out_2lvl.ram_base,
        "issue #854: Play::physics_step (0x{:04X}) should overlap Resident dead frame pool (>= 0x{:04X})",
        phys_frame.locals_base,
        out_2lvl.ram_base
    );
    assert!(
        stage_frame.locals_base >= out_2lvl.ram_base,
        "issue #854: Stage1::stage_work (0x{:04X}) should overlap Resident dead frame pool (>= 0x{:04X})",
        stage_frame.locals_base,
        out_2lvl.ram_base
    );
}

#[test]
fn issue855_ldi_run_and_private_state_helpers_do_not_trigger_callback_stacking() {
    // 1) `scan_asm_call_targets` must exempt compiler-synthesized `__aun_ldi_run_*` `jp (iy)`.
    let prog_dummy = aun_front::compile_str(0, "pub fn main() {}").expect("front dummy");
    let scan = aun_ir::call_graph::scan_asm_call_targets(
        &prog_dummy,
        "jp (iy)\n__aun_ldi_run_12_3:\n    ldi\n    ldi\n    ldi\n    ldi",
    );
    assert!(
        !scan.has_indirect && !scan.has_unknown && scan.callees.is_empty(),
        "issue #855: __aun_ldi_run_* template must not set has_indirect/has_unknown: {scan:?}"
    );

    // 2) Private `impl Machine::State` helpers must NOT be treated as external callback roots
    //    in Uchiguri, so two non-concurrent private helpers in the same `#[swap_boundary]`
    //    (even when one invokes a BC-clobbering extern) must still share RAM!
    let src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBE00..0xBFFF;
    on_swap(ops: &const [LoadOp]) => app_swap(ops);
}

extern "asm" {
    fn ext_side(v: u8 in A) clobbers(AF, BC, DE, HL);
}

fn app_swap(ops: &const [LoadOp]) {
    let _ = ops.len();
}

#[dispatch(patchable)]
machine Game {
    state Boot;
    #[swap_boundary]
    state Play {
        #[inline(never)]
        fn helper_a(seed: u8) -> u8 {
            let mut buf_a: [u8; 40] = [0u8; 40];
            let mut i: u8 = 0u8;
            while i < 40u8 {
                buf_a[i as u16] = seed +% i;
                i = i +% 1u8;
            }
            ext_side(buf_a[0]);
            buf_a[39]
        }
        #[inline(never)]
        fn helper_b(seed: u8) -> u8 {
            let mut buf_b: [u8; 40] = [0u8; 40];
            let mut i: u8 = 0u8;
            while i < 40u8 {
                buf_b[i as u16] = seed ^ i;
                i = i +% 1u8;
            }
            buf_b[39]
        }
    }
    initial Boot;
    transitions {
        Boot -> Play;
    }
    on Boot {
        fn tick(&mut self, seed: u8) -> u8 {
            let _ = seed;
            goto Play;
        }
    }
    on Play {
        fn tick(&mut self, seed: u8) -> u8 {
            let a: u8 = helper_a(seed);
            let b: u8 = helper_b(seed);
            a +% b
        }
    }
}

static mut G_GAME: Game;

pub fn main() -> u8 {
    let _ = G_GAME.tick(1u8);
    G_GAME.tick(5u8)
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #855");
    let opts = CompileOptions {
        code_origin: 0x0100,
        auto_ram_base: true,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &["ext_side:\n    ret\n"], opts)
        .expect("compile #855");
    let fa = out
        .fn_frames
        .iter()
        .find(|f| f.name.contains("helper_a"))
        .expect("helper_a frame");
    let fb = out
        .fn_frames
        .iter()
        .find(|f| f.name.contains("helper_b"))
        .expect("helper_b frame");
    // Non-concurrent private state helpers `helper_a` (calling extern) and `helper_b` must
    // overlap their 40-byte frames instead of stacking to 80+ bytes!
    let a_end = fa.locals_base + fa.locals_size + fa.scratch_size;
    let b_end = fb.locals_base + fb.locals_size + fb.scratch_size;
    let overlaps = fa.locals_base < b_end && fb.locals_base < a_end;
    assert!(
        overlaps,
        "issue #855: non-concurrent private state helpers must overlap frames: helper_a=0x{:04X}..0x{:04X}, helper_b=0x{:04X}..0x{:04X}",
        fa.locals_base, a_end, fb.locals_base, b_end
    );
}

#[test]
fn issue856_post_loop_bitand_branch_diamonds_not_folded_to_constant() {
    let src = r#"
const S0: [u8; 4] = [1u8, 2u8, 3u8, 4u8];
const S1: [u8; 4] = [5u8, 6u8, 7u8, 8u8];

struct Pin { cnt: u8, sx: u8, sy: u8 }
struct St {
    anim_tick: u8,
    pin: [Pin; 2],
    cosmic_mode: u8,
    navel_mode: u8,
}
static mut ST: St = St {
    anim_tick: 0u8,
    pin: [Pin { cnt: 0u8, sx: 0u8, sy: 0u8 }; 2],
    cosmic_mode: 0u8,
    navel_mode: 0u8,
};
static mut OUT8: u8 = 0u8;
static mut OUT16: u16 = 0u16;

#[inline(never)]
fn draw_halo(x: u8, y: u8, c: u8) { OUT8 = x +% y +% c; }

#[inline(never)]
fn draw_spr(x: u8, y: u8, m: u16, c: u8) { OUT16 = m; OUT8 = x +% y +% c; }

#[inline(never)]
pub fn render_vfx() {
    let tick: u8 = ST.anim_tick;
    let pin_clr: u8 = if (tick & 1u8) == 0u8 { 5u8 } else { 7u8 };
    for s in 0u8..2u8 {
        let pn: &Pin = &ST.pin[s];
        if pn.cnt != 0u8 {
            draw_halo(pn.sx, pn.sy, pin_clr);
        }
    }
    if ST.cosmic_mode >= 3u8 {
        let smask: u16 = if (tick & 1u8) == 0u8 {
            addr_of(S0)
        } else {
            addr_of(S1)
        };
        draw_spr(1u8, 2u8, smask, 2u8);
    }
    let nm: u8 = ST.navel_mode;
    if nm == 1u8 {
        let nclr: u8 = if (tick & 1u8) == 0u8 { 4u8 } else { 2u8 };
        draw_halo(1u8, 2u8, nclr);
    } else if nm >= 2u8 && nm < 4u8 {
        let hclr: u8 = if (tick & 1u8) != 0u8 { 2u8 } else { 5u8 };
        draw_halo(1u8, 2u8, hclr);
    }
}

pub fn main() -> u8 {
    ST.cosmic_mode = 3u8;
    ST.navel_mode = 2u8;
    ST.anim_tick = 0u8;
    render_vfx();
    let even_out8: u8 = OUT8;
    let even_out16: u16 = OUT16;
    ST.anim_tick = 1u8;
    render_vfx();
    let odd_out8: u8 = OUT8;
    let odd_out16: u16 = OUT16;
    let mut ok: u8 = 0u8;
    if even_out8 == 8u8 { ok = ok | 1u8; }
    if odd_out8 == 5u8 { ok = ok | 2u8; }
    if even_out16 != odd_out16 { ok = ok | 4u8; }
    ok
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #856");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #856");
    assert!(
        out.asm_listing.contains("S0") && out.asm_listing.contains("S1"),
        "issue #856: both S0 and S1 must be referenced:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(
        cpu.a, 7,
        "issue #856: even/odd tick branches must both work"
    );
}

#[test]
fn issue858_page_aligned_hl_add_uses_set_h_and_high_byte_add() {
    let src = r#"
volatile static mut GVRAM: [u8; 16384] @ 0xC000;
static mut G_OUT16: u16 = 0u16;

#[inline(never)]
pub fn write_gvram_pair(off: u16, m: u8) {
    GVRAM[off] = m;
    GVRAM[off +% 80u16] = m;
}

#[inline(never)]
pub fn add_page_general(x: u16) -> u8 {
    G_OUT16 = x +% 0xC000u16;
    1u8
}

pub fn main() -> u8 {
    write_gvram_pair(0x0123u16, 0x5Au8);
    let a: u8 = GVRAM[0x0123u16];
    let b: u8 = GVRAM[0x0173u16];
    let _ = add_page_general(0x1234u16);
    let c: u16 = G_OUT16;
    let mut ok: u8 = 0u8;
    if a == 0x5Au8 { ok = ok | 1u8; }
    if b == 0x5Au8 { ok = ok | 2u8; }
    if c == 0xD234u16 { ok = ok | 4u8; }
    ok
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #858");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #858");
    assert!(
        out.asm_listing.contains("set 7, h") && out.asm_listing.contains("set 6, h"),
        "issue #858: GVRAM[off] must lower +0xC000 to `set 7, h; set 6, h`:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("ld de, 0xC000"),
        "issue #858: neither GVRAM[off] nor add_page_general should emit `ld de, 0xC000`:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 7, "issue #858: Z80 VM execution must return 7");
}

#[test]
fn issue860_eliminates_redundant_ld_d_a_cp_d_swaps() {
    let src = r#"
static mut G_X: u8 = 0u8;
static mut G_PAD: [u8; 32] = [0u8; 32];
static mut G_Y: u8 = 0u8;
static mut G_OUT: u8 = 0u8;

#[inline(never)]
pub fn cmp_reg_vs_mem(c: u8) -> u8 {
    if c == G_X {
        11u8
    } else {
        22u8
    }
}

#[inline(never)]
pub fn cmp_mem_vs_mem() -> u8 {
    if G_X < G_Y {
        G_OUT = 1u8;
        1u8
    } else {
        G_OUT = 2u8;
        2u8
    }
}

pub fn main() -> u8 {
    G_X = 7u8;
    G_Y = 10u8;
    let a: u8 = cmp_reg_vs_mem(7u8);
    let b: u8 = cmp_reg_vs_mem(3u8);
    let c: u8 = cmp_mem_vs_mem();
    G_X = 12u8;
    let d: u8 = cmp_mem_vs_mem();
    let mut ok: u8 = 0u8;
    if a == 11u8 && b == 22u8 { ok = ok | 1u8; }
    if c == 1u8 && d == 2u8 { ok = ok | 2u8; }
    ok
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #860");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #860");
    assert!(
        !out.asm_listing.contains("cp d"),
        "issue #860: neither reg-vs-mem nor mem-vs-mem comparison should emit `ld d, a; ...; cp d`:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("cp (hl)"),
        "issue #860: mem-vs-mem comparison should use `ld hl, ...; ld a, (...); cp (hl)`:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 3, "issue #860: Z80 VM execution must return 3");
}

#[test]
fn issue857_no_a_spill_or_push_af_across_volatile_store_and_hl_stride() {
    let src = r#"
volatile static mut GVRAM_ALU: [u8; 16384] @ 0xC000;

struct Particle {
    off: u16,
    mask: u8,
}

static mut PARTS: [Particle; 4] = [
    Particle { off: 0x0010u16, mask: 0xAAu8 },
    Particle { off: 0x0020u16, mask: 0x55u8 },
    Particle { off: 0x0030u16, mask: 0x33u8 },
    Particle { off: 0x0040u16, mask: 0xCCu8 },
];

#[inline(never)]
pub fn erase_particles() {
    for i in 0u8..4u8 {
        let p: &Particle = &PARTS[i];
        let off: u16 = p.off;
        let m: u8 = p.mask;
        GVRAM_ALU[off] = m;
        GVRAM_ALU[off +% 80u16] = m;
    }
}

pub fn main() -> u8 {
    erase_particles();
    let a: u8 = GVRAM_ALU[0x0010u16];
    let b: u8 = GVRAM_ALU[0x0060u16];
    let c: u8 = GVRAM_ALU[0x0040u16];
    let d: u8 = GVRAM_ALU[0x0090u16];
    let mut ok: u8 = 0u8;
    if a == 0xAAu8 && b == 0xAAu8 { ok = ok | 1u8; }
    if c == 0xCCu8 && d == 0xCCu8 { ok = ok | 2u8; }
    ok
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #857");
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #857");
    let fn_asm = out
        .asm_listing
        .split("\nerase_particles:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !fn_asm.contains("push af")
            && !fn_asm.contains("ld (__aun_ram")
            && !fn_asm.contains("ld a, (__aun_ram"),
        "issue #857: erase_particles must not spill/push A across ld (hl), a + add hl, de:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    assert_eq!(cpu.a, 3, "issue #857: Z80 VM execution must return 3");
}

#[test]
fn issue859_2d_ldir_elides_zero_stride_hoists_const_sub_and_dedups_sldi() {
    let src = r#"
volatile static mut GVRAM: [u8; 4096] @ 0xC000;
static mut BUF1: [u8; 64] = [0u8; 64];
static mut BUF2: [u8; 64] = [0u8; 64];

#[inline(never)]
#[specialize(is_restore)]
fn copy_rect_2d_ldir(gv_in: u16, buf_in: u16, w: u8, h: u8, is_restore: bool) -> u16 {
    let mut src: u16 = if is_restore { buf_in } else { gv_in };
    let mut dst: u16 = if is_restore { gv_in } else { buf_in };
    let ss: u16 = if is_restore { w as u16 } else { 80u16 };
    let ds: u16 = if is_restore { 80u16 } else { w as u16 };
    if w != 0u8 {
        unsafe {
            for _r in 0u8..h {
                for x in 0u8..w {
                    mem_write_u8(dst +% (x as u16), mem_read_u8(src +% (x as u16)));
                }
                src = src +% ss;
                dst = dst +% ds;
            }
        }
    }
    if is_restore { src } else { dst }
}

#[inline(never)]
fn blit_2x_a(dst_off: u16, rows: u8) {
    let mut s: u16 = addr_of(BUF1);
    let mut d: u16 = 0xC000u16 +% dst_off;
    unsafe {
        for _r in 0u8..rows {
            mem_write_u8(d, mem_read_u8(s));
            mem_write_u8(d +% 1u16, mem_read_u8(s +% 1u16));
            s = s +% 2u16;
            d = d +% 80u16;
        }
    }
}

#[inline(never)]
fn blit_2x_b(dst_off: u16, rows: u8) {
    let mut s: u16 = addr_of(BUF2);
    let mut d: u16 = 0xC000u16 +% dst_off;
    unsafe {
        for _r in 0u8..rows {
            mem_write_u8(d, mem_read_u8(s));
            mem_write_u8(d +% 1u16, mem_read_u8(s +% 1u16));
            s = s +% 2u16;
            d = d +% 80u16;
        }
    }
}

pub fn main() -> u8 {
    GVRAM[0u16] = 0x11u8;
    GVRAM[1u16] = 0x22u8;
    GVRAM[80u16] = 0x33u8;
    GVRAM[81u16] = 0x44u8;
    let _ = copy_rect_2d_ldir(0xC000u16, addr_of(BUF1), 2u8, 2u8, false);
    let _ = copy_rect_2d_ldir(0xC100u16, addr_of(BUF1), 2u8, 2u8, true);
    BUF2[0] = 0x55u8;
    BUF2[1] = 0x66u8;
    BUF2[2] = 0x77u8;
    BUF2[3] = 0x88u8;
    blit_2x_a(0x0200u16, 2u8);
    blit_2x_b(0x0300u16, 2u8);
    let mut ok: u8 = 0u8;
    if GVRAM[0x0100u16] == 0x11u8 && GVRAM[0x0151u16] == 0x44u8 { ok = ok | 1u8; }
    if GVRAM[0x0200u16] == 0x11u8 && GVRAM[0x0251u16] == 0x44u8 { ok = ok | 2u8; }
    if GVRAM[0x0300u16] == 0x55u8 && GVRAM[0x0351u16] == 0x88u8 { ok = ok | 4u8; }
    ok
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #859");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let opts = CompileOptions {
        code_origin: 0x0100,
        ram_base: 0x8000,
        ..CompileOptions::release()
    };
    let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile #859");
    // Part 2: `blit_2x_a` and `blit_2x_b` share the exact same `w=2, d_stride=80` strided-LDI
    // loop, so `--opt size` must deduplicate them into one `__aun_out_sldi_0` helper.
    assert!(
        out.asm_listing.contains("__aun_out_sldi_0:"),
        "issue #859: identical __aun_sldi_* loops must be deduplicated under OptGoal::Size:\n{}",
        out.asm_listing
    );
    // Part 1: specialized `copy_rect_2d_ldir` (save, `is_restore=false`) has `ds == w`, so its
    // inner `ldir` loop must NOT contain `ex de, hl` or per-row `sbc a, a`.
    let spec_save = out
        .asm_listing
        .split("copy_rect_2d_ldir__spec_0:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let spec_save_loop = spec_save
        .split("\n    ldir\n")
        .nth(1)
        .unwrap_or("")
        .split("\n    djnz ")
        .next()
        .unwrap_or("");
    assert!(
        !spec_save_loop.is_empty()
            && !spec_save_loop.contains("ex de, hl")
            && !spec_save_loop.contains("sub ")
            && !spec_save_loop.contains("sbc "),
        "issue #859: specialized save copy_rect_2d_ldir inner loop must elide zero dst stride and hoist const sub:\n{spec_save}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 200_000);
    assert_eq!(cpu.a, 7, "issue #859: Z80 VM execution must return 7");
}

#[test]
fn issue866_omit_dead_mulfix_s16_when_only_trunc_used() {
    let src = r#"
        #[fixed_rounding(trunc)]
        #[inline(never)]
        fn qmul(a: q8_8, b: q8_8) -> q8_8 {
            a * b
        }

        static mut G_A: q8_8;
        static mut G_B: q8_8;

        pub fn main() -> u8 {
            G_A = q8_8::from_raw(-384i16); // -1.5
            G_B = q8_8::from_raw(512i16);  //  2.0
            let r: q8_8 = qmul(G_A, G_B);  // -3.0 = -768
            if r.raw() == -768i16 { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #866");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #866");
    assert!(
        out.asm_listing.contains("__aun_mulfix_s16_trunc:"),
        "issue #866: expected __aun_mulfix_s16_trunc helper:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("__aun_mulfix_u16:"),
        "issue #866: expected __aun_mulfix_u16 core helper:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("__aun_mulfix_s16:"),
        "issue #866: dead __aun_mulfix_s16 must not be emitted when only trunc is called:\n{}",
        out.asm_listing
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #866: Z80 VM execution must return 1");
}

#[test]
fn issue861_folds_dyn_bank_store_and_shares_exit_ei_body() {
    let src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBE00..0xBFFF;
            bank_group HighWindow @ 0xC000..0xFFFF {
                bank HighMainRam @ 0xC000..0xFFFF;
                bank VramAlu @ 0xC000..0xFFFF requires di;
                default HighMainRam;
                switch(to) {
                    HighMainRam => { io_out(0x35, 0x00); io_out(0x5F, 0x00); }
                    VramAlu     => { io_out(0x35, 0x80); io_out(0x34, 0xFF); }
                }
            }
        }

        #[space(VramAlu)]
        static mut GVRAM: [u8; 64] @ 0xC000;

        #[inline(never)]
        #[requires(bank(HighMainRam | VramAlu))]
        fn poly_touch(i: u8) -> u8 {
            with bank(VramAlu) {
                GVRAM[i as u16] = i;
            }
            i
        }

        #[inline(never)]
        fn f1(i: u8) {
            with bank(VramAlu) {
                GVRAM[i as u16] = 0x11u8;
            }
        }

        #[inline(never)]
        fn f2(i: u8) {
            with bank(VramAlu) {
                GVRAM[i as u16] = 0x22u8;
            }
        }

        #[inline(never)]
        fn f3_di(i: u8) {
            critical {
                with bank(VramAlu) {
                    GVRAM[i as u16] = 0x33u8;
                }
            }
        }

        #[inline(never)]
        fn f4_di(i: u8) {
            critical {
                with bank(VramAlu) {
                    GVRAM[i as u16] = 0x44u8;
                }
            }
        }

        pub fn main() -> u8 {
            f1(0u8);
            f2(1u8);
            f3_di(2u8);
            f4_di(3u8);
            poly_touch(4u8)
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #861");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("compile #861");
    let asm = &out.asm_listing;
    // 1. Both exit and exit_ei helpers are emitted (with folded dyn_bank store `_d0`), and
    //    exit_ei shares exit's body via `call`.
    let exit_ei = asm
        .split("__aun_bank_exit_HighWindow_HighMainRam_ei_d0:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        exit_ei.contains("call __aun_bank_exit_HighWindow_HighMainRam_d0")
            && exit_ei.contains("\n    ei\n"),
        "issue #861: exit_ei helper must share non-ei exit body via call + ei + ret:\n{asm}"
    );
    // 2. The `__aun_dyn_bank_HighWindow` store is folded inside both enter and exit helpers,
    //    NOT repeated at every `f1`/`f2`/`f3_di`/`f4_di` call site.
    let enter_d1 = asm
        .split("__aun_bank_enter_HighWindow_VramAlu_d1:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    let exit_plain = asm
        .split("__aun_bank_exit_HighWindow_HighMainRam_d0:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        asm.contains("__aun_bank_enter_HighWindow_VramAlu_di_d1:")
            && enter_d1.contains("ld (__aun_ram")
            && exit_plain.contains("ld (__aun_ram"),
        "issue #861: bank enter/exit helpers must fold __aun_dyn_bank store inside the helpers:\n{asm}"
    );
    let f1_asm = asm
        .split("\nf1:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        !f1_asm.is_empty() && !f1_asm.contains("__aun_ram"),
        "issue #861: f1 must not emit __aun_dyn_bank store at call site:\n{f1_asm}"
    );
}

#[test]
fn issue865_outlines_neg_hl_sat_dec_hl_and_folds_mem_dec() {
    let src = r#"
        static mut G_V: [i16; 4];
        static mut G_T: [u8; 5];
        static mut G_CNT: u8;

        #[inline(never)]
        fn neg_all() {
            G_V[0u16] = 0i16 -% G_V[0u16];
            G_V[1u16] = 0i16 -% G_V[1u16];
            G_V[2u16] = 0i16 -% G_V[2u16];
            G_V[3u16] = 0i16 -% G_V[3u16];
        }

        #[inline(never)]
        fn dec_timers() {
            G_T[0u16] = G_T[0u16] -| 1u8;
            G_T[1u16] = G_T[1u16] -| 1u8;
            G_T[2u16] = G_T[2u16] -| 1u8;
            G_T[3u16] = G_T[3u16] -| 1u8;
            G_T[4u16] = G_T[4u16] -| 1u8;
        }

        #[inline(never)]
        fn tick_cnt() -> u8 {
            G_CNT = G_CNT -% 1u8;
            if G_CNT == 0u8 { 1u8 } else { 0u8 }
        }

        pub fn main() -> u8 {
            G_V[0u16] = 10i16;
            G_V[1u16] = -20i16;
            G_V[2u16] = 30i16;
            G_V[3u16] = -40i16;
            neg_all();
            G_T[0u16] = 0u8;
            G_T[1u16] = 2u8;
            G_T[2u16] = 1u8;
            G_T[3u16] = 3u8;
            G_T[4u16] = 0u8;
            dec_timers();
            G_CNT = 1u8;
            let z: u8 = tick_cnt();
            if G_V[0u16] == -10i16 && G_V[1u16] == 20i16 && G_T[0u16] == 0u8 && G_T[1u16] == 1u8 && z == 1u8 {
                1u8
            } else {
                0u8
            }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front #865");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #865");
    let asm = &out.asm_listing;
    assert!(
        asm.contains("__aun_out_"),
        "issue #865: expected outlined neg_hl / sat_dec_hl helper under OptGoal::Size:\n{asm}"
    );
    let tick_asm = asm
        .split("\ntick_cnt:")
        .nth(1)
        .unwrap_or("")
        .split("\n\n")
        .next()
        .unwrap_or("");
    assert!(
        tick_asm.contains("dec (hl)"),
        "issue #865: tick_cnt should use `ld hl, nn; dec (hl)` instead of `ld a, (nn); dec a; ld (nn), a`:\n{tick_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #865: Z80 VM execution must return 1");
}

#[test]
fn issue864_non_eq_cmp_mem_rhs_and_page_aligned_index_addr() {
    let src = r#"
        static mut G_LIM: u8;
        static mut G_SUM: u8;
        static mut GVRAM: [u8; 16384] @ 0xC000;

        #[inline(never)]
        fn count_below(n: u8) -> u8 {
            let mut i: u8 = 0u8;
            let mut acc: u8 = 0u8;
            while i < G_LIM {
                acc = acc +% n;
                i = i +% 1u8;
            }
            G_SUM = acc;
            acc
        }

        #[inline(never)]
        fn cmp_below_lim(x: u8) -> u8 { if x < G_LIM { 1u8 } else { 0u8 } }
        #[inline(never)]
        fn write_gvram_any(off: u16, v: u8) { GVRAM[off] = v; }
        pub fn main() -> u8 {
            G_LIM = 4u8;
            let s: u8 = count_below(3u8);
            let lt: u8 = cmp_below_lim(2u8);
            write_gvram_any(0x0042u16, 0xA5u8);
            let rd: u8 = GVRAM[0x0042u16];
            if s == 12u8 && lt == 1u8 && rd == 0xA5u8 { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #864");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("compile #864");
    let fn_asm = |lbl: &str| {
        out.asm_listing
            .split(lbl)
            .nth(1)
            .unwrap_or("")
            .split("\n\n")
            .next()
            .unwrap_or("")
    };
    let (cnt_asm, cmp_asm, wr_asm) = (
        fn_asm("\ncount_below:"),
        fn_asm("\ncmp_below_lim:"),
        fn_asm("\nwrite_gvram_any:"),
    );
    assert!(
        cnt_asm.contains("djnz ") && !cnt_asm.contains("ld d, a"),
        "issue #864:\n{cnt_asm}"
    );
    assert!(
        cmp_asm.contains("cp (hl)") && !cmp_asm.contains("ld d, a"),
        "issue #864:\n{cmp_asm}"
    );
    assert!(!wr_asm.contains("ld de, 0xC000"), "issue #864:\n{wr_asm}");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 50_000);
    assert_eq!(cpu.a, 1, "issue #864: Z80 VM execution must return 1");
}
