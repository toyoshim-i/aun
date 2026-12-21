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
