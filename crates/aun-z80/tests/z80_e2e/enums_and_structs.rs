//! Enum matches, struct and array literals, aggregate stores.

use super::*;

#[test]
fn z80_e2e_issue149_4th_arg_enum_match_and_select() {
    // #149:
    // 1. 4th u8 arg of a function with `ix_static_elem` is passed in `B` instead of RAM at every call site.
    // 2. Exhaustive match on a private struct-field enum proves domain and drops `__aun_panic`.
    // 3. Redundant `or a; jr z` after `or a; ret z; ld c, a` is eliminated.
    // 4. Constant select diamond folds to `ld r, k2; jr <cc>, L2; ld r, k1`.
    let src = r#"
        struct Row { hud: [u8; 8], attr: [u8; 6] }
        static mut ROWS: [Row; 4] @ 0xD100u16;
        static mut LINE: [u8; 8] = [1u8; 8];

        #[inline(never)]
        fn flush(row: u8, a_main: u8, split: u8, a_split: u8) {
            let r: &mut Row = &mut ROWS[row];
            r.hud = LINE;
            r.attr[1u8] = a_main;
            r.attr[2u8] = split;
            r.attr[3u8] = a_split;
        }

        pub fn draw() -> u8 {
            flush(0u8, 0xE8u8, 40u8, 0xC8u8);
            flush(1u8, 0xA8u8, 41u8, 0x68u8);
            flush(2u8, 0x48u8, 42u8, 0xE8u8);
            ROWS[0u8].attr[3u8] +% ROWS[1u8].attr[3u8] +% ROWS[2u8].attr[3u8]
        }

        enum Step : u8 { Idle, Clear, Line1, Line2 }
        struct Hud { pad: u8, step: Step, evt: u8, acc: u8 }
        static mut H: Hud = Hud { pad: 0u8, step: Step::Idle, evt: 0u8, acc: 0u8 };

        #[inline(never)]
        fn draw_line(col: u8, y: u8) {
            H.acc = H.acc +% col +% y;
        }

        fn step() {
            let idx: u8 = H.evt;
            match H.step {
                Step::Idle => {}
                Step::Clear => { H.acc = H.acc +% 1u8; H.step = Step::Line1; }
                Step::Line1 => {
                    let c: u8 = if idx == 3u8 { 2u8 } else { 7u8 };
                    draw_line(c, idx);
                    H.step = Step::Line2;
                }
                Step::Line2 => { draw_line(7u8, idx); H.step = Step::Idle; }
            }
        }

        pub fn tick(e: u8) -> u8 {
            H.acc = 0u8;
            H.evt = e;
            H.step = Step::Clear;
            while H.step != Step::Idle { step(); }
            H.acc
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    // 1. draw passes 4th arg in B (`ld b, 0xC8` / `ld b, 0x68` / `ld b, 0xE8`)
    let draw_body = out
        .asm_listing
        .split("draw:\n")
        .nth(1)
        .expect("draw")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        (draw_body.contains("ld b, 0xC8") || draw_body.contains("ld bc, 0xC828"))
            && (draw_body.contains("ld b, 0x68") || draw_body.contains("ld bc, 0x6829")),
        "expected 4th arg passed in B (or combined BC) in draw:\n{draw_body}"
    );

    // 2. tick drops __aun_panic on exhaustive private struct-field enum match
    let tick_body = out
        .asm_listing
        .split("tick:\n")
        .nth(1)
        .expect("tick")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !tick_body.contains("__aun_panic"),
        "exhaustive match on private struct-field enum must not keep __aun_panic:\n{tick_body}"
    );

    // Runtime verification
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["draw"], 0, 100_000);
    assert_eq!(cpu.a, 0xC8u8.wrapping_add(0x68).wrapping_add(0xE8));

    // tick(3): Clear(+1) -> Line1(c=2, +2+3) -> Line2(+7+3) = 16
    cpu.a = 3;
    cpu.call(&mut hal, out.symbols["tick"], 0, 100_000);
    assert_eq!(cpu.a, 16);
    // tick(1): Clear(+1) -> Line1(c=7, +7+1) -> Line2(+7+1) = 17
    cpu.a = 1;
    cpu.call(&mut hal, out.symbols["tick"], 0, 100_000);
    assert_eq!(cpu.a, 17);
}

#[test]
fn z80_e2e_phase3_struct_defaults_update_and_compact_reset() {
    // Phase 3-4 / #131:
    // 1. Resetting a large mostly-zero struct (`STATE = BigState { hp: 10u8, .. };`)
    //    lowers to a single compact `ldir` zero-fill + non-zero patch stores.
    // 2. Struct update syntax (`p = Pair { a: p.b, b: p.a, ..p }`) evaluates scalar
    //    overrides before overwriting `p`.
    // 3. `#[zero_on_enter]` state buffers apply non-zero declared struct field defaults.
    let src = r#"
        enum Mode: u8 { Normal = 3, Hard = 7 }

        struct BigState {
            mode: Mode,
            hp: u8 = 5u8,
            buf: [u8; 40],
        }

        struct Pair { a: u8 = 10u8, b: u8 = 20u8, c: u8 = 30u8 }

        static mut STATE: BigState;
        static mut PAIR: Pair;

        #[inline(never)]
        pub fn reset_state() {
            STATE = BigState { hp: 12u8, .. };
        }

        #[inline(never)]
        pub fn swap_pair() -> u8 {
            PAIR = Pair { a: PAIR.b, b: PAIR.a, ..PAIR };
            PAIR.a +% PAIR.c
        }

        machine M {
            state A {};
            state B {
                #[zero_on_enter]
                static mut S: BigState;
            };
            initial A;
            transitions { A -> B; B -> A; }
            on A { fn enter_b(&mut self) { transit B; } }
            on B {
                fn read_and_dirty(&mut self) -> u8 {
                    let sum: u8 = (S.mode as u8) +% S.hp +% S.buf[39u8];
                    S.hp = 99u8;
                    S.buf[39u8] = 77u8;
                    sum
                }
                fn leave_b(&mut self) { transit A; }
            }
        }

        static mut G_M: M;

        pub fn run_machine() -> u8 {
            G_M = M::new();
            G_M.enter_b();
            let r1: u8 = G_M.read_and_dirty();
            G_M.leave_b();
            G_M.enter_b();
            let r2: u8 = G_M.read_and_dirty();
            r1 +% r2
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let reset_body = out
        .asm_listing
        .split("reset_state:\n")
        .nth(1)
        .expect("reset_state")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        reset_body.contains("ldir"),
        "reset_state should lower mostly-zero BigState reset to compact `ldir`:\n{reset_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }

    // Dirty STATE, then reset_state()
    let st_addr = out.symbols["STATE"] as usize;
    for i in 0..42 {
        cpu.ram[st_addr + i] = 0xAA;
    }
    cpu.call(&mut hal, out.symbols["reset_state"], 0, 50_000);
    assert_eq!(cpu.ram[st_addr], 3); // Mode::Normal default
    assert_eq!(cpu.ram[st_addr + 1], 12); // explicit hp override
    assert_eq!(cpu.ram[st_addr + 2], 0);
    assert_eq!(cpu.ram[st_addr + 41], 0);

    // swap_pair: initial PAIR = {10, 20, 30} -> after swap {20, 10, 30}, returns 20 + 30 = 50
    cpu.call(&mut hal, out.symbols["swap_pair"], 0, 50_000);
    assert_eq!(cpu.a, 50);
    let pair_addr = out.symbols["PAIR"] as usize;
    assert_eq!(cpu.ram[pair_addr], 20);
    assert_eq!(cpu.ram[pair_addr + 1], 10);
    assert_eq!(cpu.ram[pair_addr + 2], 30);

    // run_machine: enter B twice -> both times S.mode(3) + S.hp(5) + S.buf[39](0) = 8 -> 16
    cpu.call(&mut hal, out.symbols["run_machine"], 0, 100_000);
    assert_eq!(cpu.a, 16);
}

#[test]
fn z80_e2e_issue164_unaliased_struct_lit_stores_fields_directly() {
    let src = r#"
        struct Span { trk: u8, sec: u8, nsec: u8 }
        struct Op { trk: u8, sec: u8, nsec: u8, dst: u16 }

        const SPANS: [Span; 2] = [
            Span { trk: 1u8, sec: 2u8, nsec: 3u8 },
            Span { trk: 4u8, sec: 5u8, nsec: 6u8 },
        ];

        extern "asm" {
            fn _load(op: u16 in HL) clobbers(A, B, C, D, E, H, L, F);
        }

        #[inline(never)]
        fn load(sp: &Span, dst: u16) {
            let op: Op = Op { trk: sp.trk, sec: sp.sec, nsec: sp.nsec, dst: dst };
            _load(addr_of(op));
        }

        pub fn main() {
            load(&SPANS[0], 0xC000u16);
            load(&SPANS[1], 0xD000u16);
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let (sdas, ram_bytes, _) =
        aun_z80::compile_z80_sdasz80("issue164", &prog, CompileOptions::release())
            .expect("sdasz80");
    // Unaliased fresh local `op` (5 B) must not allocate extra RAM staging temporaries.
    assert!(
        ram_bytes <= 7,
        "expected RAM <= 7 B without staging temporaries, got {ram_bytes} B:\n{sdas}"
    );
    // Count loads from `__aun_ram` inside `load:`: there should be none (only stores into `op`).
    let load_body = sdas.split("load:\n").nth(1).unwrap_or("");
    let load_fn = load_body.split("\n\n").next().unwrap_or(load_body);
    assert!(
        !load_fn.contains("ld a, (__aun_ram"),
        "fresh struct literal should not reload staged temporaries from __aun_ram:\n{load_fn}"
    );
}

#[test]
fn z80_e2e_issue173_struct_lit_keeps_self_field_and_zeroes_only_tail() {
    let src = r#"
        struct Relics {
            counts: [u8; 10],
            hits: u8,
            cd: u8,
            warp: u8,
            icd: u16,
            bx: u8,
            by: u16,
            chakra: [u8; 3],
            parry: [u8; 2],
            draft: u8,
            last: u8,
            active: u8,
            deck: u8,
            pend: u8,
        }
        static mut R: Relics;

        #[inline(never)]
        fn reset_keep_counts() {
            R = Relics { counts: R.counts, .. };
            R.active = 0xFFu8;
        }

        pub fn main() -> u16 {
            R.counts = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8];
            R.hits = 5u8;
            R.last = 9u8;
            R.pend = 4u8;
            reset_keep_counts();
            if R.counts[0] != 1u8 || R.counts[5] != 6u8 || R.counts[9] != 10u8 {
                return 0xFF01u16;
            }
            if R.hits != 0u8 || R.last != 0u8 || R.pend != 0u8 || R.active != 0xFFu8 {
                return 0xFF02u16;
            }
            0x0073u16
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80");

    // `reset_keep_counts` must zero only the 18-byte tail (R + 10..R + 28, bc = 17), not all 28 bytes (bc = 27).
    let fn_body = out
        .asm_listing
        .split("reset_keep_counts:\n")
        .nth(1)
        .unwrap_or("");
    let fn_body = fn_body.split("\n\n").next().unwrap_or(fn_body);
    assert!(
        !fn_body.contains("0x001B") && !fn_body.contains("27"),
        "reset_keep_counts must not zero all 28 bytes:\n{fn_body}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #173");
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x0073,
        "Z80 mismatch on #173:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue165_exhaustive_machine_match_elides_invalid_enum_panic() {
    let src = r#"
        machine Game {
            state Boot {
                x: u8,
            }
            state Play {
                state System {}
                state Stage1 { s: u8 }
                state Stage2 { s: u8 }
                initial System;
            }
            initial Boot;
            transitions {
                Boot -> Play::System;
                Play::Stage1 -> Play::System;
                Play::Stage2 -> Play::System;
            }
        }
        static mut G: Game;

        #[inline(never)]
        fn go_system() {
            match G {
                Boot(s) => s.transit(Play::System {}),
                Play::System(_) => {}
                Play::Stage1(s) => s.transit(Play::System {}),
                Play::Stage2(s) => s.transit(Play::System {}),
            }
        }

        pub fn main() -> u16 {
            G = Game::new();
            go_system();
            if is_state!(G, Game::Play::System) { 0x0065u16 } else { 0u16 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80");

    assert!(
        !out.asm_listing.contains("__aun_panic"),
        "exhaustive machine match in release build must not emit __aun_panic:\n{}",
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #165");
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x0065,
        "Z80 mismatch on #165:\n{}",
        out.asm_listing
    );
}

#[test]
fn issue703_exhaustive_enum_match_in_private_struct_array_drops_panic() {
    // Tests both `#[bits]` enum field with multiple unrelated booleans AND non-inlined
    // `&mut Ch` helper + zero MemSet reset, matching mdxnt's `step_ssg_env`.
    let src = r#"
enum Phase: u8 { Off = 0u8, Atk = 1u8, Dec = 2u8, Sus = 3u8, Rel = 4u8 }
#[bits]
struct Flags {
    active: bool,
    key_on: bool,
    tie: bool,
    dirty: bool,
    phase: Phase,
}
struct Ch {
    flags: Flags,
    lvl: u8,
    a: u16,
    b: u16,
    c: u16,
    d: u16,
}
static mut CH: [Ch; 2];

#[inline(never)]
fn step(c: &mut Ch) {
    let ph: Phase = c.flags.phase;
    if ph == Phase::Off { return; }
    match ph {
        Phase::Off => { return; }
        Phase::Atk => { c.lvl = c.lvl +% 3u8; c.flags.phase = Phase::Dec; }
        Phase::Dec => { c.lvl = c.lvl -% 1u8; c.flags.phase = Phase::Sus; }
        Phase::Sus => { c.lvl = c.lvl -% 2u8; c.flags.phase = Phase::Rel; }
        Phase::Rel => { c.lvl = 0u8; c.flags.phase = Phase::Off; }
    }
}

pub fn trigger(idx: u8) {
    if idx < 2u8 {
        CH[idx].flags.active = true;
        CH[idx].flags.key_on = true;
        CH[idx].flags.tie = false;
        CH[idx].flags.dirty = true;
        CH[idx].flags.phase = Phase::Atk;
    }
}

pub fn main() {
    trigger(0u8);
    for i in 0u8..2u8 {
        step(&mut CH[i]);
    }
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
    assert!(
        !out.asm_listing.contains("__aun_panic"),
        "issue #703: exhaustive enum match on proven private struct-array bits field must not emit __aun_panic:\n{}",
        out.asm_listing
    );
    assert!(
        out.max_stack_bytes.is_some(),
        "issue #703: static stack analysis must succeed without __aun_panic: {:?}",
        out.stack_analysis.unknowns
    );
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
fn z80_e2e_issue77_match_dispatch_values_and_narrowed_transitions() {
    let src = r#"
        enum Scene: u8 { A = 0, B = 1, C = 2, D = 3, E = 4 }
        volatile static mut SC: Scene;
        static mut COUNT: u8;
        struct Pair { a: u8, b: u16 }
        #[strict_transitions]
        machine Actor {
            state Idle { x: u8 }; state Active { y: u8 };
            transitions { Idle -> Active; Active -> Idle; }
        }
        fn next() -> Scene { COUNT = COUNT +% 1u8; SC }
        fn step(a: &mut Actor) {
            match a {
                Idle(s) => transit Active { y: s.x +% 1u8 },
                Active(s) => s.transit(Idle { x: s.y +% 1u8 }),
            }
        }
        pub fn main() -> u16 {
            COUNT = 0u8;
            let score: u16 = match next() {
                Scene::A => 10u16, Scene::B => 20u16, Scene::C => 30u16,
                Scene::D => 40u16, Scene::E => 50u16,
            };
            let mut a = Actor::new();
            step(&mut a);
            let y: u16 = match a { Active(s) => s.y as u16, _ => 0u16 };
            step(&mut a);
            let x: u16 = match a { Idle(s) => s.x as u16, _ => 0u16 };
            let p: Pair = match true {
                true => Pair { a: 7u8, b: 258u16 },
                false => Pair { a: 0u8, b: 0u16 },
            };
            score +% x +% y +% (COUNT as u16) +% (p.a as u16) +% p.b
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts).expect("z80");
        for sc in [0u8, 1, 2, 3, 4, 255] {
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            cpu.write8(addr("SC"), sc);
            if sc != 255 {
                cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
                assert_eq!(cpu.hl(), 279 + u16::from(sc) * 10, "scene {sc}");
            } else {
                cpu.sp = 0xF000;
                cpu.write8(0xFFFF, 0x76);
                cpu.push16(0xFFFF);
                cpu.pc = out.symbols["main"];
                while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                    assert!(cpu.steps < 100_000);
                    cpu.step(&mut hal);
                }
                assert!(!cpu.halted, "invalid discriminant must trap");
                assert_eq!(cpu.a, aun_ir::PanicCode::InvalidEnum as u8);
            }
            assert_eq!(cpu.read8(addr("COUNT")), 1, "scrutinee evaluated once");
        }
    }
}

#[test]
fn z80_e2e_issue144_repeat_literal_inline_always_and_const_field_index() {
    // #144:
    // 1. `V.line = [b' '; 44]` fills `V.line` in place (single ldir, no 44-byte temp).
    // 2. `#[inline(always)]` is honored even inside a large caller.
    // 3. `TVRAM[row].attr[0u8] = 36u8` folds the constant index into the `+0x50` field offset.
    let mut big_body = String::new();
    for k in 0..45u16 {
        big_body.push_str(&format!(
            "acc = acc +% (if outside(v +% {k}u16, &WIN) {{ 1u16 }} else {{ 2u16 }});\n"
        ));
    }
    let src = format!(
        r#"
        struct View {{ line: [u8; 44], x: u8 }}
        static mut V: View;

        struct TimerWin {{ lo: u16, hi: u16 }}
        const WIN: TimerWin = TimerWin {{ lo: 10u16, hi: 20u16 }};

        struct TvRow {{ left: [u8; 36], hud: [u8; 44], attr: [u8; 40] }}
        static mut TVRAM: [TvRow; 4] @ 0xD000u16;

        pub fn blank_rep() -> u8 {{
            V.line = [b' '; 44];
            V.line[0u8] +% V.line[43u8]
        }}

        #[inline(always)]
        fn outside(v: u16, w: &TimerWin) -> bool {{
            v < w.lo || v > w.hi
        }}

        pub fn big_caller(v: u16) -> u16 {{
            let mut acc: u16 = 0u16;
            {big_body}
            acc
        }}

        pub fn flush_attr(row: u8) -> u8 {{
            TVRAM[row].attr[0u8] = 36u8;
            TVRAM[row].attr[0u8]
        }}
    "#
    );
    let prog = aun_front::compile_str(0, &src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    // 1. blank_rep: only 1 ldir (in-place fill), no 44-byte temp copy
    let blank_body = out
        .asm_listing
        .split("blank_rep:\n")
        .nth(1)
        .expect("blank_rep")
        .split("\n\n")
        .next()
        .unwrap();
    assert_eq!(
        blank_body.matches("ldir").count(),
        1,
        "blank_rep should fill V.line in place with 1 ldir:\n{blank_body}"
    );

    // 2. big_caller: `outside` is inlined everywhere (no `call outside`)
    let big_body_asm = out
        .asm_listing
        .split("big_caller:\n")
        .nth(1)
        .expect("big_caller")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !big_body_asm.contains("call outside"),
        "#[inline(always)] must be honored in large callers:\n{big_body_asm}"
    );

    // 3. flush_attr: constant attr[0] folds into +0x50 with no runtime zero-index add
    let flush_body = out
        .asm_listing
        .split("flush_attr:\n")
        .nth(1)
        .expect("flush_attr")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !flush_body.contains("ld h, 0x00\n    add hl, de"),
        "TVRAM[row].attr[0] should fold constant index into field offset:\n{flush_body}"
    );

    // Runtime verification
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["blank_rep"], 0, 50_000);
    assert_eq!(cpu.a, b' '.wrapping_add(b' '));
    cpu.a = 2;
    cpu.call(&mut hal, out.symbols["flush_attr"], 0, 50_000);
    assert_eq!(cpu.a, 36);
    assert_eq!(cpu.ram[0xD000 + 2 * 120 + 80], 36);
}

#[test]
fn z80_e2e_issue563_const_struct_array_field_folding() {
    let src = r#"
        struct TargetDef {
            x: i16,
            y: i16,
            flags: u8,
        }

        const S3_TIDX_HAND_L: u8 = 2u8;
        const S3_TARGETS: [TargetDef; 4] = [
            TargetDef { x: 10i16, y: 20i16, flags: 1u8 },
            TargetDef { x: -30i16, y: 40i16, flags: 2u8 },
            TargetDef { x: 0x1234i16, y: -0x0123i16, flags: 7u8 },
            TargetDef { x: 50i16, y: 60i16, flags: 4u8 },
        ];

        static mut OUT_X: i16 = 0;
        static mut OUT_Y: i16 = 0;

        #[inline(never)]
        fn apply_pull(x: i16, y: i16) {
            OUT_X = x;
            OUT_Y = y;
        }

        #[inline(never)]
        pub fn apply_field_forces() -> u8 {
            apply_pull(S3_TARGETS[S3_TIDX_HAND_L].x, S3_TARGETS[S3_TIDX_HAND_L].y);
            S3_TARGETS[S3_TIDX_HAND_L].flags
        }

        pub fn main() -> u8 {
            let f: u8 = apply_field_forces();
            if f != 7u8 { return 1; }
            if OUT_X != 0x1234i16 { return 2; }
            if OUT_Y != -0x0123i16 { return 3; }
            0
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #563");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #563");

    let fn_asm: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "apply_field_forces:")
        .skip(1)
        .take_while(|l| {
            let t = l.trim();
            !t.ends_with(':') || t.starts_with("apply_field_forces_")
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !fn_asm.contains("S3_TARGETS"),
        "issue #563: expected S3_TARGETS[const].field to constant-fold without ROM loads:\n{fn_asm}"
    );
    assert!(
        fn_asm.contains("0x1234"),
        "issue #563: expected immediate 0x1234 in apply_field_forces:\n{fn_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
    assert_eq!(cpu.a, 0, "issue #563 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn issue818_coalesce_single_use_spills_into_struct_literal_slots() {
    let src = r#"
pub struct Op {
    col: u8,
    y: u8,
    clr: u8,
    mode: u8,
    save_ptr: u16,
    body_ptr: u16,
    core_ptr: u16,
}

static mut LAST_OP: [u8; 10] = [0u8; 10];

#[inline(never)]
pub fn capture_op(op: &Op) {
    LAST_OP[0] = op.col;
    LAST_OP[1] = op.y;
    LAST_OP[2] = op.clr;
    LAST_OP[3] = op.mode;
    LAST_OP[4] = op.save_ptr as u8;
    LAST_OP[5] = (op.save_ptr >> 8u16) as u8;
    LAST_OP[6] = op.body_ptr as u8;
    LAST_OP[7] = (op.body_ptr >> 8u16) as u8;
    LAST_OP[8] = op.core_ptr as u8;
    LAST_OP[9] = (op.core_ptr >> 8u16) as u8;
}

static mut G_SAVE: u16 = 0xD000u16;
const TBL_A: [u8; 80] = [0u8; 80];
const TBL_B: [u8; 80] = [0u8; 80];
const TBL_C: [u8; 80] = [0u8; 80];

#[inline(never)]
pub fn build_and_draw(x_px: u8, y_px: u8, clr: u8, use_alt: bool) {
    let sx: u16 = (x_px as u16) +% 13u16;
    let col: u8 = (sx >> 3u16) as u8;
    let bit: u8 = (sx as u8) & 7u8;
    let save_ptr: u16 = G_SAVE;
    G_SAVE = save_ptr +% 10u16;
    let off: u16 = (bit as u16) *% 10u16;
    let body_ptr: u16 = (if use_alt { addr_of(TBL_B) } else { addr_of(TBL_A) }) +% off;
    let core_ptr: u16 = (if use_alt { addr_of(TBL_C) } else { addr_of(TBL_B) }) +% off;
    let op: Op = Op {
        col: col,
        y: y_px,
        clr: clr,
        mode: 1u8,
        save_ptr: save_ptr,
        body_ptr: body_ptr,
        core_ptr: core_ptr,
    };
    capture_op(&op);
}

pub fn main() {
    build_and_draw(20u8, 42u8, 0x05u8, true);
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #818");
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
    .expect("z80 #818");
    let fn_asm = out
        .asm_listing
        .split("\nbuild_and_draw:\n")
        .nth(1)
        .unwrap()
        .split("\nmain:\n")
        .next()
        .unwrap();
    // Single-use spilled locals (col, y_px, clr, save_ptr) must be written directly into `op`'s
    // struct-literal slots without RAM-to-RAM spill copies in `build_and_draw_bb6`.
    let bb6_asm = fn_asm
        .split("build_and_draw_bb6:\n")
        .nth(1)
        .unwrap_or(fn_asm);
    let ram_copy_pairs = bb6_asm
        .lines()
        .collect::<Vec<_>>()
        .windows(2)
        .filter(|w| {
            let l0 = w[0].trim();
            let l1 = w[1].trim();
            (l0.starts_with("ld hl, (__aun_ram")
                && l1.starts_with("ld (__aun_ram")
                && l1.ends_with(", hl"))
                || (l0.starts_with("ld a, (__aun_ram")
                    && (l1.starts_with("ld (__aun_ram") || l1.starts_with("ld hl, __aun_ram")))
        })
        .count();
    assert_eq!(
        ram_copy_pairs, 0,
        "issue #818: expected 0 RAM-to-RAM spill->struct copies in build_and_draw_bb6, got {ram_copy_pairs}:\n{fn_asm}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 500_000);
    let last_op = out.symbols["LAST_OP"] as usize;
    // x_px=20 -> sx=33 -> col=4, bit=1 -> off=10; y=42, clr=5, mode=1, save_ptr=0xD000
    assert_eq!(cpu.ram[last_op], 4);
    assert_eq!(cpu.ram[last_op + 1], 42);
    assert_eq!(cpu.ram[last_op + 2], 5);
    assert_eq!(cpu.ram[last_op + 3], 1);
    assert_eq!(
        u16::from_le_bytes([cpu.ram[last_op + 4], cpu.ram[last_op + 5]]),
        0xD000
    );
    let tbl_b = out.symbols["TBL_B"];
    let tbl_c = out.symbols["TBL_C"];
    assert_eq!(
        u16::from_le_bytes([cpu.ram[last_op + 6], cpu.ram[last_op + 7]]),
        tbl_b.wrapping_add(10)
    );
    assert_eq!(
        u16::from_le_bytes([cpu.ram[last_op + 8], cpu.ram[last_op + 9]]),
        tbl_c.wrapping_add(10)
    );
}

#[test]
fn issue942_write_only_contiguous_struct_stores_walk_hl_without_ix() {
    let src = r#"
struct VfxLine {
    x0: u8,
    y0: u8,
    x1: u8,
    y1: u8,
    color: u8,
}

static mut S_VFX_CNT: u8 = 0u8;
static mut S_VFX_BUF: [VfxLine; 16] = [
    VfxLine { x0: 0u8, y0: 0u8, x1: 0u8, y1: 0u8, color: 0u8 }; 16
];

#[inline(never)]
fn push_xor_line(x0: u8, y0: u8, x1: u8, y1: u8, color: u8) {
    let cnt: u8 = S_VFX_CNT;
    if cnt < 16u8 {
        S_VFX_CNT = cnt +% 1u8;
        let v: &mut VfxLine = &mut S_VFX_BUF[cnt as u16];
        v.x0 = x0;
        v.y0 = y0;
        v.x1 = x1;
        v.y1 = y1;
        v.color = color;
    }
}

pub fn main() -> u8 {
    push_xor_line(11u8, 22u8, 33u8, 44u8, 55u8);
    push_xor_line(1u8, 2u8, 3u8, 4u8, 5u8);
    let a: &VfxLine = &S_VFX_BUF[0u16];
    let b: &VfxLine = &S_VFX_BUF[1u16];
    a.x0 +% a.y0 +% a.x1 +% a.y1 +% a.color +% b.x0 +% b.color
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #942");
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
    .expect("z80 #942");

    let push_asm = out
        .asm_listing
        .split("\npush_xor_line:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !push_asm.contains("push ix") && !push_asm.contains("ld (ix"),
        "issue #942: write-only contiguous struct push must not allocate an IX frame:\n{push_asm}"
    );
    assert!(
        push_asm.contains("ld (hl),") && push_asm.contains("inc hl"),
        "issue #942: expected sequential HL walk (ld (hl), r; inc hl):\n{push_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["__aun_start"], 0, 100_000);
    // 11+22+33+44+55 + 1+5 = 171
    assert_eq!(cpu.a, 171u8);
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
