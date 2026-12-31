//! Machine and state blocks, their hooks, buffers and dispatch.

use super::*;

#[test]
fn state_buffer_zero_on_enter_and_export_asm_layout_validate() {
    let ok_src = r#"
            target pc88sr : z80 {
                space MainRam @ 0x0100..0xEBFF;
                space HighMainRam @ 0xED00..0xF0FF;
            }
            struct Stage2State {
                boss_hp: u8,
                timer: u16,
            }
            machine Game {
                initial Stage1;
                state Stage1 { x: u8 }
                state Stage2 {
                    #[zero_on_enter]
                    #[export_asm_layout]
                    #[space(HighMainRam)]
                    static mut S2_STATE: Stage2State;

                    #[export_asm_layout("CUSTOM")]
                    #[space(HighMainRam)]
                    static mut S2_AUX: Stage2State;
                }
                transitions {
                    Stage1 -> Stage2;
                    Stage2 -> Stage1;
                }
            }
            fn main() {}
        "#;
    let file = Parser::parse_str(0, ok_src).expect("should parse");
    let prog = Checker::check_and_lower(&file).expect("should lower state_buffers attrs");
    let s2 = prog
        .globals
        .iter()
        .find(|g| g.name == "Game__Stage2__S2_STATE")
        .expect("S2_STATE global");
    assert!(s2.zero_on_enter);
    assert_eq!(s2.export_asm_layout.as_deref(), Some(""));
    assert_eq!(s2.space.as_deref(), Some("HighMainRam"));
    assert_eq!(s2.owner_state, Some((0, 1)));

    let s2_aux = prog
        .globals
        .iter()
        .find(|g| g.name == "Game__Stage2__S2_AUX")
        .expect("S2_AUX global");
    assert!(!s2_aux.zero_on_enter);
    assert_eq!(s2_aux.export_asm_layout.as_deref(), Some("CUSTOM"));

    for bad_src in [
        r#"
                #[zero_on_enter]
                static mut X: u8 = 0u8;
                fn main() {}
            "#,
        r#"
                machine M {
                    initial A;
                    state A {
                        #[zero_on_enter]
                        static X: u8 = 0u8;
                    }
                }
                fn main() {}
            "#,
        r#"
                #[export_asm_layout("1BAD")]
                static mut X: u8 = 0u8;
                fn main() {}
            "#,
    ] {
        let bf = Parser::parse_str(0, bad_src).expect("should parse");
        assert!(
            Checker::check_and_lower(&bf).is_err(),
            "expected validation error for:\n{bad_src}"
        );
    }
}

#[test]
fn multi_space_swap_boundary_lowers_and_validates() {
    let ok_src = r#"
            target pc88 : z80 {
                space MainRam @ 0x0100..0x7FFF;
                space Stage3High @ 0xD600..0xDF7F;
                stack MainStack @ 0x7E00..0x7FFF;
            }
            machine Game {
                initial Boot;
                state Boot;
                #[swap_boundary(MainRam, Stage3High)]
                state Stage3 { hp: u8 }
                transitions {
                    Boot -> Stage3;
                    Stage3 -> Boot;
                }
            }
            fn main() {}
        "#;
    let file = Parser::parse_str(0, ok_src).expect("should parse multi-space swap_boundary");
    let prog = Checker::check_and_lower(&file).expect("should lower multi-space swap_boundary");
    let st = prog.machines[0]
        .states
        .iter()
        .find(|s| s.name == "Stage3")
        .expect("Stage3 state");
    assert!(st.swap_boundary);
    assert_eq!(st.code_space.as_deref(), Some("MainRam"));
    assert_eq!(st.extra_code_spaces, vec!["Stage3High".to_string()]);

    for bad_src in [
        r#"
                target pc88 : z80 {
                    space MainRam @ 0x0100..0x7FFF;
                    stack MainStack @ 0x7E00..0x7FFF;
                }
                machine Game {
                    initial Boot;
                    state Boot;
                    #[swap_boundary(MainRam, UnknownHigh)]
                    state Stage3;
                    transitions { Boot -> Stage3; }
                }
                fn main() {}
            "#,
        r#"
                target pc88 : z80 {
                    space MainRam @ 0x0100..0x7FFF;
                    stack MainStack @ 0x7E00..0x7FFF;
                }
                machine Game {
                    initial Boot;
                    state Boot;
                    #[swap_boundary(MainRam, MainRam)]
                    state Stage3;
                    transitions { Boot -> Stage3; }
                }
                fn main() {}
            "#,
    ] {
        let bf = Parser::parse_str(0, bad_src).expect("should parse");
        assert!(
            Checker::check_and_lower(&bf).is_err(),
            "expected multi-space swap_boundary validation error for:\n{bad_src}"
        );
    }
}

#[test]
fn issue104_child_machine_exit_hooks_synthesize_and_verify() {
    let src = r#"
        static mut LOG: u32;
        machine NoExitChild {
            state Idle;
            state Run { x: u8 };
            initial Idle;
            transitions { Idle -> Run; Run -> Idle; }
        }
        machine WithExitChild {
            state A;
            state B { v: u8 };
            initial A;
            transitions { A -> B; B -> A; }
            on A {
                fn on_enter(&mut self) { LOG = LOG *% 10u32 +% 1u32; }
                fn on_exit(&mut self) { LOG = LOG *% 10u32 +% 2u32; }
            }
            on B { fn on_exit(&mut self) { LOG = LOG *% 10u32 +% (self.v as u32); } }
        }
        struct Wrap {
            child: WithExitChild,
            pair: [WithExitChild; 2],
        }
        machine Parent {
            state Quiet { c: NoExitChild };
            state Busy { w: Wrap };
            initial Quiet;
            transitions { Quiet -> Busy; Busy -> Quiet; }
            on Busy { fn on_exit(&mut self) { LOG = LOG *% 10u32 +% 9u32; } }
        }
        pub fn main() {
            let mut p: Parent = Parent::new();
            p.transit(Busy {
                w: Wrap {
                    child: WithExitChild::new(),
                    pair: [WithExitChild::new(), WithExitChild::new()],
                },
            });
            p.transit(Quiet { c: NoExitChild::new() });
        }
    "#;
    let mut prog = crate::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("unopt ir");
    let parent = prog.machines.iter().find(|m| m.name == "Parent").unwrap();
    assert!(
        parent
            .states
            .iter()
            .find(|s| s.name == "Quiet")
            .unwrap()
            .on_exit
            .is_none(),
        "state holding child without on_exit must not synthesize a spurious on_exit wrapper"
    );
    assert!(
        parent
            .states
            .iter()
            .find(|s| s.name == "Busy")
            .unwrap()
            .on_exit
            .is_some(),
        "state holding child with on_exit must synthesize wrapper"
    );
    aun_ir::opt::optimize_program(&mut prog);
    aun_ir::verify::verify_program(&prog).expect("opt ir");

    let spsc_violation = r#"
        static mut Q: Queue<u8, 4>;
        #[interrupt(VBLANK)]
        fn isr() {
            let _ = Q.push(1u8);
        }
        machine Child {
            state Active;
            initial Active;
            on Active {
                fn on_exit(&mut self) { let _ = Q.push(1u8); }
            }
        }
        machine Parent {
            state Busy { ch: Child };
            state Idle;
            initial Idle;
            transitions { Idle -> Busy; Busy -> Idle; }
        }
        pub fn main() {
            let mut p: Parent = Parent::new();
            p.transit(Busy { ch: Child::new() });
            p.transit(Idle);
        }
    "#;
    let err = crate::compile_str(0, spsc_violation).unwrap_err();
    assert!(
        err.iter()
            .any(|d| d.message.contains("SPSC") || d.message.contains("Queue")),
        "expected SPSC/Queue error across parent->child on_exit, got: {err:?}"
    );
}

#[test]
fn issue188_dispatch_patchable_and_obsolete_smc_diagnostic() {
    let ok = r#"
        #[dispatch(patchable)]
        machine M {
            state A;
            state B;
            transitions { A -> B; }
        }
        pub fn main() {}
    "#;
    let prog = crate::compile_str(0, ok).expect("#[dispatch(patchable)] must succeed");
    assert!(prog.machines[0].smc, "expected MachineDef::smc == true");

    for (bad, needle) in [
        (
            "#[smc] machine M { state A; } pub fn main() {}",
            "unknown or unsupported attribute",
        ),
        ("#[smc] pub fn f() {}", "unknown or unsupported attribute"),
        (
            "#[dispatch] machine M { state A; } pub fn main() {}",
            "expects `patchable`",
        ),
        (
            "#[dispatch(unknown)] machine M { state A; } pub fn main() {}",
            "expects `patchable`",
        ),
    ] {
        let errs = crate::compile_str(0, bad).expect_err(&format!("expected error for: {bad}"));
        assert!(
            errs.iter().any(|d| d.message.contains(needle)),
            "expected `{needle}` in diagnostics for `{bad}`, got: {errs:?}"
        );
    }
}

#[test]
fn issue243_multi_state_or_pattern_and_wildcard_on_blocks() {
    let ok = r#"
        machine BleTransport {
            state Disconnected;
            state Detected;
            state SendHci;
            state SendAcl;
            state PollEvent;
            state PollAcl;

            on PollEvent | PollAcl {
                fn can_stage(&self) -> bool { true }
            }
            on Disconnected | Detected | SendHci | SendAcl {
                fn can_stage(&self) -> bool { false }
            }
            on PollEvent {
                fn tag_val(&self) -> u8 { 10u8 }
            }
            on _ {
                fn tag_val(&self) -> u8 { 1u8 }
            }
        }

        pub fn main() -> u8 {
            let mut m: BleTransport = BleTransport::new();
            let a = if m.can_stage() { 100u8 } else { 0u8 };
            let b = m.tag_val();
            m.transit(PollEvent {});
            let c = if m.can_stage() { 20u8 } else { 0u8 };
            let d = m.tag_val();
            a +% b +% c +% d
        }
    "#;
    let prog = crate::compile_str(0, ok).expect("on StateA | StateB and on _ must compile");
    let mdef = &prog.machines[0];
    assert_eq!(mdef.states.len(), 6);
    for st in &mdef.states {
        assert!(
            st.methods.contains_key("can_stage"),
            "state `{}` missing `can_stage`",
            st.name
        );
        assert!(
            st.methods.contains_key("tag_val"),
            "state `{}` missing `tag_val`",
            st.name
        );
    }
}

#[test]
fn issue244_rejects_specialize_on_state_method() {
    let bad = r#"
        machine M {
            state A;
            on A {
                #[specialize(flag)]
                fn tick(&self, flag: bool) -> u8 {
                    if flag { 1u8 } else { 0u8 }
                }
            }
        }
        pub fn main() -> u8 {
            let m: M = M::new();
            m.tick(true)
        }
    "#;
    let errs = crate::compile_str(0, bad).expect_err("#[specialize] on state method must error");
    assert!(
        errs.iter()
            .any(|d| d.message.contains("cannot use `#[specialize(...)]`")),
        "unexpected diagnostics: {errs:?}"
    );
}

#[test]
fn asm_interp_resolves_state_scoped_statics() {
    let src = r#"
        struct St { a: u8, b: u16 }
        machine App {
            state Title;
            #[swap_boundary]
            state Stage1 {
                static mut S1: St;
                #[naked]
                fn f() clobbers(A) {
                    unsafe {
                        asm!("ld a, ({App::Stage1::S1.b})", "ld a, ({S1.b})", "ret");
                    }
                }
            }
            transitions { Title -> Stage1; Stage1 -> Title; }
            on Stage1 {
                fn step(&mut self) {
                    f();
                    unsafe { asm!("ld a, ({S1.a})"); }
                    S1.a = 1u8;
                }
            }
            on Title { fn step(&mut self) {} }
        }
        static mut G_APP: App = App::Title;
        pub fn main() { loop { G_APP.step(); G_APP.transit(Stage1); } }
    "#;
    let prog = crate::compile_str(0, src).expect("state-scoped asm! interpolation should resolve");
    let naked = prog
        .naked_bodies
        .values()
        .next()
        .expect("expected naked body");
    assert!(
        naked.template.contains("@aun_sym(") && naked.template.contains("+ 1"),
        "expected @aun_sym(... ) + 1 for S1.b in naked template: {}",
        naked.template
    );
}

#[test]
fn issue541_impl_machine_on_blocks_across_modules_and_overlays() {
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF80..0xBFFF;
            on_swap(ops: &const [LoadOp]) => swap(ops);
        }
        fn swap(ops: &const [LoadOp]) { let _n: u16 = ops.len(); }

        // Declared BEFORE `mod game` to prove declaration-order independence.
        mod stage1_phys {
            use super::game::Game;
            impl Game {
                on Play::Stage1 {
                    fn on_enter(&mut self) {
                        self.ticks = 1u8;
                        S1_BUF = 7u8;
                    }
                    fn step(&mut self) -> u8 {
                        self.ticks = self.ticks +% 1u8;
                        S1_BUF +% self.score +% self.stage_id
                    }
                    #[naked]
                    fn fast_add(x: u16 in HL) -> u16 in HL {
                        asm!("inc hl", "ret")
                    }
                }
            }
        }

        // Second `impl` targeting the SAME state merges cleanly without duplicates.
        mod stage1_render {
            impl super::game::Game {
                on Play::Stage1 {
                    fn draw(&mut self) -> u8 {
                        self.ticks +% self.bonus()
                    }
                    fn advance(&mut self) {
                        transit Play::Stage2;
                    }
                }
            }
        }

        mod game {
            #[dispatch(patchable)]
            pub machine Game {
                score: u8,
                state Title;
                state Play {
                    stage_id: u8,
                    #[swap_boundary]
                    state Stage1 {
                        ticks: u8,
                        static mut S1_BUF: u8;
                    }
                    #[swap_boundary]
                    state Stage2;
                    initial Stage1;
                }
                transitions {
                    Title -> Play::Stage1;
                    Play::Stage1 -> Play::Stage2;
                    Play::Stage2 -> Title;
                }
                on Title {
                    fn step(&mut self) -> u8 { self.score }
                    #[naked]
                    fn fast_add(x: u16 in HL) -> u16 in HL {
                        asm!("ret")
                    }
                }
                on Play::Stage2 {
                    fn step(&mut self) -> u8 { self.score +% self.stage_id }
                    fn advance(&mut self) { transit Title; }
                    #[naked]
                    fn fast_add(x: u16 in HL) -> u16 in HL {
                        asm!("dec hl", "ret")
                    }
                }
                initial Title;
            }
        }

        // Shared machine method + wildcard `on _` fallback in another module.
        mod game_ext {
            use super::game::Game;
            impl Game {
                pub fn bonus(&self) -> u8 { 10u8 }
                on _ {
                    fn draw(&mut self) -> u8 { self.score }
                }
                on Title {
                    fn advance(&mut self) { transit Play::Stage1 { stage_id: 1u8, ticks: 0u8 }; }
                }
            }
        }

        static mut G: game::Game = game::Game::Title;
        pub fn main() -> u16 {
            G.advance();
            let a: u8 = G.step();
            let b: u8 = G.draw();
            let c: u16 = G.fast_add(10u16);
            G.advance();
            let d: u8 = G.step();
            (a as u16) +% (b as u16) +% c +% (d as u16)
        }
    "#;
    let prog =
        crate::compile_str(0, src).expect("issue #541 cross-module impl Machine should compile");
    let mdef = prog
        .machines
        .iter()
        .find(|m| m.name == "game__Game")
        .expect("game__Game machine");
    let s1 = mdef
        .states
        .iter()
        .find(|s| s.name == "Play::Stage1")
        .expect("Play::Stage1 state");
    assert!(s1.on_enter.is_some(), "on_enter from external impl");
    assert!(s1.methods.contains_key("step"), "step from stage1_phys");
    assert!(s1.methods.contains_key("draw"), "draw from stage1_render");
    assert!(
        s1.methods.contains_key("advance"),
        "advance from stage1_render"
    );
    let step_fid = s1.methods["step"];
    assert_eq!(
        prog.functions[step_fid as usize].owner_state,
        Some((mdef.id, s1.id)),
        "external impl state method must inherit state owner_state for #[swap_boundary]"
    );
    let draw_fid = s1.methods["draw"];
    assert_eq!(
        prog.functions[draw_fid as usize].owner_state,
        Some((mdef.id, s1.id)),
        "second external impl block must also inherit state owner_state"
    );
    assert!(
        prog.naked_dispatch_externs
            .contains_key(&(mdef.id, "fast_add".to_string())),
        "naked method in external impl must synthesize dispatch extern"
    );
}

#[test]
fn issue541_impl_machine_diagnostics() {
    // 1. Duplicate method on same state across `machine` and `impl Machine`.
    let dup_state_method = r#"
        machine M {
            state A;
            on A { fn step(&mut self) {} }
            initial A;
        }
        impl M {
            on A { fn step(&mut self) {} }
        }
    "#;
    let errs = crate::compile_str(0, dup_state_method).expect_err("duplicate state method");
    assert!(
        errs.iter()
            .any(|d| d.message.contains("duplicate method `step` for state `A`")),
        "unexpected errors: {errs:?}"
    );

    // 2. Duplicate `on_enter` across `impl Machine` blocks.
    let dup_hook = r#"
        machine M { state A; initial A; }
        impl M { on A { fn on_enter(&mut self) {} } }
        impl M { on A { fn on_enter(&mut self) {} } }
    "#;
    let errs = crate::compile_str(0, dup_hook).expect_err("duplicate on_enter");
    assert!(
        errs.iter().any(|d| d
            .message
            .contains("duplicate method `on_enter` for state `A`")),
        "unexpected errors: {errs:?}"
    );

    // 3. `on` block inside `impl Struct` is rejected.
    let on_in_struct = r#"
        struct S { x: u8 }
        impl S {
            on A { fn step(&mut self) {} }
        }
    "#;
    let errs = crate::compile_str(0, on_in_struct).expect_err("on block in impl Struct");
    assert!(
        errs.iter().any(|d| d
            .message
            .contains("only allowed in `impl` blocks for a `machine`")),
        "unexpected errors: {errs:?}"
    );

    // 4. Forbidden static `transit` inside external `impl Machine { on <State> { ... } }`.
    let bad_transit = r#"
        machine M {
            state A;
            state B;
            transitions { A -> A; B -> A; }
            initial A;
        }
        impl M {
            on A { fn step(&mut self) { transit B; } }
        }
    "#;
    let errs = crate::compile_str(0, bad_transit).expect_err("forbidden transit in external impl");
    assert!(
        errs.iter().any(|d| d.message.contains("transition")),
        "unexpected errors: {errs:?}"
    );

    // 5. Retired `#[overlay(...)]` attribute inside `on <State>` is rejected.
    let bad_overlay = r#"
        machine M {
            #[swap_boundary] state A;
            #[swap_boundary] state B;
            transitions { A -> B; B -> A; }
            initial A;
        }
        impl M {
            on A {
                #[overlay(M::B)]
                fn step(&mut self) {}
            }
        }
    "#;
    let errs = crate::compile_str(0, bad_overlay).expect_err("retired overlay attr");
    assert!(
        errs.iter().any(|d| d
            .message
            .contains("unknown or unsupported attribute `#[overlay]`")),
        "unexpected errors: {errs:?}"
    );
}

#[test]
fn issue542_asm_machine_method_dispatch_interp_and_diagnostics() {
    // 1. Valid: `#[dispatch(patchable)]` with `#[naked]` and 0-arg void state methods,
    // including cross-module imported and qualified `{Machine::method}` interpolations.
    let ok_src = r#"
        mod game {
            #[dispatch(patchable)]
            pub machine Game {
                state A;
                state B;
                transitions { A -> B; B -> A; }
                on A {
                    #[naked] fn step(x: u16 in HL) -> u16 in HL { asm!("inc hl", "ret") }
                    fn render() {}
                }
                on B {
                    #[naked] fn step(x: u16 in HL) -> u16 in HL { asm!("dec hl", "ret") }
                    fn render() {}
                }
                initial A;
            }
        }
        mod caller_mod {
            use super::game::Game;
            #[naked]
            pub fn call_step() -> u16 in HL {
                asm!("ld hl, 3", "call {Game::step}", "ret")
            }
            pub fn call_render() {
                unsafe {
                    asm!("call {super::game::Game::render}", clobbers(AF, BC, DE, HL));
                }
            }
        }
        static mut G: game::Game = game::Game::A;
        pub fn main() -> u16 {
            caller_mod::call_render();
            let a: u16 = caller_mod::call_step();
            G.transit(B);
            a +% caller_mod::call_step()
        }
    "#;
    let prog = crate::compile_str(0, ok_src)
        .expect("issue #542 cross-module {Machine::method} should compile");
    let caller_body = prog
        .naked_bodies
        .values()
        .find(|b| b.template.contains("ld hl, 3"))
        .expect("call_step naked body");
    assert!(
        caller_body
            .template
            .contains("call @aun_sym(game__Game_disp_step)"),
        "expected @aun_sym(game__Game_disp_step), got: {}",
        caller_body.template
    );
    let render_fn = prog
        .functions
        .iter()
        .find(|f| f.name == "caller_mod__call_render")
        .expect("call_render fn");
    let has_render_disp = render_fn.blocks.iter().any(|bb| {
        bb.insts.iter().any(|inst| {
            matches!(
                inst,
                IrInst::InlineAsm(asm)
                    if asm.template.contains("call @aun_sym(game__Game_disp_render)")
            )
        })
    });
    assert!(
        has_render_disp,
        "expected @aun_sym(game__Game_disp_render) in inline asm"
    );

    // 2. Reject non-patchable machine.
    let non_patchable = r#"
        machine M {
            state A;
            on A { fn render() {} }
            initial A;
        }
        pub fn f() { unsafe { asm!("call {M::render}"); } }
    "#;
    let errs = crate::compile_str(0, non_patchable).expect_err("non-patchable machine");
    assert!(
        errs.iter()
            .any(|d| d.message.contains("requires `#[dispatch(patchable)]`")),
        "unexpected errors: {errs:?}"
    );
    assert!(
        !errs
            .iter()
            .any(|d| d.message.contains("unresolved `asm!` interpolation")),
        "should not emit redundant unresolved error: {errs:?}"
    );

    // 3. Reject fluid-ABI regular state method (takes `&mut self` or args/return).
    let fluid_abi = r#"
        #[dispatch(patchable)]
        machine M {
            v: u8,
            state A;
            on A { fn tick(&mut self) { self.v = 1u8; } }
            initial A;
        }
        pub fn f() { unsafe { asm!("call {M::tick}"); } }
    "#;
    let errs = crate::compile_str(0, fluid_abi).expect_err("fluid ABI method in asm!");
    assert!(
        errs.iter()
            .any(|d| d.message.contains("cannot be called directly from `asm!`")),
        "unexpected errors: {errs:?}"
    );

    // 4. Reject unknown method on machine.
    let unknown = r#"
        #[dispatch(patchable)]
        machine M {
            state A;
            on A { fn render() {} }
            initial A;
        }
        pub fn f() { unsafe { asm!("call {M::missing}"); } }
    "#;
    let errs = crate::compile_str(0, unknown).expect_err("unknown machine method in asm!");
    assert!(
        errs.iter().any(|d| d
            .message
            .contains("unresolved `asm!` interpolation `{M::missing}`")),
        "unexpected errors: {errs:?}"
    );
}
