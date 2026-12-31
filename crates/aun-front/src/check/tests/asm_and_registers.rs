//! Assembly functions, operands, register ABIs and shadow registers.

use super::*;

#[test]
fn extern_asm_wcet_and_max_iters_contracts_lower_and_validate() {
    let ok_src = r#"
            extern "asm" {
                #[wcet(1200T)]
                #[stack(24)]
                fn _s2_volt_pick_target(a: u8 in a) -> u8 in a;

                #[max_iters(16)]
                #[stack(16B)]
                fn _fast_loop(n: u8 in b);

                #[max_iters(_psp_loop = 8)]
                #[max_iters(_psp_inner = 4)]
                fn _physics_spawn_particles(n: u8 in a);
            }

            pub fn main() -> u8 {
                _fast_loop(3u8);
                _physics_spawn_particles(2u8);
                _s2_volt_pick_target(1u8)
            }
        "#;
    let file = Parser::parse_str(0, ok_src).expect("should parse");
    let prog = Checker::check_and_lower(&file).expect("should lower extern WCET contracts");
    assert_eq!(prog.externs[0].wcet_tstates, Some(1200));
    assert_eq!(prog.externs[0].stack_bytes, Some(24));
    assert_eq!(prog.externs[1].max_iters, Some(16));
    assert_eq!(prog.externs[1].stack_bytes, Some(16));
    assert_eq!(prog.externs[2].loop_bounds.get("_psp_loop"), Some(&8));
    assert_eq!(prog.externs[2].loop_bounds.get("_psp_inner"), Some(&4));

    for bad_src in [
        r#"extern "asm" { #[wcet(nope)] fn _bad(); } fn main() {}"#,
        r#"extern "asm" { #[stack(nope)] fn _bad(); } fn main() {}"#,
        r#"extern "asm" { #[stack(4)] #[stack(8)] fn _bad(); } fn main() {}"#,
        r#"extern "asm" { #[max_iters(abc)] fn _bad(); } fn main() {}"#,
        r#"extern "asm" { #[max_iters(= 4)] fn _bad(); } fn main() {}"#,
    ] {
        let bf = Parser::parse_str(0, bad_src).expect("should parse");
        assert!(
            Checker::check_and_lower(&bf).is_err(),
            "expected invalid contract error for:\n{bad_src}"
        );
    }
}

#[test]
fn issue177_asm_operands_and_naked_fn_validation() {
    // Reject non-standard register ABI or `clobbers(...)` without #[naked], missing register on #[naked],
    // mismatched operand width, immutable out operand, unresolved interpolation, and #[naked] state method
    // on non-#[dispatch(patchable)] machine.
    for bad in [
        "fn f(x: u8 in B) {}",
        "fn f(x: u8 in A) clobbers(A) {}",
        "#[naked] fn f(x: u8) { asm!(\"ret\"); }",
        "#[naked] fn f() -> u8 { asm!(\"ret\"); }",
        "#[naked] fn f(x: u8 in A) { let y: u8 = 1u8; asm!(\"ret\"); }",
        "fn f() { let x: u16 = 1u16; unsafe { asm!(\"nop\", in(\"a\") x); } }",
        "fn f() { let x: u8 = 0u8; unsafe { asm!(\"nop\", out(\"a\") x); } }",
        "fn f() { unsafe { asm!(\"ld a, ({NO_SUCH_SYM})\"); } }",
        "machine M { state S; on S { #[naked] fn go(x: u8 in A) { asm!(\"ret\"); } } }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected error for: {bad}"
        );
    }
}

#[test]
fn issue508_register_class_asm_operands_are_validated() {
    // `in(reg)` is pi32v2-only, and `{N}` must name an existing operand.
    let z80 = "fn f() { let x: u8 = 1u8; unsafe { asm!(\"ld a, {0}\", in(reg) x); } }";
    let errs = crate::compile_str(0, z80).expect_err("z80 has no register-class operands");
    assert!(
        errs.iter()
            .any(|d| d.message.contains("only supported on pi32v2")),
        "unexpected diagnostics: {errs:?}"
    );
    let missing = "target fm1 : pi32v2 {}\n\
        fn f() { let x: i32 = 1i32; unsafe { asm!(\"r0 = {1}\", in(reg) x, clobbers(r0)); } }";
    let errs = crate::compile_str(0, missing).expect_err("operand {1} does not exist");
    assert!(
        errs.iter().any(|d| d.message.contains("no operand 1")),
        "unexpected diagnostics: {errs:?}"
    );
    let ok = "target fm1 : pi32v2 {}\n\
        pub fn f(a: i32, b: i32) -> i32 { let mut r: i32 = 0i32; \
        unsafe { asm!(\"{2} = {0} + {1}\", in(\"r1\") a, in(reg) b, out(reg) r); } r }";
    assert!(
        crate::compile_str(0, ok).is_ok(),
        "pinned and register-class operands mix"
    );
}

#[test]
fn issue543_non_naked_register_abi_and_asm_machine_method_dispatch() {
    let src = r#"
        target t : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF80..0xBFFF;
        }

        static mut LAST_DIR: i8 = 0i8;

        mod game {
            #[dispatch(patchable)]
            pub machine Game {
                state A;
                state B;
                initial A;
                transitions { A -> B; B -> A; }
                on A {
                    fn on_nudge(_dir: i8 in A) {}
                    fn calc(a: u16 in HL, b: u8 in E) -> u16 in HL { a +% (b as u16) }
                    fn wide(v: u32 in DEHL) -> u32 in DEHL { v }
                }
            }
        }

        mod stage_b {
            use super::game::Game;
            impl Game {
                on B {
                    fn on_nudge(dir: i8 in A) {
                        if dir != 0i8 {
                            super::LAST_DIR = dir;
                        }
                    }
                    fn calc(a: u16 in HL, b: u8 in E) -> u16 in HL { a -% (b as u16) }
                    fn wide(v: u32 in DEHL) -> u32 in DEHL { v +% 1u32 }
                }
            }
        }

        fn free_fixed(x: u8 in A) -> u8 in A {
            x +% 1u8
        }

        static mut G: game::Game = game::Game::A;

        #[naked]
        pub fn caller() -> u16 in HL {
            asm!(
                "ld a, 1",
                "call {game::Game::on_nudge}",
                "ld hl, 10",
                "ld e, 3",
                "call {game::Game::calc}",
                "ret"
            )
        }

        pub fn main() -> u16 {
            let y: u8 = free_fixed(2u8);
            G.on_nudge(1i8);
            G.transit(B);
            caller() +% (y as u16) +% (G.wide(5u32) as u16)
        }
    "#;
    let prog =
        crate::compile_str(0, src).expect("issue #543 non-naked register ABI should compile");
    let free_fn = prog
        .functions
        .iter()
        .find(|f| f.name == "free_fixed")
        .expect("free_fixed fn");
    assert!(free_fn.is_fixed_abi, "free_fixed must be marked fixed_abi");
    let mdef = prog
        .machines
        .iter()
        .find(|m| m.name == "game__Game")
        .expect("game__Game machine");
    for st in &mdef.states {
        for mname in ["on_nudge", "calc", "wide"] {
            let fid = st.methods[mname];
            assert!(
                prog.functions[fid as usize].is_fixed_abi,
                "state method {}::{} must be marked fixed_abi",
                st.name, mname
            );
        }
    }
    let caller_body = prog
        .naked_bodies
        .values()
        .next()
        .expect("caller naked body");
    assert!(
        caller_body
            .template
            .contains("call @aun_sym(game__Game_disp_on_nudge)"),
        "expected game__Game_disp_on_nudge in template: {}",
        caller_body.template
    );
    assert!(
        caller_body
            .template
            .contains("call @aun_sym(game__Game_disp_calc)"),
        "expected game__Game_disp_calc in template: {}",
        caller_body.template
    );
}

#[test]
fn issue543_non_naked_register_abi_rejections() {
    let cases: &[(&str, &str)] = &[
        // 1. `clobbers(...)` still requires `#[naked]`.
        ("fn f(x: u8 in A) clobbers(A) {}", "requires `#[naked]`"),
        // 2. Non-standard register for param 0.
        ("fn f(x: u8 in B) {}", "must use `in A`"),
        // 3. Non-standard register for param 1.
        ("fn f(a: u16 in HL, b: u8 in C) {}", "must use `in E`"),
        // 4. Non-standard return register.
        ("fn f(x: u8 in A) -> u8 in B { x }", "must use `in A`"),
        // 5. Partial parameter annotation.
        ("fn f(a: u8 in A, b: u8) {}", "must specify `in REG`"),
        // 6. Missing return register annotation.
        ("fn f(a: u8 in A) -> u8 { a }", "must specify `-> T in REG`"),
        // 7. Unit return with register annotation.
        ("fn f(a: u8 in A) -> () in A {}", "unit-returning function"),
        // 8. Too many parameters (> 2).
        (
            "fn f(a: u8 in A, b: u8 in E, c: u8 in C) {}",
            "at most 2 register parameters",
        ),
        // 9. 4B param 0 + 2nd parameter.
        (
            "fn f(a: u32 in DEHL, b: u8 in E) {}",
            "cannot take a 2nd register parameter",
        ),
        // 10. Top-level `pub fn` with (2B, 1B) uses SDCC stack passing.
        (
            "pub fn f(a: u16 in HL, b: u8 in E) {}",
            "SDCC stack passing",
        ),
        // 11. `self` receiver rejected.
        (
            "#[dispatch(patchable)] machine M { state A; on A { fn f(&mut self, x: u8 in A) {} } initial A; }",
            "cannot take a `self` receiver",
        ),
        // 12. Non-Z80 target rejected.
        (
            "target t : mos6502 { space Ram @ 0x0200..0x07FF; stack S @ 0x0100..0x01FF; } fn f(x: u8 in A) {}",
            "only supported on `z80` and `m68k` targets",
        ),
        // 13. Non-patchable machine state method rejected.
        (
            "machine M { state A; on A { fn f(x: i8 in A) {} } initial A; }",
            "requires `#[dispatch(patchable)]`",
        ),
        // 14. Cross-state register ABI mismatch rejected.
        (
            "#[dispatch(patchable)] machine M { state A; state B; on A { fn f(_x: i8) {} } on B { fn f(x: i8 in A) {} } initial A; }",
            "mismatched register ABI across states",
        ),
    ];
    for &(src, expected_substr) in cases {
        let errs = crate::compile_str(0, src).unwrap_err();
        assert!(
            errs.iter().any(|d| d.message.contains(expected_substr)),
            "expected `{expected_substr}` for `{src}`, got: {errs:?}"
        );
    }
}

#[test]
fn z80_shadow_regs_using_shadow_and_sm83_validation() {
    // 1. Standard Z80 target with allow_regs(AF', BC', DE', HL') compiles with zero warnings.
    let allow_ok = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            allow_regs(AF', BC', DE', HL');
        }
        pub fn main() {}
    "#;
    let file = crate::parser::Parser::parse_str(0, allow_ok).expect("parse allow_ok");
    let (prog, _sem, diags) = crate::check::Checker::check_and_lower_with_semantic(&file);
    let prog = prog.expect("allow_regs ok");
    assert!(
        diags.is_empty(),
        "Z80 shadow allow_regs must not emit unused-hint warning: {diags:?}"
    );
    assert_eq!(
        prog.target.as_ref().unwrap().allow_regs,
        vec!["AF'", "BC'", "DE'", "HL'"]
    );

    // 2. Standard Z80 target with single #[interrupt(Vrtc, using(shadow))] compiles cleanly.
    let using_ok = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            interrupt_controller Ic {
                source Vrtc @ im2(0xF302) {}
            }
        }
        static mut TICK: u8 = 0u8;
        #[interrupt(Vrtc, using(shadow))]
        fn on_vrtc() {
            TICK = TICK +% 1u8;
        }
        pub fn main() {}
    "#;
    let prog = crate::compile_str(0, using_ok).expect("using(shadow) must succeed");
    let isr = prog.functions.iter().find(|f| f.name == "on_vrtc").unwrap();
    assert_eq!(isr.isr_using, Some(aun_ir::ISR_USING_SHADOW));

    // 3. z80(sm83) compiles cleanly when not using shadow regs or IY.
    let sm83_ok = r#"
        target gb : z80(sm83) {
            space MainRam @ 0xC000..0xDFFF;
        }
        pub fn main() {}
    "#;
    let prog = crate::compile_str(0, sm83_ok).expect("sm83 target must parse and check");
    assert_eq!(
        prog.target.as_ref().unwrap().resolved_cpu(),
        Ok(aun_ir::TargetCpu::Z80(aun_ir::Z80Variant::Sm83))
    );

    // 4. Rejections:
    for (label, bad_src, needle) in [
        (
            "using(shadow) + allow_regs shadow conflict",
            r#"
                target pc88 : z80 {
                    space MainRam @ 0x0100..0x7FFF;
                    allow_regs(AF');
                    interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
                }
                #[interrupt(Vrtc, using(shadow))]
                fn on_vrtc() {}
                pub fn main() {}
            "#,
            "cannot be combined with shadow registers",
        ),
        (
            "multiple using(shadow) ISRs",
            r#"
                target pc88 : z80 {
                    space MainRam @ 0x0100..0x7FFF;
                    interrupt_controller Ic {
                        source Vrtc @ im2(0xF302) {}
                        source Sound @ im2(0xF308) {}
                    }
                }
                #[interrupt(Vrtc, using(shadow))]
                fn on_vrtc() {}
                #[interrupt(Sound, using(shadow))]
                fn on_sound() {}
                pub fn main() {}
            "#,
            "multiple `#[interrupt(..., using(shadow))]`",
        ),
        (
            "using(shadow) on sm83",
            r#"
                target gb : z80(sm83) {
                    space MainRam @ 0xC000..0xDFFF;
                    interrupt_controller Ic { source Vblank @ vector(0x0040) {} }
                }
                #[interrupt(Vblank, using(shadow))]
                fn on_vblank() {}
                pub fn main() {}
            "#,
            "not supported on `z80(sm83)`",
        ),
        (
            "allow_regs(AF') on sm83",
            r#"
                target gb : z80(sm83) {
                    space MainRam @ 0xC000..0xDFFF;
                    allow_regs(AF');
                }
                pub fn main() {}
            "#,
            "does not have shadow registers",
        ),
        (
            "reserved_regs(IY) on sm83",
            r#"
                target gb : z80(sm83) {
                    space MainRam @ 0xC000..0xDFFF;
                    reserved_regs(IY);
                }
                pub fn main() {}
            "#,
            "does not have index register",
        ),
        (
            "using(shadow) on mcs51",
            r#"
                target chip : mcs51 {
                    space Code @ 0x0000..0x7FFF;
                    interrupt_controller Ic { source T0 @ vector(0x000B) {} }
                }
                #[interrupt(T0, using(shadow))]
                fn on_t0() {}
                pub fn main() {}
            "#,
            "only supported on `z80`",
        ),
        (
            "extern asm shadow clobber coercion mismatch",
            r#"
                type NarrowFn = extern "asm" fn(x: u8 in A) clobbers(AF);
                extern "asm" {
                    fn wide_shadow(x: u8 in A) @ 0x8000 clobbers(AF, AF');
                }
                pub fn main() {
                    let _f: NarrowFn = wide_shadow;
                }
            "#,
            "clobbers registers outside",
        ),
        (
            "fn #[allow_regs(BC')] + using(shadow) conflict (fn first)",
            r#"
                target pc88 : z80 {
                    space MainRam @ 0x0100..0x7FFF;
                    interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
                }
                #[allow_regs(BC')]
                fn hot() {}
                #[interrupt(Vrtc, using(shadow))]
                fn on_vrtc() {}
                pub fn main() { hot(); }
            "#,
            "cannot be combined with shadow registers",
        ),
        (
            "fn #[allow_regs(BC')] + using(shadow) conflict (isr first)",
            r#"
                target pc88 : z80 {
                    space MainRam @ 0x0100..0x7FFF;
                    interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
                }
                #[interrupt(Vrtc, using(shadow))]
                fn on_vrtc() {}
                #[allow_regs(BC')]
                fn hot() {}
                pub fn main() { hot(); }
            "#,
            "cannot be combined with shadow registers",
        ),
        (
            "fn #[allow_regs(BC')] conflicts with target reserved_regs(BC')",
            r#"
                target pc88 : z80 {
                    space MainRam @ 0x0100..0x7FFF;
                    reserved_regs(BC');
                }
                #[allow_regs(BC')]
                fn hot() {}
                pub fn main() { hot(); }
            "#,
            "cannot appear in both `reserved_regs` and `#[allow_regs(...)]`",
        ),
        (
            "fn #[allow_regs(AF')] on sm83",
            r#"
                target gb : z80(sm83) {
                    space MainRam @ 0xC000..0xDFFF;
                }
                #[allow_regs(AF')]
                fn hot() {}
                pub fn main() { hot(); }
            "#,
            "does not have shadow registers",
        ),
        (
            "reserved_regs(BC') on sm83",
            r#"
                target gb : z80(sm83) {
                    space MainRam @ 0xC000..0xDFFF;
                    reserved_regs(BC');
                }
                pub fn main() {}
            "#,
            "does not have shadow registers",
        ),
    ] {
        let errs = crate::compile_str(0, bad_src)
            .expect_err(&format!("expected compile error for `{label}`"));
        assert!(
            errs.iter().any(|e| e.message.contains(needle)),
            "`{label}` expected `{needle}`, got: {errs:?}"
        );
    }

    // Valid per-function and module-level #[allow_regs(...)] propagation + reserved_regs(AF').
    let ok_mod_src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            reserved_regs(AF');
        }
        #[allow_regs(BC', DE')]
        mod dsp {
            pub fn inherited() {}
            #[allow_regs(HL')]
            pub fn overridden() {}
        }
        pub fn main() {
            dsp::inherited();
            dsp::overridden();
        }
    "#;
    let ok_prog =
        crate::compile_str(0, ok_mod_src).expect("mod/fn #[allow_regs] and reserved_regs(AF') ok");
    let inh = ok_prog
        .functions
        .iter()
        .find(|f| f.name == "dsp__inherited")
        .unwrap();
    let ovr = ok_prog
        .functions
        .iter()
        .find(|f| f.name == "dsp__overridden")
        .unwrap();
    assert_eq!(inh.allow_regs, vec!["BC'", "DE'"]);
    assert_eq!(ovr.allow_regs, vec!["HL'"]);

    // Verify valid Z80 shadow #[allow_regs] + reserved_regs(AF') emits zero warnings.
    let warn_check_src = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0x7FFF;
            reserved_regs(AF');
        }
        #[allow_regs(BC', DE')]
        pub fn hot() {}
        pub fn main() { hot(); }
    "#;
    let wf = crate::parser::Parser::parse_str(0, warn_check_src).expect("parse warn_check");
    let (wp, _ws, wdiags) = crate::check::Checker::check_and_lower_with_semantic(&wf);
    assert!(wp.is_some());
    assert!(
        wdiags.is_empty(),
        "valid shadow #[allow_regs]/reserved_regs must emit zero warnings: {wdiags:?}"
    );
}

#[test]
fn m68k_custom_register_entries_validate_bindings() {
    for (decl, msg) in [
        ("fn f(a:u32 in d0) {}", "require #[interrupt]"),
        ("#[export] fn f(a:u8 in a0) {}", "invalid m68k register"),
        ("#[interrupt] fn f(a:u32 in a7) {}", "invalid m68k register"),
        (
            "#[isr_entry] fn f(a:u16 in d1,b:u32 in D1) {}",
            "duplicate m68k",
        ),
        ("#[export] fn f(a:u16 in d0,b:u16) {}", "must specify"),
        ("#[interrupt] fn f(a:u32 in d0)->u32 {a}", "must specify"),
        (
            "#[export] fn f(a:u32 in d0)->u8 in a0 {0}",
            "invalid m68k return",
        ),
    ] {
        let src = format!("target t : m68k {{}} {decl} fn main() {{}}");
        let errs = crate::compile_str(0, &src).unwrap_err();
        assert!(
            errs.iter().any(|e| e.message.contains(msg)),
            "{decl} {errs:?}"
        );
    }
}
