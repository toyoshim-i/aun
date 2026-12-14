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
            G.goto(B);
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
    assert!(
        prog.fixed_abi_fns.contains(&free_fn.id),
        "free_fixed must be marked fixed_abi"
    );
    let mdef = prog
        .machines
        .iter()
        .find(|m| m.name == "game__Game")
        .expect("game__Game machine");
    for st in &mdef.states {
        for mname in ["on_nudge", "calc", "wide"] {
            let fid = st.methods[mname];
            assert!(
                prog.fixed_abi_fns.contains(&fid),
                "state method {}::{} must be marked fixed_abi",
                st.name,
                mname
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
            "only supported on `z80` targets",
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
