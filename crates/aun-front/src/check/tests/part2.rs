use super::*;

#[test]
fn inline_and_cold_attributes_lower_and_validate() {
    let ok_src = r#"
            #[inline]
            fn always_short() -> u8 { 1u8 }

            #[inline(always)]
            pub fn always_pub() -> u8 { 2u8 }

            #[inline(never)]
            fn never_inline() -> u8 { 3u8 }

            #[cold]
            fn cold_helper() -> u8 { 4u8 }

            pub fn main() -> u8 {
                always_short() +% always_pub() +% never_inline() +% cold_helper()
            }
        "#;
    let file = Parser::parse_str(0, ok_src).expect("should parse");
    let prog = Checker::check_and_lower(&file).expect("should lower inline hints");
    let hint_of = |name: &str| {
        prog.functions
            .iter()
            .find(|f| f.name == name)
            .unwrap()
            .inline_hint
    };
    assert_eq!(hint_of("always_short"), InlineHint::Always);
    assert_eq!(hint_of("always_pub"), InlineHint::Always);
    assert_eq!(hint_of("never_inline"), InlineHint::Never);
    assert_eq!(hint_of("cold_helper"), InlineHint::Never);
    assert_eq!(hint_of("main"), InlineHint::Auto);

    let bad_conflict = r#"
            #[inline(always)]
            #[cold]
            fn bad() -> u8 { 0u8 }
            fn main() {}
        "#;
    let f_bad = Parser::parse_str(0, bad_conflict).expect("should parse");
    assert!(Checker::check_and_lower(&f_bad).is_err());

    let bad_arg = r#"
            #[inline(bogus)]
            fn bad() -> u8 { 0u8 }
            fn main() {}
        "#;
    let f_bad2 = Parser::parse_str(0, bad_arg).expect("should parse");
    assert!(Checker::check_and_lower(&f_bad2).is_err());
}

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
fn issue86_enums_require_explicit_conversions_in_every_typed_context() {
    let prefix = r#"
            enum Sfx: u8 { None = 0, Flip = 1 }
            enum Evt: u8 { None = 0, Launch = 1 }
            static mut K: u8;
            fn take_u8(v: u8) { K = v; }
            fn take_sfx(v: Sfx) { K = v as u8; }
        "#;
    for body in [
        "fn bad() { take_u8(Sfx::Flip); }",
        "fn bad() { take_sfx(Evt::Launch); }",
        "fn bad() { let x: u8 = Sfx::Flip; }",
        "fn bad() { let x: Sfx = 1u8; }",
        "fn bad() { K = Sfx::Flip; }",
        "fn bad() -> Sfx { Evt::Launch }",
        "fn bad() -> Sfx { return 1u8; }",
        "fn bad() { let x: Sfx = Sfx::Flip; let y: Evt = x; }",
        "fn bad() { let a: [Sfx; 1] = [Evt::Launch]; }",
        "fn bad() { let x = Sfx::Flip == Evt::Launch; }",
        "fn bad() { let x = Sfx::Flip + Sfx::Flip; }",
        "fn bad() { let x = -Sfx::Flip; }",
        "fn bad() { let a = [Sfx::Flip, Evt::Launch]; }",
        "fn bad() { let a = if true { Sfx::Flip } else { Evt::Launch }; }",
        "fn bad() { let a: Sfx = 1Sfx; }",
        "static BAD: Sfx = 1Sfx;",
        "static BAD: Sfx = 1.5;",
        "static BAD: Sfx = true as Sfx;",
        "mod a { pub enum T: u8 { A = 0 } } mod b { pub enum T: u8 { A = 0 } } fn bad(x: a::T) -> b::T { x }",
        "const BAD: u8 = Sfx::Flip;",
        "const BAD: Sfx = Evt::Launch;",
        "static BAD: Sfx = 1u8;",
        "static BAD: Sfx = true;",
        "static BAD: u8 = Sfx::Flip;",
        "struct S { s: Sfx } static BAD: S = S { s: Evt::Launch };",
    ] {
        assert!(
            crate::compile_str(0, &format!("{prefix}\n{body}")).is_err(),
            "accepted {body}"
        );
    }
}

#[test]
fn issue86_enum_casts_constants_and_ffi_keep_backing_layout() {
    let src = r#"
            enum Sfx: u16 { None = 0, Flip = 257 }
            enum Evt: u16 { None = 0, Launch = 1 }
            const F: Sfx = LATER;
            const LATER: Sfx = Sfx::Flip;
            static START: Sfx = F;
            static CONVERTED: Sfx = 258u16 as Sfx;
            struct S { s: Sfx, n: u8 }
            static DATA: S = S { s: F, n: 7u8 };
            extern "asm" { fn ext(s: Sfx in HL) -> Sfx in HL; }
            fn identity(s: Sfx) -> Sfx { s }
            pub fn run() -> u16 {
                let s: Sfx = identity(F);
                let values: [Sfx; 2] = [s, 2u16 as Sfx];
                let other: Evt = s as Evt;
                ext(values[0]) as u16 +% (other as u16)
            }
        "#;
    let p = crate::compile_str(0, src).expect("explicit conversions");
    assert_eq!(
        p.globals.iter().find(|g| g.name == "START").unwrap().init,
        [1, 1]
    );
    assert_eq!(
        p.globals
            .iter()
            .find(|g| g.name == "CONVERTED")
            .unwrap()
            .init,
        [2, 1]
    );
    assert_eq!(p.structs.iter().find(|s| s.name == "S").unwrap().size, 3);
    assert_eq!(p.externs[0].params[0].1, IrType::Int(IntType::U16));
    assert_eq!(
        p.externs[0].ret.as_ref().unwrap().0,
        IrType::Int(IntType::U16)
    );
    aun_ir::verify::verify_program(&p).expect("erased MIR");
}

#[test]
fn issue77_match_checks_exhaustiveness_patterns_and_arm_types() {
    let prefix = "enum E: u8 { A = 0, B = 1 } enum F: u8 { A = 0 }";
    for body in [
        "fn bad(x: E) -> u8 { match x { E::A => 1u8 } }",
        "fn bad(x: u8) -> u8 { match x { 0u8 => 1u8 } }",
        "fn bad(x: bool) -> u8 { match x { true => 1u8 } }",
        "fn bad(x: E) -> u8 { match x { F::A => 1u8, _ => 2u8 } }",
        "fn bad(x: u8) -> u8 { match x { 0u16 => 1u8, _ => 2u8 } }",
        "fn bad(x: u8) -> u8 { match x { 0u8 => 1u8, 0u8 => 2u8, _ => 3u8 } }",
        "fn bad(x: u8) -> u8 { match x { _ => 1u8, 0u8 => 2u8 } }",
        "fn bad(x: u8) -> u8 { match x { _ => 1u16 } }",
        "fn bad(x: u8) { let a = match x { 0u8 => 1u8, _ => 2u16 }; }",
        "fn bad(x: u8, y: u8) -> u8 { match x { y => 1u8, _ => 2u8 } }",
        "fn bad(x: u8) -> u8 { match x { 256u16 => 1u8, _ => 2u8 } }",
        "fn bad(x: u8) -> u8 { match x {} }",
    ] {
        assert!(
            crate::compile_str(0, &format!("{prefix} {body}")).is_err(),
            "accepted {body}"
        );
    }
    let src = r#"
            mod inner { pub enum E: u8 { A = 0, B = 1 } }
            use inner::E;
            fn f(x: E) -> u8 { match x { E::A => 7u8, inner::E::B => 8u8 } }
            fn g(x: i8) -> u16 { match x { -128i8 => 1, 127i8 => 2, _ => 3 } }
            fn b(x: bool) -> u8 { match x { true => 1u8, false => 0u8 } }
            fn diverge(x: u8) -> u8 { match x { 0u8 => { return 5u8; }, _ => 6u8 } }
        "#;
    let p = crate::compile_str(0, src).expect("exhaustive matches");
    aun_ir::verify::verify_program(&p).expect("valid match CFG");
}

#[test]
fn issue77_machine_match_narrows_payload_and_static_transitions() {
    let prefix = r#"
            #[strict_transitions]
            machine M {
                state Idle { x: u8 }; state Active { y: u8 };
                transitions { Idle -> Active; Active -> Idle; }
            }
        "#;
    let valid = r#"
            fn step(m: &mut M) {
                match m {
                    Idle(s) => { let x: u8 = s.x; transit Active { y: x }; }
                    M::Active(s) => s.transit(Idle { x: s.y }),
                }
            }
        "#;
    let p = crate::compile_str(0, &format!("{prefix} {valid}")).expect("narrowed transitions");
    aun_ir::verify::verify_program(&p).expect("machine match CFG");
    for body in [
        "fn bad(m: &mut M) { match m { Idle(s) => { let x = s.y; }, _ => {} } }",
        "fn bad(m: &M) { match m { Idle(s) => { s.x = 1u8; }, _ => {} } }",
        "fn bad(mut m: &M) { match *m { Idle(s) => { s.x = 1u8; }, _ => {} } }",
        "fn bad(m: &M) { match m { Idle(s) => transit Active { y: 1u8 }, _ => {} } }",
        "fn bad(m: &mut M) { match m { Idle(s) => transit Idle { x: 1u8 }, _ => {} } }",
        "fn bad(m: &mut M) { match m { Idle(s) => {}, Active(s) => {} } let x = s.x; }",
        "fn bad(m: &mut M) { match m { Idle(s) => {} } }",
    ] {
        assert!(
            crate::compile_str(0, &format!("{prefix} {body}")).is_err(),
            "accepted {body}"
        );
    }
}

#[test]
fn issue90_pool_none_requires_a_handle_context_and_allocates_checked() {
    let prefix = "struct E { v: u8 } struct F { v: u8 } static mut P: Pool<E, 2>;";
    for body in [
        "fn bad() { let x = Handle::NONE; }",
        "const BAD: u8 = Handle::NONE;",
        "fn bad() { let x: u8 = Handle::NONE; }",
        "fn bad(h: Handle<F>) { P.free(h); }",
        "fn bad(p: &Pool<E, 2>) { p.alloc_or_panic(E { v: 1u8 }); }",
    ] {
        assert!(
            crate::compile_str(0, &format!("{prefix} {body}")).is_err(),
            "accepted {body}"
        );
    }
    let src = format!(
        r#"{prefix}
            const N: Handle<E> = Handle::NONE;
            static H: Handle<E> = Handle::NONE;
            fn go() -> Handle<E> {{
                let h = P.alloc_or_panic(E {{ v: 1u8 }});
                if Handle::NONE == h {{ return N; }}
                h
            }}
        "#
    );
    let p = crate::compile_str(0, &src).expect("typed NONE and checked alloc");
    assert_eq!(
        p.globals.iter().find(|g| g.name == "H").unwrap().init,
        [255]
    );
    aun_ir::verify::verify_program(&p).expect("valid checked allocation CFG");
}

#[test]
fn issue90_pool_iteration_rejects_misuse() {
    let prefix = "struct E { v: u8 } static mut P: Pool<E, 2>; static mut A: [u8; 2];";
    for body in [
        "fn bad() { for h in A.iter_handles() {} }",
        "fn bad() { for h in P.iter() {} }",
        "fn bad() { for h in P.iter_handles(1u8) {} }",
        "fn bad(p: &Pool<E, 2>) { for e in p.iter_mut() {} }",
        "fn bad() { for h in P.iter_handles() {} let x = h; }",
        "fn bad() { for h in P.iter_handles() { let x: u8 = h; } }",
        "fn bad() { for h in P.iter_handles() { h = Handle::NONE; } }",
        "fn bad() { for e in P.iter_mut() { e.v = true; } }",
    ] {
        assert!(
            crate::compile_str(0, &format!("{prefix} {body}")).is_err(),
            "accepted {body}"
        );
    }
    let src = format!(
        "{prefix} fn ok(p: &Pool<E, 2>) {{ #[max_iters(2)] for h in p.iter_handles() {{ let v = p.get(h).v; }} }}"
    );
    crate::compile_str(0, &src).expect("iteration over an immutable pool");
}

#[test]
fn methods_on_returned_references_keep_mutability() {
    let prefix = "machine M { state A { x: u8 }; state B { y: u8 }; initial A; transitions { A -> B; } } static mut P: Pool<M, 2>;";
    crate::compile_str(
        0,
        &format!("{prefix} fn ok(h: Handle<M>) {{ P.get_mut(h).transit(B {{ y: 1u8 }}); }}"),
    )
    .expect("method call on a returned mutable reference");
    let bad = format!("{prefix} fn bad(h: Handle<M>) {{ P.get(h).transit(B {{ y: 1u8 }}); }}");
    assert!(
        crate::compile_str(0, &bad).is_err(),
        "accepted a transition through `get`"
    );
}

#[test]
fn issue103_unimplemented_layout_arguments_are_rejected() {
    let prefix = "struct E { v: u8, w: u16 }";
    for body in [
        "#[layout(sao)] static mut P: Pool<E, 2>;",
        "#[layout(soa)] static mut X: E;",
        "machine M { initial A; state A { #[layout(soa)] static mut Q: Pool<u8, 2>; } transitions {} }",
    ] {
        let errors = crate::compile_str(0, &format!("{prefix} {body}")).expect_err(body);
        assert!(
            format!("{errors:?}").contains("layout"),
            "unrelated error for {body}: {errors:?}"
        );
    }
    // Valid SoA and #[align(N)] pools compile, and SoA synthesizes per-field arrays.
    for body in [
        "#[layout(soa)] static mut P: Pool<E, 2>;",
        "#[layout(soa)] #[align(256)] static mut P: Pool<E, 2>;",
        "#[align(256)] static mut P: Pool<E, 2>;",
        "machine M { initial A; state A { #[align(256)] static mut Q: Pool<u8, 2>; } transitions {} }",
    ] {
        crate::compile_str(0, &format!("{prefix} {body}")).expect(body);
    }
    // Retired `#[layout(align(N))]` must be rejected in favor of `#[align(N)]`.
    assert!(
        crate::compile_str(
            0,
            &format!("{prefix} #[layout(align(256))] static mut P: Pool<E, 2>;")
        )
        .is_err()
    );
    // Whole-struct reference to an SoA pool element must be rejected.
    let bad_ref = format!(
        "{prefix} #[layout(soa)] static mut P: Pool<E, 2>; fn take(e: &E) -> u8 {{ e.v }} pub fn f(h: Handle<E>) -> u8 {{ take(P.get(h)) }}"
    );
    let errs = crate::compile_str(0, &bad_ref).expect_err("whole-struct ref on SoA pool must fail");
    assert!(errs.iter().any(|e| e.message.contains("whole-struct")));
}

#[test]
fn issue109_enum_fallback_requires_a_value_proof() {
    for (decl, extra, expected_trap) in [
        ("static mut SC: E = E::A;", "", false),
        (
            "static mut SC: E = E::A;",
            "pub fn set(raw:u8) { SC = raw as E; }",
            true,
        ),
        ("volatile static mut SC: E = E::A;", "", true),
        ("static mut SC: E @ 0x9000;", "", true),
        (
            "static mut SC: E = E::A;",
            "volatile static mut ALIAS:u8 @ 0xC000; pub fn write_alias() { ALIAS=255u8; }",
            false,
        ),
        (
            "static mut SC: E = E::A;",
            "pub fn address()->u16 { addr_of(SC) }",
            true,
        ),
        (
            "static mut SC: E = E::A;",
            "pub fn raw_write(raw:u8) { unsafe { mem_write_u8(0x9000u16, raw) }; }",
            false,
        ),
        (
            "static mut SC: E = E::A;",
            "extern \"asm\" { fn opaque(); } pub fn run() { opaque(); }",
            false,
        ),
        (
            "static mut SC: E = E::A;",
            "pub fn run() { asm!(\"nop\"); }",
            false,
        ),
        (
            "static mut SC: E = E::A;",
            "pub fn run() { asm!(\"ld (_SC), a\"); }",
            true,
        ),
        (
            "static mut SC: E = E::A;",
            "pub fn run() { asm!(\"ld (__aun_ram), a\"); }",
            true,
        ),
        ("static mut SC: E = 255u8 as E;", "", true),
    ] {
        let src = format!(
            "enum E:u8 {{ A=0, B=2 }} {decl} {extra} pub fn dispatch()->u8 {{ match SC {{ E::A=>1u8, E::B=>2u8 }} }}"
        );
        let mut p = crate::compile_str(0, &src).unwrap_or_else(|e| panic!("{src}: {e:?}"));
        aun_ir::opt::optimize_program(&mut p);
        aun_ir::verify::verify_program(&p).unwrap();
        let f = p.functions.iter().find(|f| f.name == "dispatch").unwrap();
        let traps = f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i,
                aun_ir::IrInst::Panic {
                    code: aun_ir::PanicCode::InvalidEnum,
                    ..
                }
            )
        });
        assert_eq!(traps, expected_trap, "{src}");
    }
}

#[test]
fn issue112_unrelated_writers_and_isr_preserve_private_byte_enum_proof() {
    let base = r#"
        enum Sc : u8 { A = 0, B = 1, C = 2, D = 3 }
        static mut SC: Sc = Sc::A;
        static mut K: u16 = 0u16;
        fn t0() { K = K +% 1u16; }
        fn t1() { K = K +% 3u16; SC = Sc::B; }
        fn t2() { K = K +% 5u16; }
        fn t3() { K = K +% 7u16; SC = Sc::D; }
        pub fn f() { match SC { Sc::A => t0(), Sc::B => t1(), Sc::C => t2(), Sc::D => t3() } }
    "#;
    for (label, extra) in [
        (
            "extern_asm",
            r#"extern "asm" { fn _ext(); } pub fn g() { _ext(); }"#,
        ),
        (
            "raw_write",
            "pub fn g() { unsafe { mem_write_u8(0xE000u16, 1u8) }; }",
        ),
        (
            "fixed_static",
            "static mut HW: u8 @ 0xE000; pub fn g() { HW = 1u8; }",
        ),
        (
            "mem_fill",
            "static mut BUF: [u8; 16] = [0u8; 16]; pub fn g() { BUF = [0u8; 16]; }",
        ),
        (
            "mut_ref_other_struct",
            "struct P { a: u8, b: u8 } static mut PP: P = P { a: 0u8, b: 0u8 }; fn w(p: &mut P) { p.b = 3u8; } pub fn g() { w(&mut PP); }",
        ),
        ("isr_u8", "#[isr_entry] pub fn tick() { SC = Sc::C; }"),
    ] {
        let src = format!("{base}\n{extra}");
        let mut p = crate::compile_str(0, &src).unwrap_or_else(|e| panic!("{label}: {e:?}"));
        aun_ir::opt::optimize_program(&mut p);
        aun_ir::verify::verify_program(&p).unwrap();
        let f = p.functions.iter().find(|f| f.name == "f").unwrap();
        let traps = f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i,
                aun_ir::IrInst::Panic {
                    code: aun_ir::PanicCode::InvalidEnum,
                    ..
                }
            )
        });
        assert!(!traps, "{label}: unexpected InvalidEnum fallback kept");
    }

    // Multi-byte private global must still stay conservative when an ISR exists.
    let wide_isr = r#"
        enum Wide : u16 { A = 0, B = 2 }
        static mut W: Wide = Wide::A;
        #[isr_entry]
        pub fn tick() { W = Wide::B; }
        pub fn dispatch() -> u8 { match W { Wide::A => 1u8, Wide::B => 2u8 } }
    "#;
    let mut p = crate::compile_str(0, wide_isr).unwrap();
    aun_ir::opt::optimize_program(&mut p);
    let f = p.functions.iter().find(|f| f.name == "dispatch").unwrap();
    assert!(f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(
            i,
            aun_ir::IrInst::Panic {
                code: aun_ir::PanicCode::InvalidEnum,
                ..
            }
        )
    }));
}

#[test]
fn issue109_wide_raw_read_does_not_inherit_a_byte_global_value() {
    let src = r#"
        enum Wide:u16 { A=0, B=2 }
        static mut BYTE:u8=0u8;
        pub fn dispatch()->u8 {
            match (unsafe { mem_read_u16(addr_of(BYTE)) } as Wide) { Wide::A=>1u8, Wide::B=>2u8 }
        }
    "#;
    let mut p = crate::compile_str(0, src).unwrap();
    aun_ir::opt::optimize_program(&mut p);
    let f = p.functions.iter().find(|f| f.name == "dispatch").unwrap();
    assert!(f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(
            i,
            aun_ir::IrInst::Panic {
                code: aun_ir::PanicCode::InvalidEnum,
                ..
            }
        )
    }));
}

#[test]
fn bcd_rejects_unsupported_types_and_operations() {
    for src in [
        "fn f(){let x:bcd<0>=0;}",
        "fn f(){let x:bcd<17>=0;}",
        "fn f(){let x:bcd<257>=0;}",
        "fn f(){let x:bcd<3>=1000;}",
        "fn f(a:bcd<3>,b:bcd<4>){let c:bcd<3>=a+b;}",
        "fn f(a:bcd<3>){let b:bcd<3>=a*2;}",
        "fn f(a:bcd<3>){let b:bcd<3>=!a;}",
        "fn f(a:bcd<3>){let b:bcd<3>=a&1;}",
        "fn f(a:bcd<3>){let b:bcd<3>=a<<1u16;}",
        "fn f(){let x:bcd<3>=true as bcd<3>;}",
        "fn f(){let x:bcd<3>=1.0q8_8 as bcd<3>;}",
        "extern \"asm\"{fn f(x:bcd<8> in hl) clobbers();}",
        "fn f(a:bcd<3>){let mut out:[u8;4]=[0u8;4];a.to_ascii(&mut out);}",
    ] {
        assert!(crate::compile_str(0, src).is_err(), "accepted {src}");
    }
}

#[test]
fn bcd_iteration_rejects_invalid_receivers_and_bindings() {
    for src in [
        "fn f(){let value:u8=123;for d in value.digits_msd(){}}",
        "fn f(){let value:bcd<3>=123;for d in value.digits_msd(){d=0u8;}}",
        "fn f(){let value:bcd<3>=123;let iterator=value.digits_msd();}",
        "fn f(){let value:bcd<3>=123;for d in value.digits_lsd(1u8){}}",
    ] {
        assert!(crate::compile_str(0, src).is_err(), "accepted {src}");
    }
}

#[test]
fn bcd_from_requires_exact_packed_byte_reference() {
    for src in [
        "fn f(){let raw:[u8;1]=[1u8];let value:bcd<3>=bcd<3>::from(&raw);}",
        "fn f(){let value:bcd<3>=bcd<3>::from(123u16);}",
        "fn f(){let raw:[u8;2]=[0u8;2];let value:bcd<0>=bcd<0>::from(&raw);}",
        "fn f(){let value:bcd<3>=123;value.validate();}",
    ] {
        assert!(crate::compile_str(0, src).is_err(), "accepted {src}");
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
fn phase3_range_annotations_type_alias_inference_and_rejections() {
    let ok_src = r#"
        extern "asm" {
            fn ext_reg(x: u8 in A) -> u8 in A clobbers(A, F);
        }
        type Vol = u8 in 0..=15;
        struct Ch {
            env_phase: u8 in 0..=4,
            vol: Vol,
        }
        fn ssg_scaled_vol(vol: u8 in 0..=15, env_lvl: u8 in 0..16) -> Vol {
            (vol *% env_lvl) / 15u8
        }
        pub fn use_ranges(raw: u8, wide: u16, s: i8) -> u8 {
            let masked: Vol = raw & 15u8;
            let shifted: Vol = raw >> 4u8;
            let modded: u8 in 0..=4 = raw % 5u8;
            let clamped: Vol = wide as| _;
            let wrapped: Vol = raw as% Vol;
            let checked: Vol = raw as! _;
            let signed_wrap: i8 in -3..=3 = s as% _;
            let mut ch: Ch = Ch { env_phase: modded, vol: masked };
            if raw <= 4u8 {
                ch.env_phase = raw;
            }
            let r: Vol = ssg_scaled_vol(shifted, clamped);
            ext_reg(r +% wrapped +% checked +% (signed_wrap as u8) +% ch.env_phase)
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("ranged program should compile");
    aun_ir::verify::verify_program(&prog).expect("ranged IR must verify");

    // Unproven narrowing must be rejected with hint to use as|, as%, or as!
    let bad_narrow = r#"
        type Vol = u8 in 0..=15;
        pub fn bad(x: u8) -> Vol { x }
    "#;
    let err = crate::compile_str(0, bad_narrow).unwrap_err();
    assert!(
        err.iter()
            .any(|d| d.message.contains("not proven within required range")
                && d.message.contains("as|")),
        "expected range narrowing error, got: {err:?}"
    );

    // Out-of-bounds range annotation must be rejected
    let bad_bounds = "pub fn bad(x: u8 in 0..=300) -> u8 { x }";
    let err2 = crate::compile_str(0, bad_bounds).unwrap_err();
    assert!(
        err2.iter().any(|d| d.message.contains("does not fit")),
        "expected out-of-bounds range error, got: {err2:?}"
    );
}

#[test]
fn phase3_impl_receiver_methods_and_rejections() {
    let ok_src = r#"
        mod audio {
            pub enum Mode: u8 { Off = 0u8, On = 1u8 }
            impl Mode {
                pub fn is_on(self) -> bool { self == Self::On }
                pub fn toggle(&mut self) {
                    if *self == Self::Off { *self = Self::On; } else { *self = Self::Off; }
                }
            }

            pub struct Ch {
                vol: u8 in 0..=15,
                acc: u16,
                mode: Mode,
            }
            impl Ch {
                pub fn new(v: u8 in 0..=15) -> Self {
                    Self { vol: v, acc: 0u16, mode: Mode::On }
                }
                pub fn peek(&self) -> u16 {
                    self.acc +% (self.vol as u16)
                }
                fn bump(&mut self, d: u16) {
                    self.acc = self.acc +% d;
                }
            }
            impl Ch {
                pub fn step(&mut self, d: u16) -> u16 {
                    if self.mode.is_on() {
                        self.bump(d);
                    }
                    self.mode.toggle();
                    self.peek()
                }
            }
        }

        pub fn run(x: u8) -> u16 {
            let mut ch = audio::Ch::new(x & 15u8);
            let a = ch.step(10u16);
            let b = ch.step(20u16);
            a +% b
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("impl methods should compile");
    aun_ir::verify::verify_program(&prog).expect("impl IR must verify");

    // Rejections:
    let base = r#"
        struct S { x: u8 }
        impl S {
            fn make(v: u8) -> Self { Self { x: v } }
            fn inc(&mut self) { self.x = self.x +% 1u8; }
        }
    "#;
    for bad in [
        "fn f(s: &S) { s.inc(); }",
        "fn f(s: &mut S) { s.make(1u8); }",
        "fn f() { S::make(1u8).inc(); }",
        "pub impl S { fn g(&self) {} }",
        "impl u8 { fn g(self) {} }",
        "impl S { fn inc(&mut self) {} }",
        "fn f(x: Self) {}",
    ] {
        assert!(
            crate::compile_str(0, &format!("{base}\n{bad}")).is_err(),
            "expected error for: {bad}"
        );
    }
}

#[test]
fn phase3_bits_packed_structs_and_rejections() {
    let ok_src = r#"
        enum EnvPhase: u8 { Off = 0u8, Attack = 1u8, Decay = 2u8, Hold = 3u8 }

        #[bits]
        struct ChFlags {
            active: bool,          // bit 0 (1b)
            key_on: bool,          // bit 1 (1b)
            muted: bool,           // bit 2 (1b)
            phase: EnvPhase,       // bits 3..4 (2b)
            vol: u8 in 0..=7,      // bits 5..7 (3b) -> total 8 bits = 1 byte!
        }

        const INIT_FLAGS: ChFlags = ChFlags {
            active: true,
            key_on: false,
            muted: true,
            phase: EnvPhase::Decay,
            vol: 5u8,
        };

        struct Ch {
            flags: ChFlags,
            note: u8,
        }

        impl ChFlags {
            fn is_audible(&self) -> bool {
                self.active && !self.muted
            }
        }

        pub fn use_bits(v: u8 in 0..=7) -> u8 {
            let mut ch = Ch { flags: INIT_FLAGS, note: 60u8 };
            ch.flags.muted = false;
            ch.flags.vol = v;
            if ch.flags.is_audible() && ch.flags.phase == EnvPhase::Decay {
                let out: u8 in 0..=7 = ch.flags.vol;
                out
            } else {
                0u8
            }
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("#[bits] struct should compile");
    aun_ir::verify::verify_program(&prog).expect("#[bits] IR must verify");
    let flags_def = prog.structs.iter().find(|s| s.name == "ChFlags").unwrap();
    assert_eq!(flags_def.size, 1, "ChFlags should pack into 1 byte");
    let ch_def = prog.structs.iter().find(|s| s.name == "Ch").unwrap();
    assert_eq!(ch_def.size, 2, "Ch should be 2 bytes");

    for bad in [
        "#[bits] struct B { a: bool } fn f(b: &B) -> &bool { &b.a }",
        "#[bits] struct B { a: bool } fn f(b: &mut B) { let p = &mut b.a; }",
        "#[bits] struct B { x: i8 in -2..=2 }",
        "#[bits] struct B { x: u16 }",
        "#[bits(8)] struct B { a: bool }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected error for: {bad}"
        );
    }
}

#[test]
fn phase3_struct_defaults_update_syntax_and_rejections() {
    let ok_src = r#"
        enum Mode: u8 { Normal = 2, Hard = 5 }

        #[bits]
        struct Flags {
            active: bool = true,
            lvl: u8 in 1..=7 = 3u8,
            mode: Mode,
        }

        struct Config {
            mode: Mode,
            hp: u8 = 10u8,
            flags: Flags,
            pad: [u8; 8],
        }

        const DEFAULT_CFG: Config = Config { .. };
        const HARD_CFG: Config = Config { mode: Mode::Hard, ..DEFAULT_CFG };
        static mut CUR: Config;

        pub fn reset(h: u8) -> u8 {
            CUR = Config { hp: h, .. };
            let next = Config { hp: CUR.hp +% 1u8, ..CUR };
            next.hp
        }
    "#;
    let prog =
        crate::compile_str(0, ok_src).expect("struct defaults and update syntax should compile");
    aun_ir::verify::verify_program(&prog).expect("IR must verify");

    // Verify DEFAULT_CFG and HARD_CFG evaluated bytes: mode=2, hp=10, flags=(1 | (3<<1) | (2<<4))=0x27
    let def_g = prog
        .globals
        .iter()
        .find(|g| g.name == "DEFAULT_CFG")
        .unwrap();
    assert_eq!(def_g.init[0], 2);
    assert_eq!(def_g.init[1], 10);
    assert_eq!(def_g.init[2], 1 | (3 << 1) | (2 << 4));
    let hard_g = prog.globals.iter().find(|g| g.name == "HARD_CFG").unwrap();
    assert_eq!(hard_g.init[0], 5);
    assert_eq!(hard_g.init[1], 10);
    // Uninitialized `static mut CUR: Config;` also receives non-zero defaults
    let cur_g = prog.globals.iter().find(|g| g.name == "CUR").unwrap();
    assert_eq!(cur_g.init[0], 2);
    assert_eq!(cur_g.init[1], 10);

    for bad in [
        // Out-of-range field default
        "struct S { x: u8 in 1..=5 = 9u8 }",
        // Non-constant field default
        "fn g() -> u8 { 1u8 } struct S { x: u8 = g() }",
        // Duplicate field in struct literal
        "struct S { a: u8, b: u8 } fn f() -> S { S { a: 1u8, a: 2u8, .. } }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected error for: {bad}"
        );
    }
}

#[test]
fn issue131_unsafe_boundary_blocks_and_fn() {
    let ok_src = r#"
        struct Helper { base: u16 }
        impl Helper {
            unsafe fn read(&self) -> u8 {
                mem_read_u8(self.base)
            }
        }
        unsafe fn raw_poke(addr: u16, val: u8) {
            mem_write_u8(addr, val);
        }
        type CbFn = extern "asm" fn(u8 in a);
        pub fn run(addr: u16, fp: u16) -> u8 {
            let h = Helper { base: addr };
            unsafe {
                raw_poke(addr, 7u8);
                let f: CbFn = CbFn::from_raw(fp);
                f(1u8);
                h.read() +% mem_read_u8(addr +% 1u16)
            }
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("valid unsafe usage should compile");
    aun_ir::verify::verify_program(&prog).expect("IR must verify");

    for bad in [
        "pub fn f(a: u16) -> u8 { mem_read_u8(a) }",
        "pub fn f(a: u16) -> u16 { mem_read_u16(a) }",
        "pub fn f(a: u16) { mem_write_u8(a, 1u8); }",
        "pub fn f(a: u16) { mem_write_u16(a, 1u16); }",
        "type Cb = extern \"asm\" fn(); pub fn f(fp: u16) { let c = Cb::from_raw(fp); c(); }",
        "unsafe fn g() {} pub fn f() { g(); }",
        "struct S { x: u8 } impl S { unsafe fn g(&self) {} } pub fn f(s: &S) { s.g(); }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected unsafe boundary error for: {bad}"
        );
    }
}

#[test]
fn issue159_plain_extern_static_and_pub_static_lowering() {
    let src = r#"
        target Demo : z80 {
            space MainRam @ 0xC000..0xFFFF;
            space HighMainRam @ 0xC600..0xCFFF;
        }
        extern {
            #[space(HighMainRam)]
            static mut STAGE_TEXT_BUF: [u8; 16];
            const SHARED_LUT: [u8; 4];
        }
        pub static mut PUB_COUNTER: u8 = 0u8;
        static mut PRIV_COUNTER: u8 = 0u8;
        pub const PUB_LUT: [u8; 2] = [1u8, 2u8];

        pub fn touch(i: u8) -> u8 {
            if i < 16u8 {
                STAGE_TEXT_BUF[i as u16] = PUB_COUNTER +% PRIV_COUNTER;
            }
            SHARED_LUT[(i & 3u8) as u16] +% PUB_LUT[(i & 1u8) as u16]
        }
    "#;
    let prog = crate::compile_str(0, src).expect("plain extern static should compile");
    aun_ir::verify::verify_program(&prog).expect("IR must verify");

    let ext_buf = prog
        .globals
        .iter()
        .find(|g| g.name == "STAGE_TEXT_BUF")
        .unwrap();
    assert!(ext_buf.is_extern);
    assert_eq!(ext_buf.space.as_deref(), Some("HighMainRam"));

    let ext_lut = prog
        .globals
        .iter()
        .find(|g| g.name == "SHARED_LUT")
        .unwrap();
    assert!(ext_lut.is_extern);
    assert!(ext_lut.in_rom);

    let pub_ctr = prog
        .globals
        .iter()
        .find(|g| g.name == "PUB_COUNTER")
        .unwrap();
    assert!(pub_ctr.is_pub);
    let priv_ctr = prog
        .globals
        .iter()
        .find(|g| g.name == "PRIV_COUNTER")
        .unwrap();
    assert!(!priv_ctr.is_pub);
    let pub_lut = prog.globals.iter().find(|g| g.name == "PUB_LUT").unwrap();
    assert!(pub_lut.is_pub);

    // Register-bound `fn` still requires `extern "asm" { ... }`.
    let bad_fn = r#"
        extern {
            fn foo(a: u8 in A);
        }
    "#;
    let errs = crate::compile_str(0, bad_fn).unwrap_err();
    assert!(
        errs.iter().any(|d| d.message.contains("extern \"asm\"")),
        "expected diagnostic requiring `extern \"asm\"`, got: {errs:?}"
    );
}

#[test]
fn issue168_array_value_equality_and_non_scalar_rejection() {
    let ok_src = r#"
        static mut M: [u8; 4] = [0x42u8, 0x38u8, 0x38u8, 0x54u8];
        static mut BIG_A: [u8; 16];
        static mut BIG_B: [u8; 16];
        pub fn check_lit() -> bool {
            M == [0x42u8, 0x38u8, 0x38u8, 0x54u8]
        }
        pub fn check_cond() -> u8 {
            if M != [0x42u8, 0x38u8, 0x38u8, 0x54u8] { 0u8 } else { 1u8 }
        }
        pub fn check_big() -> bool {
            BIG_A == BIG_B
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("array equality should compile");
    aun_ir::verify::verify_program(&prog).expect("IR must verify");

    for bad in [
        "struct S { a: u8 } static mut A: S; static mut B: S; pub fn f() -> bool { A == B }",
        "static mut A: [u8; 4]; static mut B: [u8; 4]; pub fn f() -> bool { A < B }",
        "struct S { a: u8 } static mut A: [S; 2]; static mut B: [S; 2]; pub fn f() -> bool { A == B }",
        "pub fn f(a: &const [u8], b: &const [u8]) -> bool { a == b }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected binary-op rejection for: {bad}"
        );
    }
}

#[test]
fn issue115_subslice_syntax_bounds_and_mutability() {
    let ok_src = r#"
        const MSG: [u8; 8] = [72u8, 69u8, 76u8, 76u8, 79u8, 33u8, 33u8, 0u8];
        static mut BUF: [u8; 6];

        fn sum(s: &const [u8]) -> u16 {
            let mut acc: u16 = 0u16;
            let n: u16 = s.len();
            for i in 0u16..n { acc = acc +% (s[i] as u16); }
            acc
        }

        fn fill(s: &mut [u8], v: u8) {
            let n: u16 = s.len();
            for i in 0u16..n { s[i] = v; }
        }

        pub fn run(a: u8, b: u8) -> u16 {
            let s0: &const [u8] = &MSG[2..5];
            let s1: &const [u8] = &MSG[2u16..=4u16];
            let s2: &const [u8] = &MSG[2..];
            let s3: &const [u8] = &MSG[..5];
            let s4: &const [u8] = &MSG[..];
            let s5: &const [u8] = &s0[1..3];
            let s6: &const [u8] = &MSG[a..b];
            fill(&mut BUF[1..4], 7u8);
            sum(s0) +% sum(s1) +% sum(s2) +% sum(s3) +% sum(s4) +% sum(s5) +% sum(s6)
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("valid sub-slices should compile");
    aun_ir::verify::verify_program(&prog).expect("IR must verify");

    for bad in [
        "const M: [u8; 4] = [1u8, 2u8, 3u8, 4u8]; pub fn f() -> &const [u8] { &M[3..2] }",
        "const M: [u8; 4] = [1u8, 2u8, 3u8, 4u8]; pub fn f() -> &const [u8] { &M[0..5] }",
        "const M: [u8; 4] = [1u8, 2u8, 3u8, 4u8]; pub fn f() -> &const [u8] { &M[0..=4] }",
        "const M: [u8; 4] = [1u8, 2u8, 3u8, 4u8]; pub fn f() { let _x = &mut M[0..2]; }",
        "const M: [u8; 4] = [1u8, 2u8, 3u8, 4u8]; pub fn f() { let _x = M[0..2]; }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected sub-slice error for: {bad}"
        );
    }
}

#[test]
fn issue167_fixed_addr_accepts_const_expressions() {
    let ok_src = r#"
        pub const DISK_TOC_BUF_ADDR: u16 = 0xC000u16;
        const OFFSET: u16 = 0x0100u16;

        pub static mut DISK_TOC: [u8; 4] @ DISK_TOC_BUF_ADDR;
        pub static mut NEXT_BUF: [u8; 4] @ (DISK_TOC_BUF_ADDR + OFFSET);
        static mut INLINE_ADD: u8 @ DISK_TOC_BUF_ADDR + 0x200u16;

        extern "asm" {
            fn _scene_entry() @ DISK_TOC_BUF_ADDR;
        }

        pub fn touch() -> u8 {
            DISK_TOC[0] +% NEXT_BUF[0] +% INLINE_ADD
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("const fixed_addr should compile");
    assert_eq!(prog.globals[0].fixed_addr, Some(0xC000));
    assert_eq!(prog.globals[1].fixed_addr, Some(0xC100));
    assert_eq!(prog.globals[2].fixed_addr, Some(0xC200));
    assert_eq!(prog.externs[0].fixed_addr, Some(0xC000));

    for bad in [
        "static mut X: u8 @ 0x10000;",
        "const BIG: u32 = 0x10000u32; static mut X: u8 @ BIG;",
        "static mut Y: u16 = 0xC000u16; static mut X: u8 @ Y;",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected fixed_addr error for: {bad}"
        );
    }
}

#[test]
fn issue174_pub_crate_separates_module_visibility_from_linker_export() {
    let src = r#"
        mod shared {
            #[inline]
            pub(crate) fn helper(x: u8) -> u8 {
                x +% 1u8
            }
            pub(crate) static mut SHARED_RAM: u8 = 0u8;
        }
        use shared::*;

        #[inline]
        pub(crate) fn root_internal_helper(x: u8) -> u8 {
            helper(x) +% SHARED_RAM
        }

        pub(crate) static mut ROOT_INTERNAL_RAM: u8 = 0u8;

        pub fn exported_entry(x: u8) -> u8 {
            ROOT_INTERNAL_RAM = root_internal_helper(x);
            ROOT_INTERNAL_RAM
        }
    "#;
    let prog = crate::compile_str(0, src).expect("pub(crate) should compile");
    let root_helper = prog
        .functions
        .iter()
        .find(|f| f.name == "root_internal_helper")
        .unwrap();
    assert!(
        !root_helper.is_pub,
        "pub(crate) fn at root must not be marked linker-exported"
    );
    let mod_helper = prog
        .functions
        .iter()
        .find(|f| f.name == "shared__helper")
        .unwrap();
    assert!(!mod_helper.is_pub);
    let exported = prog
        .functions
        .iter()
        .find(|f| f.name == "exported_entry")
        .unwrap();
    assert!(exported.is_pub);
    let root_ram = prog
        .globals
        .iter()
        .find(|g| g.name == "ROOT_INTERNAL_RAM")
        .unwrap();
    assert!(
        !root_ram.is_pub,
        "pub(crate) static at root must not be marked linker-exported"
    );
}

#[test]
fn issue169_typed_fn_ptr_and_volatile_ref_typecheck() {
    let src = r#"
        #[stack(16)]
        #[wcet(200T)]
        type SfxPlayFn = extern "asm" fn(id: u8 in A) clobbers(AF, BC, DE, HL);
        type ReadByteFn = extern "asm" fn(p: &u8 in HL) -> u8 in A clobbers(AF, BC, DE, HL);
        type VolatileU8Ptr = &volatile u8;
        type VolatileMutU8Ptr = &mut volatile u8;

        struct Api {
            sfx_play: SfxPlayFn,
            read_byte: ReadByteFn,
            vblank: VolatileU8Ptr,
            ctrl: VolatileMutU8Ptr,
        }

        volatile static mut VBLANK_FLAG: u8 = 0u8;
        volatile static mut CTRL_REG: u8 = 0u8;

        extern "asm" {
            fn rom_sfx(id: u8 in A) @ 0x8000 clobbers(AF, HL);
        }

        fn read_u8_impl(p: &u8) -> u8 {
            *p
        }

        pub fn use_api(api: &Api, b: &u8) -> u8 {
            api.sfx_play(3u8);
            let f: SfxPlayFn = api.sfx_play;
            f(4u8);
            let _a: u16 = f.addr();
            let _va: u16 = api.vblank.addr();
            api.ctrl.write(0x55u8);
            api.read_byte(b) +% api.vblank.read()
        }

        pub fn build_api() -> Api {
            let raw_fn: SfxPlayFn = unsafe { SfxPlayFn::from_raw(0x8000u16) };
            let _ = raw_fn;
            let raw_vp: VolatileU8Ptr = unsafe { VolatileU8Ptr::from_raw(0xF000u16) };
            let _ = raw_vp;
            Api {
                sfx_play: rom_sfx,
                read_byte: read_u8_impl,
                vblank: &VBLANK_FLAG,
                ctrl: &mut CTRL_REG,
            }
        }
    "#;
    let prog = crate::compile_str(0, src).expect("typed fn ptr & volatile ref should compile");
    let api_struct = prog.structs.iter().find(|s| s.name == "Api").unwrap();
    assert_eq!(
        api_struct.size, 8,
        "each FnPtr / VolatileRef field is 2 bytes"
    );
    assert!(
        prog.fn_ptr_sigs
            .iter()
            .any(|s| s.stack_bytes == Some(16) && s.wcet_tstates == Some(200)),
        "#[stack] and #[wcet] must attach to FnPtr signature"
    );

    // Reject from_raw outside unsafe.
    let err_from_raw = crate::compile_str(
        0,
        r#"
            type F = extern "asm" fn() clobbers(AF, BC, DE, HL);
            pub fn bad() -> F { F::from_raw(0x1000u16) }
        "#,
    )
    .expect_err("from_raw without unsafe must fail");
    assert!(err_from_raw.iter().any(|e| e.message.contains("unsafe")));

    // Reject writing through immutable &volatile u8.
    let err_imm_write = crate::compile_str(
        0,
        r#"
            volatile static mut V: u8 = 0u8;
            pub fn bad() {
                let p: &volatile u8 = &V;
                p.write(1u8);
            }
        "#,
    )
    .expect_err("immutable &volatile .write() must fail");
    assert!(
        err_imm_write
            .iter()
            .any(|e| e.message.contains("immutable"))
    );

    // Reject clobbers mismatch when coercing extern "asm" fn to narrower FnPtr.
    let err_clob = crate::compile_str(
        0,
        r#"
            type NarrowFn = extern "asm" fn(x: u8 in A) clobbers(AF);
            extern "asm" {
                fn wide_fn(x: u8 in A) @ 0x8000 clobbers(AF, BC, DE, HL);
            }
            pub fn bad() -> NarrowFn { wide_fn }
        "#,
    )
    .expect_err("wider clobbers must be rejected");
    assert!(err_clob.iter().any(|e| e.message.contains("clobbers")));
}

#[test]
fn issue114_fixed_mul_hook_and_rounding_attr_validation() {
    let src = r#"
        extern "asm" {
            #[fixed_mul(q8_8)]
            #[wcet(120T)]
            fn fmul_q88(a: q8_8 in HL, b: q8_8 in DE) -> q8_8 in HL clobbers(AF, BC, DE, HL);
        }

        pub fn use_hook(a: q8_8, b: q8_8) -> q8_8 {
            a *% b
        }

        #[fixed_rounding(trunc)]
        pub fn use_trunc(a: q10_6, b: q10_6) -> q10_6 {
            a *% b
        }
    "#;
    let prog = crate::compile_str(0, src).expect("fixed_mul and fixed_rounding should compile");
    let hook_fn = prog
        .functions
        .iter()
        .find(|f| f.name == "use_hook")
        .unwrap();
    assert!(
        hook_fn.blocks.iter().any(|b| b
            .insts
            .iter()
            .any(|i| matches!(i, aun_ir::IrInst::ExternCall { extern_fn: 0, .. }))),
        "q8_8 multiply must lower to ExternCall when #[fixed_mul(q8_8)] is bound"
    );
    let trunc_fn = prog
        .functions
        .iter()
        .find(|f| f.name == "use_trunc")
        .unwrap();
    assert!(
        trunc_fn
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| matches!(
                i,
                aun_ir::IrInst::BinOp {
                    op: aun_ir::IrBinOp::MulFixedTrunc,
                    ..
                }
            ))),
        "#[fixed_rounding(trunc)] must emit MulFixedTrunc"
    );

    // Reject mismatched signature on #[fixed_mul(q8_8)].
    let err_sig = crate::compile_str(
        0,
        r#"
            extern "asm" {
                #[fixed_mul(q8_8)]
                fn bad_mul(a: u16 in HL, b: u16 in DE) -> u16 in HL;
            }
        "#,
    )
    .expect_err("signature mismatch must be rejected");
    assert!(err_sig.iter().any(|e| e.message.contains("fixed_mul")));

    // Reject invalid rounding mode.
    let err_mode = crate::compile_str(
        0,
        r#"
            #[fixed_rounding(ceil)]
            pub fn bad(a: q8_8, b: q8_8) -> q8_8 { a *% b }
        "#,
    )
    .expect_err("unknown rounding mode must fail");
    assert!(
        err_mode
            .iter()
            .any(|e| e.message.contains("fixed_rounding"))
    );
}

#[test]
fn issue130_reentrant_max_depth_validation_and_enforcement() {
    let ok = crate::compile_str(
        0,
        r#"
            #[reentrant(max_depth = 4)]
            pub fn bounded(n: u8) -> u8 {
                if !recursion_budget_ok() {
                    return 0xFFu8;
                }
                if n == 0u8 {
                    return 0u8;
                }
                bounded(n -% 1u8)
            }

            #[reentrant(max_depth = 4)]
            pub fn unenforced(n: u8) -> u8 {
                if n == 0u8 {
                    return 0u8;
                }
                unenforced(n -% 1u8)
            }
        "#,
    )
    .expect("valid #[reentrant(max_depth = N)] should compile");
    let f_bounded = ok.functions.iter().find(|f| f.name == "bounded").unwrap();
    let b_bounded = f_bounded.reentrant_budget.expect("bounded budget");
    assert_eq!(b_bounded.max_depth, 4);
    assert!(b_bounded.enforced, "entry guard must mark budget enforced");

    let f_unenforced = ok
        .functions
        .iter()
        .find(|f| f.name == "unenforced")
        .unwrap();
    let b_unenforced = f_unenforced.reentrant_budget.expect("unenforced budget");
    assert_eq!(b_unenforced.max_depth, 4);
    assert!(
        !b_unenforced.enforced,
        "missing entry guard must stay unenforced"
    );

    for bad in [
        "#[reentrant(max_depth = 0)] fn f() {}",
        "#[reentrant(max_depth = 300)] fn f() {}",
        "fn f() -> bool { recursion_budget_ok() }",
        "#[reentrant] fn f() -> bool { recursion_budget_ok() }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected error for: {bad}"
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
fn issue107_unknown_target_arch_is_rejected() {
    let bad = r#"
        target custom : riscv {
            space Ram @ 0x0000..0xFFFF;
        }
        pub fn main() {}
    "#;
    let errs = crate::compile_str(0, bad).expect_err("unknown explicit ISA must be rejected");
    assert!(
        errs.iter()
            .any(|d| d.message.contains("unknown target architecture")),
        "unexpected diagnostics: {errs:?}"
    );
}

#[test]
fn target_cpu_variant_syntax_and_deprecated_aliases() {
    let nes = r#"
        target famicom : mos6502(rp2a03) {
            space ZeroPage @ 0x0000..0x00FF;
            stack HwStack  @ 0x0100..0x01FF;
            space Ram      @ 0x0200..0x07FF;
        }
        pub fn main() {
            #[space(ZeroPage)]
            let mut x: u8 = 1u8;
            x = x +% 1u8;
        }
    "#;
    let prog = crate::compile_str(0, nes).expect("mos6502(rp2a03) must compile");
    let cpu = prog.target.as_ref().unwrap().resolved_cpu().unwrap();
    assert_eq!(
        cpu,
        aun_ir::TargetCpu::Mos6502(aun_ir::Mos6502Variant::Rp2a03)
    );

    let ch559_new = r#"
        target board : mcs51(ch559) {
            space Data @ 0x0000..0x007F;
        }
        pub fn main() {}
    "#;
    let prog = crate::compile_str(0, ch559_new).expect("mcs51(ch559) must compile");
    assert_eq!(
        prog.target.as_ref().unwrap().resolved_cpu().unwrap(),
        aun_ir::TargetCpu::Mcs51(aun_ir::Mcs51Variant::Ch559)
    );

    let ch559_old = r#"
        target board : ch559 {
            space Data @ 0x0000..0x007F;
        }
        pub fn main() {}
    "#;
    let errs = crate::compile_str(0, ch559_old).expect_err("unknown ch559 must error");
    assert!(
        errs.iter()
            .any(|d| d.message.contains("unknown target architecture")),
        "unexpected diagnostics: {errs:?}"
    );

    let old_8051 = r#"
        target board : 8051 {
            space Data @ 0x0000..0x007F;
        }
        pub fn main() {}
    "#;
    let errs = crate::compile_str(0, old_8051).expect_err("unknown 8051 must error");
    assert!(
        errs.iter()
            .any(|d| d.message.contains("unknown target architecture")),
        "unexpected diagnostics: {errs:?}"
    );

    let bad_var = r#"
        target board : mos6502(unknown_cpu) {
            space Ram @ 0x0200..0x07FF;
        }
        pub fn main() {}
    "#;
    let errs = crate::compile_str(0, bad_var).expect_err("unknown variant must error");
    assert!(
        errs.iter()
            .any(|d| d.message.contains("unknown mos6502 variant")),
        "unexpected diagnostics: {errs:?}"
    );
}

#[test]
fn issue190_hot_attribute_and_likely_unlikely_branch_hints() {
    let src = r#"
        #[hot]
        pub fn fast_entry(x: u8) -> u8 {
            let b: bool = likely(x > 0u8);
            if unlikely(x == 0u8) {
                return 99u8;
            }
            if likely(b) {
                return x +% 1u8;
            }
            0u8
        }
    "#;
    let prog = crate::compile_str(0, src).expect("front compile #190");
    let f = prog
        .functions
        .iter()
        .find(|f| f.name == "fast_entry")
        .unwrap();
    assert!(f.is_hot, "expected #[hot] to set IrFunction::is_hot");
    assert!(
        f.branch_hints.values().any(|&h| h == BranchHint::Unlikely),
        "expected Unlikely branch hint: {:?}",
        f.branch_hints
    );
    assert!(
        f.branch_hints.values().any(|&h| h == BranchHint::Likely),
        "expected Likely branch hint: {:?}",
        f.branch_hints
    );

    for bad in [
        "#[hot] #[cold] pub fn both() {}",
        "#[hot(1)] pub fn with_arg() {}",
        "pub fn bad_arg(x: u8) -> bool { likely(x) }",
        "pub fn bad_arity() -> bool { unlikely() }",
    ] {
        assert!(
            crate::compile_str(0, bad).is_err(),
            "expected error for invalid #190 syntax: {bad}"
        );
    }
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
fn issue238_preserves_ranged_type_bounds_on_machine_and_struct_field_reads() {
    let ok = r#"
        fn digital_write(port: u8 in 0..=4, pin: u8 in 0..=7, duty: u8 in 0..=100) -> u8 {
            port +% pin +% duty
        }
        struct PinCfg {
            port: u8 in 0..=4,
            pin: u8 in 0..=7,
        }
        machine LedCtrl {
            port: u8 in 0..=4,
            pin: u8 in 0..=7,
            state Off;
            state On {
                duty: u8 in 0..=100,
            }
            on Off {
                fn drive(&self) -> u8 {
                    digital_write(self.port, self.pin, 0u8)
                }
            }
            on On {
                fn drive(&self) -> u8 {
                    digital_write(self.port, self.pin, self.duty)
                }
            }
        }
        pub fn main() -> u8 {
            let mut led: LedCtrl = LedCtrl::new();
            let a = led.drive();
            let b = digital_write(led.port, led.pin, 50u8);
            let cfg = PinCfg { port: 2u8, pin: 5u8 };
            let c = digital_write(cfg.port, cfg.pin, 100u8);
            a +% b +% c
        }
    "#;
    crate::compile_str(0, ok).expect("ranged machine/struct field reads must preserve bounds");

    // Negative check: `self.pin` (0..=7) must still be rejected where `0..=4` is required.
    let bad = r#"
        fn needs_port(p: u8 in 0..=4) -> u8 { p }
        machine LedCtrl {
            pin: u8 in 0..=7,
            state Off;
            on Off {
                fn bad(&self) -> u8 { needs_port(self.pin) }
            }
        }
        pub fn main() -> u8 {
            let led: LedCtrl = LedCtrl::new();
            led.bad()
        }
    "#;
    let errs = crate::compile_str(0, bad).expect_err("0..=7 must not satisfy 0..=4");
    assert!(
        errs.iter().any(|d| d
            .message
            .contains("is not proven within required range 0..=4")),
        "unexpected diagnostics: {errs:?}"
    );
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
fn issue242_enum_from_u8_checked_saturating_casts_and_bits_struct_enum_fields() {
    let ok = r#"
        enum I2cEventKind : u8 {
            Start = 0,
            Data = 1,
            Stop = 2,
        }
        enum SparseCode : u8 {
            Ack = 1,
            Nack = 4,
            Err = 9,
        }
        #[bits]
        struct I2cEvent {
            payload: u8,
            kind: I2cEventKind,
        }
        pub fn test_conversions(raw: u8) -> u8 {
            let k1: I2cEventKind = I2cEventKind::from_u8(raw);
            let k2: I2cEventKind = raw as! I2cEventKind;
            let k3: I2cEventKind = raw as| I2cEventKind;
            let s1: SparseCode = SparseCode::from_u8(raw);
            let mut ev = I2cEvent { payload: 0x5Au8, kind: k1 };
            ev.kind = k2;
            (ev.payload +% (ev.kind as u8) +% (k3 as u8) +% (s1 as u8))
        }
    "#;
    crate::compile_str(0, ok)
        .expect("Enum::from_u8, as!/as| enum casts, and #[bits] enum fields must compile");

    // Reject `as|` on non-contiguous enum.
    let bad_sat = r#"
        enum SparseCode : u8 { Ack = 1, Nack = 4 }
        pub fn bad(x: u8) -> SparseCode { x as| SparseCode }
    "#;
    let errs = crate::compile_str(0, bad_sat).expect_err("as| on sparse enum must fail");
    assert!(
        errs.iter()
            .any(|d| d.message.contains("contiguous enum discriminants")),
        "unexpected diagnostics: {errs:?}"
    );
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
fn issue268_infers_for_loop_and_conjunction_if_ranges() {
    let ok = r#"
        fn render_voice(v: u8 in 0..=15) -> i16 {
            v as i16
        }

        fn signed_voice(v: i8 in -4..=3) -> i16 {
            v as i16
        }

        pub fn render(offset: u16) -> i16 {
            let mut sum: i16 = 0i16;
            for v in 0u8..16u8 {
                sum = sum +% render_voice(v);
            }
            for v in 0u8..=15u8 {
                sum = sum +% render_voice(v);
            }
            for v in -4i8..4i8 {
                sum = sum +% signed_voice(v);
            }
            if offset >= 0x100u16 && offset <= 0x1FFu16 {
                let idx: u16 in 0..=15 = (offset -% 0x100u16) >> 4u16;
                sum = sum +% render_voice(idx as! u8 in 0..=15);
            }
            sum
        }
    "#;
    crate::compile_str(0, ok).expect("for-loop and &&-if constant bounds must infer ranges");

    // Out-of-bounds loop end must still fail range check.
    let bad = r#"
        fn render_voice(v: u8 in 0..=15) -> i16 { v as i16 }
        pub fn render() -> i16 {
            let mut sum: i16 = 0i16;
            for v in 0u8..17u8 {
                sum = sum +% render_voice(v);
            }
            sum
        }
    "#;
    let errs = crate::compile_str(0, bad).expect_err("0u8..17u8 (0..=16) must not fit 0..=15");
    assert!(
        errs.iter().any(|d| d
            .message
            .contains("value range 0..=16 is not proven within required range 0..=15")),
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
