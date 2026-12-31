//! Enum values, their proofs, and `match`.

use super::*;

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
fn issue703_private_struct_array_bits_enum_drops_invalid_enum_trap() {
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
    let mut p = crate::compile_str(0, src).unwrap();
    aun_ir::opt::optimize_program(&mut p);
    aun_ir::verify::verify_program(&p).unwrap();
    let f = p.functions.iter().find(|f| f.name == "step").unwrap();
    let traps = f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(
            i,
            aun_ir::IrInst::Panic {
                code: aun_ir::PanicCode::InvalidEnum,
                ..
            }
        )
    });
    assert!(!traps, "step kept InvalidEnum trap:\n{f:#?}");
}
