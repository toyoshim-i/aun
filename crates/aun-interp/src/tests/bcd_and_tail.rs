use super::*;

#[cfg(test)]
mod bcd_tests {
    use super::*;
    const SOURCE: &str = r#"
    const LARGE:bcd<16>=9999999999999999 as bcd<16>;
    const SMALL:bcd<3>=LARGE as bcd<3>;
    const BINARY:u16=SMALL as u16;
    const NESTED:bcd<3>=(12345 as bcd<5>) as bcd<3>;
    static mut G:bcd<3>=999 as bcd<3>;
    fn copy(v:bcd<3>)->bcd<3>{v+%1}
    #[test] fn arithmetic(){
        let a:bcd<3>=999; let b:bcd<3>=1;
        assert!((a+%b) as u16==0u16);
        assert!((b-%a) as u16==2u16);
        assert!((a+|b) as u16==999u16);
        assert!((b-|a) as u16==0u16);
        assert!(a>b); assert!(a==a);assert!(b<=a);
        let c:bcd<3>=copy(a);assert!(c as u16==0u16);assert!(a as u16==999u16);
        G=G+%b;assert!(G as u16==0u16);
        assert!((LARGE as bcd<3>) as u16==999u16);
        assert!(SMALL as u16==BINARY);assert!(NESTED as u16==345u16);
    }
    #[test] fn shifts(){let a:bcd<3>=123;assert!((a>>1u8) as u16==12u16);assert!((a>>255u8) as u16==0u16);assert!((a<<1u8) as u16==230u16);}
    fn mutate()->bcd<3>{G=2;3 as bcd<3>}
    #[test] fn evaluation_snapshot(){G=1;let sum:bcd<3>=G+mutate();assert!(sum as u8==4u8);}
    #[test] fn direct_destination_aliases(){G=1;G=G+%mutate();assert!(G as u16==4u16);G=999;G=G+|mutate();assert!(G as u16==999u16);let mut a:bcd<3>=500;a=a+%a;assert!(a as u16==0u16);}
    #[test] fn conversion(){
        let n:i16=32768u16 as i16;let a:bcd<5>=n as bcd<5>;assert!(a as u32==67232u32);
        let n:u32=4294967295u32;let a:bcd<16>=n as bcd<16>;assert!(a as u32==n);
        let a:bcd<5>=65537;assert!(a as u16==1u16);
        let a:bcd<3>=123;assert!(a.digit(0u8)==3u8);assert!(a.digit(2u8)==1u8);assert!(a.digit(3u8)==0u8);
        let mut text:[u8;3]=[0u8;3];a.to_ascii(&mut text);assert!(text[0u8]==49u8);assert!(text[1u8]==50u8);assert!(text[2u8]==51u8);
    }
"#;
    #[test]
    fn bcd_host_and_portable() {
        let raw = aun_front::compile_str(0, SOURCE).unwrap_or_else(|e| panic!("{e:#?}"));
        for portable in [false, true] {
            for optimize in [false, true] {
                let mut p = raw.clone();
                if portable {
                    aun_ir::bcd::lower_portable(&mut p);
                }
                if optimize {
                    let cfg = aun_ir::opt::OptConfig {
                        keep_test_roots: true,
                        ..Default::default()
                    };
                    aun_ir::opt::optimize_program_with_config(&mut p, &cfg);
                }
                aun_ir::verify::verify_program(&p).unwrap();
                let mut i = Interpreter::new();
                i.check_overflow = false;
                for (name, result) in i.run_tests(&p) {
                    assert_eq!(
                        result,
                        TestOutcome::Passed,
                        "{name}: portable={portable} optimize={optimize}"
                    );
                }
            }
        }
    }
    #[test]
    fn bcd_checked_overflow_and_validity() {
        let src = r#"
    #[test] #[should_panic(Overflow)] fn add(){let a:bcd<3>=999;let b:bcd<3>=1;let c:bcd<3>=a+b;}
    #[test] #[should_panic(Overflow)] fn sub(){let a:bcd<3>=0;let b:bcd<3>=1;let c:bcd<3>=a-b;}
    #[test] #[should_panic(Overflow)] fn shift(){let a:bcd<3>=123;let c:bcd<3>=a<<1u8;}
    #[test] #[should_panic(InvalidBcd)] fn invalid(){let raw:[u8;2]=[250u8,0u8];let a:bcd<3>=bcd<3>::from(&raw);let v:u16=a as u16;}
    #[test] #[should_panic(InvalidBcd)] fn padding(){let raw:[u8;2]=[1u8,16u8];let a:bcd<3>=bcd<3>::from(&raw);let v:u16=a as u16;}
    "#;
        let p = aun_front::compile_str(0, src).unwrap_or_else(|e| panic!("{e:#?}"));
        for (name, result) in Interpreter::new().run_tests(&p) {
            assert_eq!(result, TestOutcome::Passed, "{name}");
        }
    }
}

#[cfg(test)]
mod bcd_width_tests {
    use super::*;
    #[test]
    fn bcd_all_widths_and_shift_boundaries() {
        for digits in 1..=16u8 {
            let modulus = aun_ir::bcd::modulus(digits);
            let mut src = format!(
                "struct Pair{{a:bcd<{digits}>,b:bcd<{digits}>}} fn copy(v:bcd<{digits}>)->bcd<{digits}>{{v}} #[test] fn all(){{let a:bcd<{digits}>={} as bcd<{digits}>;let one:bcd<{digits}>=1;assert!((a+%one) as u32==0u32);assert!((one-%a) as u32==2u32);let mut pair:Pair=Pair{{a:a,b:one}};pair.a=copy(pair.b);pair.a+=one;assert!(pair.a as u8==2u8);let array:[bcd<{digits}>;2]=[a,one];assert!(array[1u8] as u8==1u8);",
                modulus - 1
            );
            for count in [0, 1, 2, 3, digits, digits + 1, 255] {
                let a = modulus - 1;
                let expected = if count >= digits {
                    0
                } else {
                    a / 10u64.pow(u32::from(count))
                };
                let left = if count >= digits {
                    0
                } else {
                    (u128::from(a) * 10u128.pow(u32::from(count)) % u128::from(modulus)) as u64
                };
                src.push_str(&format!("assert!((a>>{count}u8)==({expected} as bcd<{digits}>));assert!((a<<{count}u8)==({left} as bcd<{digits}>));let count:u8={count}u8;assert!((a>>count)==({expected} as bcd<{digits}>));assert!((a<<count)==({left} as bcd<{digits}>));"));
            }
            src.push('}');
            let raw = aun_front::compile_str(0, &src)
                .unwrap_or_else(|e| panic!("digits={digits}: {e:#?}"));
            for portable in [false, true] {
                let mut p = raw.clone();
                if portable {
                    aun_ir::bcd::lower_portable(&mut p);
                }
                let cfg = aun_ir::opt::OptConfig {
                    keep_test_roots: true,
                    ..Default::default()
                };
                aun_ir::opt::optimize_program_with_config(&mut p, &cfg);
                aun_ir::verify::verify_program(&p).unwrap();
                let mut interp = Interpreter::new();
                interp.check_overflow = false;
                for (name, res) in interp.run_tests(&p) {
                    assert_eq!(
                        res,
                        TestOutcome::Passed,
                        "{name} digits={digits} portable={portable}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod bcd_iteration_tests {
    use super::*;
    #[test]
    fn bcd_digit_iteration_widths_order_and_snapshot() {
        for n in 1u8..=16 {
            let text: String = (0..n)
                .map(|i| char::from(b'0' + (i * 3 + 1) % 10))
                .collect();
            let digits = text
                .chars()
                .map(|c| format!("{}u8", c.to_digit(10).unwrap()))
                .collect::<Vec<_>>()
                .join(",");
            let src = format!(
                r#"
            #[test] fn run(){{
                let value:bcd<{n}>={text};let expected:[u8;{n}]=[{digits}];
                let mut i:u8=0u8;for d in value.digits_msd(){{assert!(d==expected[i]);i=i+%1u8;}}assert!(i=={n}u8);
                let mut i:u8={n}u8;for d in (&value).digits_lsd(){{i=i-%1u8;assert!(d==expected[i]);}}assert!(i==0u8);
                let zero:bcd<{n}>=0;let mut count:u8=0u8;for d in zero.digits_msd_padded(){{assert!(d==0u8);count=count+%1u8;}}assert!(count=={n}u8);
            }}
        "#
            );
            let raw = aun_front::compile_str(0, &src).unwrap_or_else(|e| panic!("{e:#?}"));
            for optimize in [false, true] {
                let mut p = raw.clone();
                if optimize {
                    let cfg = aun_ir::opt::OptConfig {
                        keep_test_roots: true,
                        ..Default::default()
                    };
                    aun_ir::opt::optimize_program_with_config(&mut p, &cfg);
                }
                aun_ir::verify::verify_program(&p).unwrap();
                for (name, result) in Interpreter::new().run_tests(&p) {
                    assert_eq!(
                        result,
                        TestOutcome::Passed,
                        "width={n} optimize={optimize} {name}"
                    );
                }
            }
        }
        let src = r#"
        static mut G:bcd<5>=12345;static mut CALLS:u8;
        fn get()->bcd<5>{CALLS=CALLS+%1u8;G}
        #[test] fn flow(){
            let mut result:u32=0u32;
            for d in get().digits_lsd(){G=0;result=result*%10u32+%(d as u32);}
            assert!(result==54321u32);assert!(CALLS==1u8);
            let value:bcd<5>=12345;let mut result:u16=0u16;
            for d in value.digits_msd(){if d==2u8{continue;}if d==5u8{break;}result=result*%10u16+%(d as u16);}
            assert!(result==134u16);
            let padded:bcd<8>=123;let mut count:u8=0u8;for d in padded.digits_lsd(){count=count+%1u8;}assert!(count==3u8);
            let mut count:u8=0u8;for d in padded.digits_msd_padded(){count=count+%1u8;}assert!(count==8u8);
            let zero:bcd<8>=0;let mut count:u8=0u8;for d in zero.digits_msd(){assert!(d==0u8);count=count+%1u8;}assert!(count==1u8);
            let small:bcd<2>=12;let mut sum:u8=0u8;for d in small.digits_msd(){for d in small.digits_lsd(){sum=sum+%d;}}assert!(sum==6u8);
        }
        #[test] #[should_panic(InvalidBcd)] fn invalid(){let raw:[u8;3]=[69u8,35u8,16u8];let value:bcd<5>=bcd<5>::from(&raw);for d in value.digits_lsd(){break;}}
    "#;
        let mut p = aun_front::compile_str(0, src).unwrap_or_else(|e| panic!("{e:#?}"));
        let cfg = aun_ir::opt::OptConfig {
            keep_test_roots: true,
            ..Default::default()
        };
        aun_ir::opt::optimize_program_with_config(&mut p, &cfg);
        let mut interp = Interpreter::new();
        interp.check_overflow = false;
        for (name, result) in interp.run_tests(&p) {
            assert_eq!(result, TestOutcome::Passed, "{name}");
        }
    }
}

#[cfg(test)]
mod bcd_fast_boundary_tests {
    use super::*;
    #[test]
    fn packed_from_checks_all_bytes_once_and_owns_the_result() {
        let src = r#"
        pub fn low(x:u8)->u16{let bytes:[u8;1]=[x];let value:bcd<2>=bcd<2>::from(&bytes);value as u16}
        pub fn top(x:u8)->u16{let bytes:[u8;2]=[0u8,x];let value:bcd<3>=bcd<3>::from(&bytes);value as u16}
        #[test] fn owns(){let mut bytes:[u8;2]=[35u8,1u8];let value:bcd<3>=bcd<3>::from(&bytes);bytes[0u8]=255u8;assert!(value as u16==123u16);}
    "#;
        let raw = aun_front::compile_str(0, src).unwrap();
        for portable in [false, true] {
            let mut p = raw.clone();
            if portable {
                aun_ir::bcd::lower_portable(&mut p);
            }
            let cfg = aun_ir::opt::OptConfig {
                keep_test_roots: true,
                ..Default::default()
            };
            aun_ir::opt::optimize_program_with_config(&mut p, &cfg);
            for (name, result) in Interpreter::new().run_tests(&p) {
                assert_eq!(result, TestOutcome::Passed, "{name}");
            }
            for byte in 0..=255u8 {
                for (name, valid, expected) in [
                    (
                        "low",
                        byte & 15 <= 9 && byte >> 4 <= 9,
                        u16::from(byte >> 4) * 10 + u16::from(byte & 15),
                    ),
                    ("top", byte <= 9, u16::from(byte) * 100),
                ] {
                    let fid = p.functions.iter().find(|f| f.name == name).unwrap().id;
                    let result = Interpreter::new().exec_function(&p, fid, &[i64::from(byte)]);
                    if valid {
                        assert_eq!(result.unwrap(), Some(i64::from(expected)));
                    } else {
                        assert_eq!(result.unwrap_err().code, PanicCode::InvalidBcd);
                    }
                }
            }
        }
    }
    #[test]
    fn numeric_conversion_portable_signed_boundaries_all_precisions() {
        for n in 1..=16u8 {
            let mut src = String::new();
            for ty in ["i8", "u8", "i16", "u16", "i32", "u32"] {
                src.push_str(&format!("pub fn cv_{ty}(x:{ty})->u32{{let value:bcd<{n}>=x as bcd<{n}>;{}value as u32}}",if n%2==1{format!("assert!(unsafe {{ mem_read_u8(addr_of(value)+%{}u16) }}<=9u8);",n/2)}else{String::new()}));
            }
            let raw = aun_front::compile_str(0, &src).unwrap();
            for portable in [false, true] {
                let mut p = raw.clone();
                if portable {
                    aun_ir::bcd::lower_portable(&mut p);
                }
                aun_ir::opt::optimize_program(&mut p);
                aun_ir::verify::verify_program(&p).unwrap();
                for ty in ["i8", "u8", "i16", "u16", "i32", "u32"] {
                    let fid = p
                        .functions
                        .iter()
                        .find(|f| f.name == format!("cv_{ty}"))
                        .unwrap()
                        .id;
                    for bits in [
                        0u32,
                        1,
                        127,
                        128,
                        255,
                        32767,
                        32768,
                        65535,
                        0x7fff_ffff,
                        0x8000_0000,
                        u32::MAX,
                    ] {
                        let value = match ty {
                            "i8" => bits as i8 as i64,
                            "u8" => bits as u8 as i64,
                            "i16" => bits as i16 as i64,
                            "u16" => bits as u16 as i64,
                            "i32" => bits as i32 as i64,
                            _ => i64::from(bits),
                        };
                        let mut interp = Interpreter::new();
                        interp.check_overflow = false;
                        let result = interp.exec_function(&p, fid, &[value]).unwrap();
                        assert_eq!(
                            result,
                            Some(i64::from(
                                value.rem_euclid(aun_ir::bcd::modulus(n) as i64) as u32
                            )),
                            "{ty} n={n} portable={portable} value={value}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn issue105_machine_new_runs_parent_on_enter_top_down() {
        let src = r#"
        static mut LOG: u16;
        machine M {
            state Busy {
                y: u8,
                state Working { z: u8 };
                initial Working;
            };
            initial Busy;
            transitions {}
            on Busy { fn on_enter(&mut self) { LOG = LOG *% 10u16 +% 7u16; } }
            on Busy::Working { fn on_enter(&mut self) { LOG = LOG *% 10u16 +% 8u16; } }
        }
        #[test]
        fn new_runs_parents_first() {
            LOG = 0u16;
            let _m = M::new();
            assert!(LOG == 78u16);
        }
    "#;
        let prog = aun_front::compile_str(0, src).expect("front compile");
        let results = Interpreter::new().run_tests(&prog);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
    }

    #[test]
    fn phase3_struct_defaults_update_and_zero_on_enter_interp() {
        let src = r#"
        enum Mode: u8 { Normal = 2, Hard = 5 }

        #[bits]
        struct Flags {
            active: bool = true,
            vol: u8 in 0..=7 = 4u8,
        }

        struct Pair { a: u8 = 1u8, b: u8 = 2u8, c: u8 = 3u8 }

        struct StageState {
            mode: Mode,
            hp: u8 = 7u8,
            flags: Flags,
            buf: [u8; 16],
        }

        machine Game {
            state A {};
            state B {
                #[zero_on_enter]
                static mut S: StageState;
            };
            initial A;
            transitions { A -> B; B -> A; }
            on A { fn go(&mut self) { goto B; } }
            on B {
                fn check(&mut self) -> u8 {
                    let ok: u8 = if S.mode == Mode::Normal && S.hp == 7u8 && S.flags.active && S.flags.vol == 4u8 && S.buf[15u8] == 0u8 { 1u8 } else { 0u8 };
                    S.hp = 99u8;
                    S.buf[15u8] = 88u8;
                    ok
                }
                fn back(&mut self) { goto A; }
            }
        }

        #[test]
        fn test_defaults_update_and_reset() {
            let mut p: Pair = Pair { .. };
            assert!(p.a == 1u8 && p.b == 2u8 && p.c == 3u8);
            // Self-update swapping fields must evaluate overrides before writing `p`
            p = Pair { a: p.b, b: p.a, ..p };
            assert!(p.a == 2u8 && p.b == 1u8 && p.c == 3u8);

            let f0 = Flags { .. };
            let f1 = Flags { active: false, ..f0 };
            assert!(!f1.active && f1.vol == 4u8);

            let mut st = StageState { hp: 20u8, .. };
            assert!(st.mode == Mode::Normal && st.hp == 20u8 && st.flags.active && st.flags.vol == 4u8 && st.buf[0u8] == 0u8);
            st.buf[5u8] = 42u8;
            st = StageState { .. };
            assert!(st.hp == 7u8 && st.buf[5u8] == 0u8);

            let mut g = Game::new();
            g.go();
            assert!(g.check() == 1u8);
            g.back();
            g.go();
            // Re-entering B re-applies zero_on_enter + non-zero defaults
            assert!(g.check() == 1u8);
        }
    "#;
        let prog = aun_front::compile_str(0, src).expect("front compile");
        let results = Interpreter::new().run_tests(&prog);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
    }

    #[test]
    fn issue157_high_fixed_addr_does_not_truncate_refs_or_overflow_state_buffers() {
        let src = r#"
        static mut HI: [u8; 16] @ 0xF380u16;
        static mut BUF: [u8; 4096];
        static mut G: M;

        machine M {
            state Boot {};
            state Play {
                state System {
                    #[zero_on_enter]
                    static mut S1_PACK: [u8; 20000];
                };
                state Stage2 {
                    #[zero_on_enter]
                    static mut S2_PACK: [u8; 20000];
                };
                state Stage3 {
                    #[zero_on_enter]
                    static mut S3_PACK: [u8; 20000];
                };
                initial System;
            };
            initial Boot;
            transitions {
                Boot -> Play::System;
                Play::System -> Play::Stage2;
                Play::Stage2 -> Play::Stage3;
            }
            on Boot { fn enter_play(&mut self) { goto Play::System; } }
            on Play::System {
                fn touch(&mut self) { S1_PACK[19999u16] = 11u8; goto Play::Stage2; }
            }
            on Play::Stage2 {
                fn touch2(&mut self) -> u8 {
                    let z: u8 = S2_PACK[19999u16];
                    S2_PACK[19999u16] = 22u8;
                    goto Play::Stage3;
                    z
                }
            }
        }

        fn go() {
            match G {
                Boot(s) => s.goto(Play::System {}),
                Play::System(_) => {},
                Play::Stage2(_) => {},
                Play::Stage3(_) => {},
            }
        }

        #[test]
        fn repro_ref_truncation() {
            HI[0u8] = 7u8;
            BUF[0u8] = 9u8;
            G = M::new();
            go();
            assert!(is_state!(G, M::Play::System));
            assert!(HI[0u8] == 7u8 && BUF[0u8] == 9u8);
        }
    "#;
        let prog = aun_front::compile_str(0, src).expect("front compile");
        let results = Interpreter::new().run_tests(&prog);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
    }

    #[test]
    fn issue168_array_equality_in_aun_test() {
        let src = r#"
        static mut M: [u8; 4] = [0x42u8, 0x38u8, 0x38u8, 0x54u8];
        static mut BIG_A: [u8; 12] = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8];
        static mut BIG_B: [u8; 12] = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8];

        #[test]
        fn test_array_eq() {
            assert!(M == [0x42u8, 0x38u8, 0x38u8, 0x54u8]);
            assert!(M != [0x42u8, 0x38u8, 0x38u8, 0x00u8]);
            assert!(BIG_A == BIG_B);
            M[1] = 0xFFu8;
            assert!(M != [0x42u8, 0x38u8, 0x38u8, 0x54u8]);
            let eq: bool = M == [0x42u8, 0xFFu8, 0x38u8, 0x54u8];
            assert!(eq);
            BIG_B[11] = 99u8;
            assert!(BIG_A != BIG_B);
        }
    "#;
        let prog = aun_front::compile_str(0, src).expect("front compile");
        let results = Interpreter::new().run_tests(&prog);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
    }

    #[test]
    fn issue115_subslice_interp() {
        let src = r#"
        const MSG: [u8; 8] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8, 70u8, 80u8];
        static mut BUF: [u8; 6];

        fn sum(s: &const [u8]) -> u16 {
            let mut acc: u16 = 0u16;
            for i in 0u16..s.len() { acc = acc +% (s[i] as u16); }
            acc
        }

        fn inc_slice(s: &mut [u8]) {
            for i in 0u16..s.len() { s[i] = s[i] +% 1u8; }
        }

        #[test]
        fn test_subslice() {
            assert!(sum(&MSG[2..5]) == 120u16);
            assert!(sum(&MSG[2..=4]) == 120u16);
            assert!(sum(&MSG[..3]) == 60u16);
            assert!(sum(&MSG[6..]) == 150u16);
            let sub: &const [u8] = &MSG[1..6];
            assert!(sum(&sub[1..4]) == 120u16);
            let a: u8 = 2u8;
            let b: u8 = 5u8;
            assert!(sum(&MSG[a..b]) == 120u16);
            inc_slice(&mut BUF[1..4]);
            assert!(BUF[0] == 0u8 && BUF[1] == 1u8 && BUF[3] == 1u8 && BUF[4] == 0u8);
        }
    "#;
        let prog = aun_front::compile_str(0, src).expect("front compile");
        let results = Interpreter::new().run_tests(&prog);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
    }

    #[test]
    fn issue173_struct_lit_keeps_self_field_and_update_in_place() {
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

        #[inline(never)]
        fn update_self_base() {
            R = Relics { hits: 7u8, last: 3u8, ..R };
        }

        #[test]
        fn test_keep_counts() {
            R.counts = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8];
            R.hits = 5u8;
            R.last = 9u8;
            reset_keep_counts();
            assert!(R.counts[0] == 1u8 && R.counts[9] == 10u8);
            assert!(R.hits == 0u8 && R.last == 0u8 && R.active == 0xFFu8);
            update_self_base();
            assert!(R.counts[0] == 1u8 && R.counts[9] == 10u8);
            assert!(R.hits == 7u8 && R.last == 3u8 && R.active == 0xFFu8);
        }
    "#;
        let prog = aun_front::compile_str(0, src).expect("front compile");
        let results = Interpreter::new().run_tests(&prog);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
    }

    #[test]
    fn issue169_typed_fn_ptr_struct_and_volatile_ref_interp() {
        let src = r#"
        type SfxPlayFn = extern "asm" fn(id: u8 in A) clobbers(AF, BC, DE, HL);
        type AddFn = extern "asm" fn(a: u8 in A, b: u8 in E) -> u8 in A clobbers(AF, BC, DE, HL);

        struct ClearTallyApi {
            sfx_play: SfxPlayFn,
            add_fn: AddFn,
            vblank: &volatile u8,
            ctrl: &mut volatile u8,
        }

        static mut SFX_LOG: u8 = 0u8;
        volatile static mut VBLANK_FLAG: u8 = 0u8;
        volatile static mut CTRL_REG: u8 = 0u8;

        fn mock_sfx(id: u8) {
            SFX_LOG = SFX_LOG +% id;
        }

        fn mock_add(a: u8, b: u8) -> u8 {
            a +% b
        }

        fn run_tally(api: &ClearTallyApi) -> u8 {
            api.sfx_play(10u8);
            api.sfx_play(5u8);
            api.ctrl.write(0x33u8);
            let sum: u8 = api.add_fn(api.vblank.read(), 20u8);
            sum
        }

        #[test]
        fn test_api_table() {
            SFX_LOG = 0u8;
            VBLANK_FLAG = 7u8;
            CTRL_REG = 0u8;
            let api: ClearTallyApi = ClearTallyApi {
                sfx_play: mock_sfx,
                add_fn: mock_add,
                vblank: &VBLANK_FLAG,
                ctrl: &mut CTRL_REG,
            };
            let r: u8 = run_tally(&api);
            assert!(r == 27u8);
            assert!(SFX_LOG == 15u8);
            assert!(CTRL_REG == 0x33u8);
        }
    "#;
        let prog = aun_front::compile_str(0, src).expect("front compile");
        let results = Interpreter::new().run_tests(&prog);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
    }

    #[test]
    fn issue114_fixed_rounding_trunc_vs_floor_interp() {
        let src = r#"
        fn mul_floor(a: q8_8, b: q8_8) -> q8_8 {
            a *% b
        }

        #[fixed_rounding(trunc)]
        fn mul_trunc(a: q8_8, b: q8_8) -> q8_8 {
            a *% b
        }

        #[test]
        fn test_rounding() {
            // raw(-1) * raw(128) = -128 -> floor: -1 (0xFFFF), trunc: 0
            let neg_lsb: q8_8 = (-1i16) as q8_8;
            let half: q8_8 = 0.5q8_8;
            // Wait: (-1i16) as q8_8 is -1.0 (-256). Use -1.0 * 0.5 = -0.5 (-128) and (-0.5) * (1/256):
            let neg_half: q8_8 = -0.5q8_8;
            let tiny: q8_8 = 0.004q8_8; // raw = 1
            let _ = neg_lsb;
            let _ = half;
            let fl: i16 = mul_floor(neg_half, tiny).raw();
            let tr: i16 = mul_trunc(neg_half, tiny).raw();
            assert!(fl == -1i16);
            assert!(tr == 0i16);
        }
    "#;
        let prog = aun_front::compile_str(0, src).expect("front compile");
        let results = Interpreter::new().run_tests(&prog);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
    }

    #[test]
    fn issue103_soa_pool_alloc_iter_get_and_free_interp() {
        let src = r#"
        struct Bullet {
            x: u8,
            y: u8,
            vx: u8,
        }

        #[layout(soa)] #[align(256)]
        static mut BULLETS: Pool<Bullet, 8>;

        #[test]
        fn test_soa_pool() {
            let h0: Handle<Bullet> = BULLETS.alloc_or_panic(Bullet { x: 10u8, y: 20u8, vx: 3u8 });
            let h1: Handle<Bullet> = BULLETS.alloc_or_panic(Bullet { x: 40u8, y: 50u8, vx: 5u8 });
            for b in BULLETS.iter_mut() {
                b.x = b.x +% b.vx;
            }
            assert!(BULLETS.get(h0).x == 13u8);
            assert!(BULLETS.get(h1).x == 45u8);
            BULLETS.get_mut(h0).y = 99u8;
            assert!(BULLETS.get(h0).y == 99u8);
            BULLETS.free(h0);
            let mut sum: u8 = 0u8;
            for h in BULLETS.iter_handles() {
                sum = sum +% BULLETS.get(h).x;
            }
            assert!(sum == 45u8);
        }
    "#;
        let prog = aun_front::compile_str(0, src).expect("front compile");
        let results = Interpreter::new().run_tests(&prog);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
    }

    #[test]
    fn issue130_recursion_budget_enforced_and_profiled_interp() {
        let src = r#"
        #[reentrant(max_depth = 4)]
        fn count_down(n: u8) -> u16 {
            if !recursion_budget_ok() {
                return 0xFFFFu16;
            }
            if n == 0u8 {
                return 0u16;
            }
            let sub: u16 = count_down(n -% 1u8);
            if sub == 0xFFFFu16 {
                return 0xFFFFu16;
            }
            sub +% (n as u16)
        }

        #[test]
        fn test_budget_ok_and_exhausted() {
            // Depth 4 fits within max_depth = 4: 3 + 2 + 1 + 0 = 6.
            assert!(count_down(3u8) == 6u16);
            // Depth 6 exceeds max_depth = 4 -> returns fallback sentinel cleanly.
            assert!(count_down(5u8) == 0xFFFFu16);
            // Counter must have unwound back to 0 so subsequent calls succeed.
            assert!(count_down(3u8) == 6u16);
        }
    "#;
        let prog = aun_front::compile_str(0, src).expect("front compile");
        let mut interp = Interpreter::new();
        let results = interp.run_tests(&prog);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
        assert_eq!(
            interp
                .observed_max_recursion_depth
                .get("count_down")
                .copied(),
            Some(5),
            "4 active frames + 1 rejected entry frame must be profiled"
        );
    }

    #[test]
    fn track_caller_reports_call_site_in_interp_and_inline() {
        let src = r#"
            pub fn bad_access() -> u8 {
                let mut v: Vec<u8, 4> = Vec::<u8, 4>::new();
                let _ = v.push(42u8);
                *v.get(3u8)
            }
        "#;
        let call_offset = src.find("v.get(3u8)").unwrap() as u32;
        let mut prog = aun_front::compile_str(0, src).expect("front compile");
        let main_id = prog
            .functions
            .iter()
            .find(|f| f.name == "bad_access")
            .unwrap()
            .id;

        // 1. Direct interpreter execution reports the caller's span (file_id == 0),
        //    not the internal assert! inside std/containers.aun (file_id == u16::MAX).
        let mut interp = Interpreter::new();
        let trap = interp
            .exec_function(&prog, main_id, &[])
            .expect_err("out-of-bounds Vec::get must trap");
        assert_eq!(trap.code, PanicCode::AssertionFailed);
        let site_span = prog.sites[trap.site_id as usize];
        assert_eq!(
            site_span.file_id, 0,
            "#[track_caller] must report user file_id=0, got {site_span:?}"
        );
        assert!(
            site_span.start <= call_offset && call_offset < site_span.end,
            "#[track_caller] span {site_span:?} must cover v.get(3u8) at {call_offset}"
        );

        // 2. Inlining a #[track_caller] callee rewrites its Assert site_id to the call site.
        aun_ir::inline::inline_functions(&mut prog, &aun_ir::opt::OptConfig::default());
        let bad_fn = prog
            .functions
            .iter()
            .find(|f| f.name == "bad_access")
            .unwrap();
        let assert_sites: Vec<u16> = bad_fn
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match i {
                IrInst::Assert {
                    site_id,
                    kind: aun_ir::AssertKind::User,
                    ..
                } => Some(*site_id),
                _ => None,
            })
            .collect();
        assert!(
            !assert_sites.is_empty(),
            "inlined bad_access should contain the inlined Assert"
        );
        assert!(
            assert_sites
                .iter()
                .all(|&sid| prog.sites[sid as usize].file_id == 0),
            "all inlined #[track_caller] Asserts must point to user call site (file_id=0), got: {:?}, remaining call_site_ids: {:?}",
            assert_sites
                .iter()
                .map(|&sid| (sid, prog.sites[sid as usize]))
                .collect::<Vec<_>>(),
            prog.call_site_ids
        );
    }

    #[test]
    fn static_containers_machine_on_exit_hook_counts() {
        let src = r#"
            static mut EXITS: u8 = 0u8;

            machine Voice {
                id: u8,
                state Playing {}
                state Silent {}
                initial Playing;
                on Playing {
                    fn on_exit(&mut self) {
                        EXITS = EXITS +% 1u8;
                    }
                }
            }

            static mut VPOOL: Pool<Vec<Voice, 4>, 2>;

            #[test]
            fn test_vec_ring_hashmap_and_pool_exits() {
                EXITS = 0u8;

                // 1. Vec: push (0), pop_into extraction (0), pop_discard (+1), clear of 2 (+2) => 3
                let mut v: Vec<Voice, 4> = Vec::<Voice, 4>::new();
                let _ = v.push(Voice::new());
                let _ = v.push(Voice::new());
                assert!(EXITS == 0u8);
                let mut extracted: Voice = Voice::new();
                assert!(v.pop_into(&mut extracted));
                assert!(EXITS == 0u8);
                assert!(v.pop_discard());
                assert!(EXITS == 1u8);
                let _ = v.push(Voice::new());
                let _ = v.push(Voice::new());
                v.clear();
                assert!(EXITS == 3u8);

                // 2. Ring: 4 pushes (0), 2 overwrites (+2), clear of 4 (+4) => 9
                let mut r: Ring<Voice, 4> = Ring::<Voice, 4>::new();
                for _i in 0u8..4u8 {
                    r.push_overwrite(Voice::new());
                }
                assert!(EXITS == 3u8);
                r.push_overwrite(Voice::new());
                r.push_overwrite(Voice::new());
                assert!(EXITS == 5u8);
                r.clear();
                assert!(EXITS == 9u8);

                // 3. HashMap: 2 inserts (0), remove(1) (+1), clear of 1 remaining (+1) => 11
                let mut hm: HashMap<u8, Voice, 4> = HashMap::<u8, Voice, 4>::new();
                assert!(hm.insert(1u8, Voice::new()));
                assert!(hm.insert(2u8, Voice::new()));
                assert!(EXITS == 9u8);
                assert!(hm.remove(1u8));
                assert!(EXITS == 10u8);
                hm.clear();
                assert!(EXITS == 11u8);

                // 4. Enclosing Pool<Vec<Voice, 4>, 2>: only the 2 live elements exit on free (+2) => 13
                let h = VPOOL.alloc_or_panic(Vec::<Voice, 4>::new());
                let _ = VPOOL.get_mut(h).push(Voice::new());
                let _ = VPOOL.get_mut(h).push(Voice::new());
                assert!(EXITS == 11u8);
                VPOOL.free(h);
                assert!(EXITS == 13u8);
            }
        "#;
        let prog = aun_front::compile_str(0, src).expect("front compile machine containers");
        let mut interp = Interpreter::new();
        let results = interp.run_tests(&prog);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
    }
}
