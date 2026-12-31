//! Range types, fixed-point and BCD arithmetic.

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
fn issue559_nested_array_element_ranges_preserved_and_validated() {
    let ok = r#"
        const S3_VFX_DPAIRS: [[u8 in 0..=2; 2]; 3] = [
            [0u8, 1u8],
            [1u8, 2u8],
            [2u8, 0u8],
        ];
        type Row = [u8 in 0..=2; 2];
        static mut GRID: [Row; 3] = [
            [0u8, 1u8],
            [1u8, 2u8],
            [2u8, 0u8],
        ];
        struct Holder {
            pairs: [[u8 in 0..=2; 2]; 3],
        }
        fn take_idx(i: u8 in 0..=2) -> u8 {
            i
        }
        pub fn use_nested(edge: u8 in 0..=2, h: &Holder, tbl: &[[u8 in 0..=2; 2]; 3]) -> u8 {
            let a: u8 in 0..=2 = S3_VFX_DPAIRS[edge][0u8];
            let b: u8 in 0..=2 = GRID[edge][1u8];
            let c: u8 in 0..=2 = h.pairs[edge][0u8];
            let d: u8 in 0..=2 = tbl[edge][1u8];
            let local_arr: [[u8 in 0..=2; 2]; 2] = [[0u8, 1u8], [2u8, 0u8]];
            let e: u8 in 0..=2 = local_arr[0u8][1u8];
            GRID[edge][0u8] = a;
            take_idx(a) +% take_idx(b) +% take_idx(c) +% take_idx(d) +% take_idx(e)
        }
    "#;
    crate::compile_str(0, ok).expect("nested array element range annotations must be preserved");

    let bad_const = r#"
        const BAD: [[u8 in 0..=2; 2]; 2] = [[0u8, 1u8], [2u8, 3u8]];
        pub fn f() -> u8 { BAD[0u8][0u8] }
    "#;
    let errs = crate::compile_str(0, bad_const).unwrap_err();
    assert!(
        errs.iter()
            .any(|d| d.message.contains("outside declared range")),
        "expected const array range error, got: {errs:?}"
    );

    let bad_assign = r#"
        static mut GRID: [[u8 in 0..=2; 2]; 2] = [[0u8, 1u8], [2u8, 0u8]];
        pub fn f(x: u8) {
            GRID[0u8][1u8] = x;
        }
    "#;
    let errs = crate::compile_str(0, bad_assign).unwrap_err();
    assert!(
        errs.iter().any(|d| d.message.contains("range")),
        "expected assignment range error for ranged nested array, got: {errs:?}"
    );
}

#[test]
fn issue794_method_call_on_fixed_point_const() {
    let src = r#"
        const K: q8_8 = 1.5;
        const K_RAW: i16 = K.raw();
        const K_INT: i16 = K.int();

        fn f() -> i16 {
            K.raw() +% K.int() +% K_RAW +% K_INT
        }

        pub fn main() {
            let _v: i16 = f();
        }
    "#;
    let prog = crate::compile_str(0, src).expect("issue #794: K.raw() and K.int() must compile");
    let f = prog.functions.iter().find(|f| f.name == "f").expect("fn f");
    assert!(
        f.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, aun_ir::IrInst::ConstInt { val: 384, .. })),
        "expected K.raw() to emit 384"
    );
}

#[test]
fn issue795_fixed_point_range_annotations_and_saturating_casts() {
    let ok_src = r#"
        const LIMIT: q8_8 = 1.5;

        fn clamp_lit(v: q8_8) -> q8_8 {
            v as| q8_8 in -1.0..=1.0
        }

        fn clamp_const(v: q8_8) -> q8_8 {
            v as| q8_8 in -LIMIT..=LIMIT
        }

        fn half_open(v: q8_8) -> q8_8 {
            v as| q8_8 in 0.0..1.0
        }

        fn accept_unit(u: q8_8 in -1.0..=1.0) -> q8_8 {
            let x: q8_8 in -1.0..=1.0 = 0.5;
            u +% x
        }

        pub fn main() {
            let u: q8_8 in -1.0..=1.0 = clamp_lit(2.5) as| _;
            let _a: q8_8 = accept_unit(u);
            let _b: q8_8 = clamp_const(-3.0);
            let _c: q8_8 = half_open(1.0);
        }
    "#;
    crate::compile_str(0, ok_src).expect("issue #795: fixed-point ranges must compile");

    let int_bound_on_fixed = r#"
        fn bad(v: q8_8) -> q8_8 { v as| q8_8 in 0..=1 }
        pub fn main() { let _ = bad(0.0); }
    "#;
    assert!(
        crate::compile_str(0, int_bound_on_fixed).is_err(),
        "integer bounds on fixed-point range must be rejected"
    );

    let fixed_bound_on_int = r#"
        fn bad(v: i16) -> i16 { v as| i16 in 0.0..=1.0 }
        pub fn main() { let _ = bad(0i16); }
    "#;
    assert!(
        crate::compile_str(0, fixed_bound_on_int).is_err(),
        "fixed-point bounds on integer range must be rejected"
    );

    let empty_range = r#"
        fn bad(v: q8_8) -> q8_8 { v as| q8_8 in 1.0..=-1.0 }
        pub fn main() { let _ = bad(0.0); }
    "#;
    assert!(
        crate::compile_str(0, empty_range).is_err(),
        "empty fixed-point range must be rejected"
    );
}
