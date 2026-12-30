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
fn issue586_space_attr_on_aggregate_const_items() {
    let ok = r#"
        target pc88_test : z80 {
            space MainRam @ 0x0100..0xBFFF;
            space HighMainRam @ 0xC000..0xEBFF;
        }

        struct MaskInfo {
            w: u8,
            h: u8,
        }

        #[space(MainRam)]
        const HALO_MASK: [u8; 4] = [0xAA, 0x55, 0xF0, 0x0F];

        #[space(MainRam)]
        const MASK_INFO: MaskInfo = MaskInfo { w: 8, h: 8 };

        #[space(HighMainRam)]
        const HIGH_LUT: [u8; 4] = [1, 2, 3, 4];

        pub fn main() -> u8 {
            HALO_MASK[0u8] +% MASK_INFO.w +% HIGH_LUT[1u8]
        }
    "#;
    let prog = crate::compile_str(0, ok).expect("#[space(...)] on aggregate consts must compile");
    let halo = prog
        .globals
        .iter()
        .find(|g| g.name == "HALO_MASK")
        .expect("HALO_MASK global");
    assert!(halo.in_rom);
    assert_eq!(halo.space.as_deref(), Some("MainRam"));
    assert!(
        !aun_ir::overlay::is_rom_spillable_to_secondary_space(
            &prog,
            prog.globals
                .iter()
                .position(|g| g.name == "HALO_MASK")
                .unwrap()
        ),
        "#[space(MainRam)] const must not be spillable to secondary space"
    );
    let info = prog
        .globals
        .iter()
        .find(|g| g.name == "MASK_INFO")
        .expect("MASK_INFO global");
    assert!(info.in_rom);
    assert_eq!(info.space.as_deref(), Some("MainRam"));
    let high = prog
        .globals
        .iter()
        .find(|g| g.name == "HIGH_LUT")
        .expect("HIGH_LUT global");
    assert!(high.in_rom);
    assert_eq!(high.space.as_deref(), Some("HighMainRam"));

    let bad_space = r#"
        target pc88_test : z80 {
            space MainRam @ 0x0100..0xBFFF;
        }
        #[space(NoSuchSpace)]
        const BAD: [u8; 2] = [1, 2];
        pub fn main() -> u8 { BAD[0u8] }
    "#;
    let errs = crate::compile_str(0, bad_space).unwrap_err();
    assert!(
        errs.iter()
            .any(|d| d.message.contains("unknown target address space")),
        "expected unknown space error, got: {errs:?}"
    );

    let bad_scalar = r#"
        target pc88_test : z80 {
            space MainRam @ 0x0100..0xBFFF;
        }
        #[space(MainRam)]
        const SCALAR: u8 = 42u8;
        pub fn main() -> u8 { SCALAR }
    "#;
    let errs = crate::compile_str(0, bad_scalar).unwrap_err();
    assert!(
        errs.iter().any(|d| d.message.contains("aggregate `const`")),
        "expected scalar const #[space] error, got: {errs:?}"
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

#[test]
fn issue739_if_and_match_arms_coerce_array_refs_to_expected_slice() {
    let src = r#"
        const A: [u8; 16] = [1u8; 16];
        const B: [u8; 4] = [2u8; 4];
        const C: [u8; 8] = [3u8; 8];
        static mut CUR: &const [u8] = &A;

        pub fn main() {
            CUR = if io_in(1u8) == 0u8 { &A } else { &B };
            let s: &const [u8] = if io_in(2u8) == 0u8 { &A } else { &B };
            let m: &const [u8] = match io_in(3u8) {
                0u8 => &A,
                1u8 => &B,
                _ => &C,
            };
            io_out(4u8, s[0u16] +% m[0u16] +% CUR[0u16]);
        }
    "#;
    let p = crate::compile_str(0, src)
        .expect("issue #739: if/match array refs must coerce to &const [u8]");
    aun_ir::verify::verify_program(&p).expect("issue #739 IR must verify");

    // Without an expected slice type, incompatible array-ref lengths still error with readable syntax.
    let bad = r#"
        const A: [u8; 16] = [0u8; 16];
        const B: [u8; 4] = [0u8; 4];
        pub fn main() {
            let x = if io_in(1u8) == 0u8 { &A } else { &B };
            io_out(2u8, x[0u16]);
        }
    "#;
    let err = crate::compile_str(0, bad).unwrap_err();
    let msg = err
        .iter()
        .map(|d| d.message.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        msg.contains("&[u8; 16]") && msg.contains("&[u8; 4]"),
        "expected readable type formatting in error, got: {msg}"
    );
}

#[test]
fn issue788_struct_literal_field_init_shorthand() {
    let src = r#"
        struct S { a: u8, b: u8 }
        struct One { x: u8 }
        struct Stream { trk: u8, sec: u8, sec_rem: u8, chunk_rem: u8 }

        static mut G: S = S { a: 0u8, b: 0u8 };
        static mut S_FDD: Stream = Stream { trk: 0u8, sec: 0u8, sec_rem: 0u8, chunk_rem: 0u8 };

        pub fn set(a: u8, flag: bool) -> u8 {
            G = S { a, b: 0u8 };
            let x: u8 = a +% 1u8;
            let o: One = One { x };
            let s2: S = S { a, .. };
            let trk: u8 = 1u8;
            let sec: u8 = 2u8;
            let sec_rem: u8 = 3u8;
            S_FDD = Stream { trk, sec, sec_rem, chunk_rem: 0u8, ..S_FDD };
            if flag { o.x } else { s2.a +% S_FDD.sec }
        }
    "#;
    let p = crate::compile_str(0, src)
        .expect("issue #788: struct literal field init shorthand must parse and typecheck");
    aun_ir::verify::verify_program(&p).expect("issue #788 IR must verify");
}

#[test]
fn issue789_duplicate_fn_static_const_rejected() {
    let dup_fn = r#"
        #[inline(never)]
        fn twice(a: u8) -> u8 { a +% a }
        #[inline]
        fn twice(a: u8) -> u8 { a +% a +% a }
        pub fn main() { io_out(1u8, twice(io_in(2u8))); }
    "#;
    let err = crate::compile_str(0, dup_fn).unwrap_err();
    assert!(
        err.iter()
            .any(|d| d.message.contains("`twice` is defined multiple times"))
            && err
                .iter()
                .any(|d| d.message.contains("previous definition of `twice` here")),
        "expected duplicate fn error pointing at both defs, got: {err:#?}"
    );

    let dup_static = r#"
        static mut X: u8 = 0u8;
        static mut X: u8 = 1u8;
        pub fn main() { io_out(1u8, X); }
    "#;
    let err = crate::compile_str(0, dup_static).unwrap_err();
    assert!(
        err.iter()
            .any(|d| d.message.contains("`X` is defined multiple times")),
        "expected duplicate static error, got: {err:#?}"
    );

    let dup_const = r#"
        const K: u8 = 1u8;
        const K: u8 = 2u8;
        pub fn main() { io_out(1u8, K); }
    "#;
    let err = crate::compile_str(0, dup_const).unwrap_err();
    assert!(
        err.iter()
            .any(|d| d.message.contains("`K` is defined multiple times")),
        "expected duplicate const error, got: {err:#?}"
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

#[test]
fn target_independent_fn_ptr_typecheck_and_spsc_regression() {
    // 1. Z80 target-independent fn(...) pointers: 0/1/2 args, named/unnamed params,
    //    ranged params (`u8 in 0..=15`), explicit `-> ()`, `requires di`, `#[stack]`/`#[wcet]`,
    //    struct fields, and direct/field calls.
    let ok_z80 = r#"
        #[stack(12)]
        #[wcet(120T)]
        type ByteOp = fn(u8, u8) -> u8;
        type NamedOp = fn(x: u8 in 0..=15) -> u8;
        type VoidCb = fn(u8) -> ();
        type DiCb = fn() requires di;

        struct Ops {
            combine: ByteOp,
            clamp: NamedOp,
            notify: VoidCb,
            on_di: DiCb,
        }

        fn add_u8(a: u8, b: u8) -> u8 { a +% b }
        fn id_ranged(x: u8) -> u8 { x }
        fn nop_u8(_x: u8) {}
        #[requires(di)]
        fn di_work() {}

        pub fn run(x: u8, y: u8) -> u8 {
            let ops = Ops {
                combine: add_u8,
                clamp: id_ranged,
                notify: nop_u8,
                on_di: di_work,
            };
            let cb: ByteOp = add_u8;
            let s = cb(x, y);
            ops.notify(s);
            ops.combine(ops.clamp(s & 0x0Fu8), 1u8)
        }
    "#;
    let prog = crate::compile_str(0, ok_z80).expect("target-independent fn ptr should compile");
    assert!(
        prog.fn_ptr_sigs
            .iter()
            .any(|s| s.stack_bytes == Some(12) && s.wcet_tstates == Some(120)),
        "#[stack] and #[wcet] must attach to target-independent fn ptr"
    );

    // 2. Non-Z80 target (wasm32): 3+ parameters work seamlessly.
    let ok_wasm = r#"
        target mod_w : wasm32 {}
        type TriFn = fn(u32, u32, u32) -> u32;
        fn sum3(a: u32, b: u32, c: u32) -> u32 { a +% b +% c }
        pub fn run(a: u32, b: u32, c: u32) -> u32 {
            let f: TriFn = sum3;
            f(a, b, c)
        }
    "#;
    crate::compile_str(0, ok_wasm).expect("3-arg fn ptr should compile on wasm32");

    // 3. Reject `in <REG>` on plain `fn(...)` pointers.
    let err_reg = crate::compile_str(
        0,
        r#"
            type Bad = fn(x: u8 in A) -> u8;
            pub fn main() {}
        "#,
    )
    .expect_err("register binding on plain fn(...) must be rejected");
    assert!(err_reg.iter().any(|e| e.message.contains("extern \"asm\"")));

    // 4. Reject >2 parameters on Z80 plain `fn(...)`.
    let err_z80_3 = crate::compile_str(
        0,
        r#"
            type Bad3 = fn(u8, u8, u8) -> u8;
            pub fn main() {}
        "#,
    )
    .expect_err("3-arg fn(...) on z80 must be rejected");
    assert!(
        err_z80_3
            .iter()
            .any(|e| e.message.contains("at most 2 register parameters"))
    );

    // 5. Reject coercing `requires di` fn to `fn()` without `requires di`.
    let err_di = crate::compile_str(
        0,
        r#"
            type Plain = fn();
            #[requires(di)]
            fn needs_di() {}
            pub fn bad() -> Plain { needs_di }
        "#,
    )
    .expect_err("requires di mismatch must be rejected");
    assert!(err_di.iter().any(|e| e.message.contains("requires di")));

    // 6. SPSC regression with plain `fn()`: indirect ISR push + main push must fail.
    let err_spsc = crate::compile_str(
        0,
        r#"
            target pc88 : z80 {
                space MainRam @ 0x0100..0xBFFF;
                stack MainStack @ 0xBE00..0xBFFF;
                interrupt_controller Pic {
                    disable => asm!("di");
                    enable => asm!("ei");
                    source Vrtc @ im2(0xF302) { rearm => {} }
                }
            }
            type F = fn();
            static mut Q: Queue<u8, 4>;
            fn send() { let _ = Q.push(1u8); }
            #[interrupt(Vrtc)]
            fn isr() { let cb: F = send; cb(); }
            pub fn main() { let _ = Q.push(2u8); }
        "#,
    )
    .expect_err("SPSC dual-producer via plain fn() in ISR must be rejected");
    assert!(
        err_spsc
            .iter()
            .any(|e| e.message.contains("SPSC") || e.message.contains("Queue"))
    );

    // 7. Positive SPSC control: single producer via plain `fn()` in ISR + main consumer.
    let ok_spsc = r#"
        target pc88 : z80 {
            space MainRam @ 0x0100..0xBFFF;
            stack MainStack @ 0xBE00..0xBFFF;
            interrupt_controller Pic {
                disable => asm!("di");
                enable => asm!("ei");
                source Vrtc @ im2(0xF302) { rearm => {} }
            }
        }
        type F = fn();
        static mut Q: Queue<u8, 4>;
        fn send() { let _ = Q.push(1u8); }
        #[interrupt(Vrtc)]
        fn isr() { let cb: F = send; cb(); }
        pub fn main() -> u8 {
            let mut v: u8 = 0u8;
            let _ = Q.pop(&mut v);
            v
        }
    "#;
    crate::compile_str(0, ok_spsc).expect("single-producer SPSC via plain fn() should compile");
}

#[test]
fn level1_reference_returns_and_active_borrow_tracking() {
    // 1. Positive cases: get / get_mut / as_slice / as_mut_slice, chained returns,
    //    &mut -> & narrowing, shared immutable borrows, and reuse after last use.
    let ok_src = r#"
        struct ByteVec8 {
            buf: [u8; 8],
            len: u8,
        }

        impl ByteVec8 {
            pub fn push(&mut self, v: u8) {
                if self.len < 8u8 {
                    self.buf[self.len] = v;
                    self.len = self.len +% 1u8;
                }
            }
            pub fn get(&self, i: u8) -> &u8 {
                assert!(i < self.len);
                &self.buf[i]
            }
            pub fn get_mut(&mut self, i: u8) -> &mut u8 {
                assert!(i < self.len);
                &mut self.buf[i]
            }
            pub fn as_slice(&self) -> &[u8] {
                &self.buf[0..self.len]
            }
            pub fn as_mut_slice(&mut self) -> &mut [u8] {
                &mut self.buf[0..self.len]
            }
            pub fn first_const(&mut self) -> &u8 {
                &mut self.buf[0]
            }
        }

        fn first_mut(v: &mut ByteVec8) -> &mut u8 {
            v.get_mut(0u8)
        }

        pub fn run() -> u8 {
            let mut v = ByteVec8 { .. };
            v.push(10u8);
            v.push(20u8);
            let r = first_mut(&mut v);
            *r = 30u8;
            // `r` is no longer used below, so mutating `v` is allowed again.
            v.push(5u8);
            let a = v.get(0u8);
            let b = v.get(1u8);
            let sum = *a +% *b;
            let sl = v.as_mut_slice();
            sl[0] = sl[0] +% 1u8;
            let csl = v.as_slice();
            let c0 = csl[0];
            let f = v.first_const();
            sum +% c0 +% *f
        }
    "#;
    crate::compile_str(0, ok_src).expect("valid Level-1 reference returns should compile");

    // 2. Negative cases: signature, provenance, and active-borrow violations.
    for (label, bad_src, expected_substr) in [
        (
            "0 ref params",
            r#"
                static mut G: u8 = 0u8;
                fn bad() -> &u8 { &G }
                pub fn main() {}
            "#,
            "requires exactly one reference parameter",
        ),
        (
            "2 ref params",
            r#"
                fn bad(a: &u8, _b: &u8) -> &u8 { a }
                pub fn main() {}
            "#,
            "requires exactly one reference parameter",
        ),
        (
            "immutable input returning mutable ref",
            r#"
                struct Box1 { v: u8 }
                impl Box1 {
                    fn bad(&self) -> &mut u8 { &mut self.v }
                }
                pub fn main() {}
            "#,
            "cannot return a mutable reference/slice from an immutable input reference",
        ),
        (
            "public C ABI export returning ref",
            r#"
                pub fn bad(x: &u8) -> &u8 { x }
            "#,
            "public/hardware ABI boundary",
        ),
        (
            "dangling local return",
            r#"
                fn bad(_x: &u8) -> &u8 {
                    let y: u8 = 1u8;
                    &y
                }
                pub fn main() {}
            "#,
            "dangling reference",
        ),
        (
            "aliasing two Level-1 mutable returns in one call",
            r#"
                struct ByteVec8 { buf: [u8; 8], len: u8 }
                impl ByteVec8 {
                    fn get_mut(&mut self, i: u8) -> &mut u8 { &mut self.buf[i] }
                }
                fn swap(a: &mut u8, b: &mut u8) { let t = *a; *a = *b; *b = t; }
                pub fn main() {
                    let mut v = ByteVec8 { .. };
                    swap(v.get_mut(0u8), v.get_mut(1u8));
                }
            "#,
            "aliasing violation",
        ),
        (
            "aliasing local Level-1 ref with another Level-1 call",
            r#"
                struct ByteVec8 { buf: [u8; 8], len: u8 }
                impl ByteVec8 {
                    fn get_mut(&mut self, i: u8) -> &mut u8 { &mut self.buf[i] }
                }
                fn swap(a: &mut u8, b: &mut u8) { let t = *a; *a = *b; *b = t; }
                pub fn main() {
                    let mut v = ByteVec8 { .. };
                    let r = v.get_mut(0u8);
                    swap(r, v.get_mut(1u8));
                }
            "#,
            "aliasing violation",
        ),
        (
            "mutating container via method while active Level-1 ref is live",
            r#"
                struct ByteVec8 { buf: [u8; 8], len: u8 }
                impl ByteVec8 {
                    fn push(&mut self, x: u8) { self.buf[0] = x; }
                    fn get_mut(&mut self, i: u8) -> &mut u8 { &mut self.buf[i] }
                }
                pub fn main() {
                    let mut v = ByteVec8 { .. };
                    let r = v.get_mut(0u8);
                    v.push(10u8);
                    *r = 20u8;
                }
            "#,
            "aliasing violation",
        ),
        (
            "assigning variable while active mutable ref is live",
            r#"
                pub fn main() {
                    let mut a: u8 = 1u8;
                    let r = &mut a;
                    a = 2u8;
                    *r = 3u8;
                }
            "#,
            "aliasing violation",
        ),
        (
            "mutating across loop back-edge while active ref is used in loop",
            r#"
                pub fn main() {
                    let mut a: u8 = 1u8;
                    let r = &mut a;
                    let mut i: u8 = 0u8;
                    while i < 3u8 {
                        a = 2u8;
                        let _ = *r;
                        i = i +% 1u8;
                    }
                }
            "#,
            "aliasing violation",
        ),
    ] {
        let errs =
            crate::compile_str(0, bad_src).expect_err(&format!("case `{label}` must be rejected"));
        assert!(
            errs.iter().any(|e| e.message.contains(expected_substr)),
            "case `{label}` expected `{expected_substr}`, got: {errs:?}"
        );
    }
}

#[test]
fn step3a_core_primitives_typecheck_and_rejections() {
    // 1. const_assert!, if const (dead branch skipped), TARGET_PTR_BITS/BYTES,
    //    sizeof, enum_count, default, reset_value, unsafe exit_value, struct on_exit, ctz/clz/popcnt.
    let ok_src = r#"
        enum Dir : u8 { Up = 0, Down = 1, Left = 2, Right = 3 }

        struct Item {
            x: u8 = 7u8,
            y: u16 = 300u16,
        }

        static mut EXITS: u8 = 0u8;

        struct CustomBox {
            count: u8,
        }

        impl CustomBox {
            fn on_exit(&mut self) {
                EXITS = EXITS +% self.count;
            }
        }

        pub fn run(v: u8, w: u16) -> u16 {
            const_assert!(sizeof::<Item>() == 3 && enum_count::<Dir>() == 4, "layout check");
            const_assert!(TARGET_PTR_BITS == 16 && TARGET_PTR_BYTES == 2);

            let picked: u16 = if const TARGET_PTR_BITS == 16 {
                sizeof::<Item>() +% enum_count::<Dir>()
            } else {
                // Dead branch: intentionally invalid call must not be typechecked.
                nonexistent_dead_branch_fn(123u8)
            };

            let mut it: Item = default::<Item>();
            reset_value(&mut it);

            let mut cb = CustomBox { count: 3u8 };
            unsafe { exit_value(&mut cb); }
            reset_value(&mut cb);

            let b: u8 = ctz(v) +% clz(v) +% popcnt(w);
            picked +% (b as u16) +% (it.x as u16) +% it.y
        }
    "#;
    crate::compile_str(0, ok_src).expect("Step 3a primitives should compile");

    // 2. Failing const_assert! reports custom message.
    let err_ca = crate::compile_str(
        0,
        r#"
            pub fn main() {
                const_assert!(1 == 2, "must fail");
            }
        "#,
    )
    .expect_err("false const_assert! must fail");
    assert!(err_ca.iter().any(|e| e.message.contains("must fail")));

    // 3. exit_value outside unsafe is rejected (E009).
    let err_exit = crate::compile_str(
        0,
        r#"
            pub fn main() {
                let mut x: u8 = 1u8;
                exit_value(&mut x);
            }
        "#,
    )
    .expect_err("exit_value outside unsafe must fail");
    assert!(err_exit.iter().any(|e| e.message.contains("unsafe")));

    // 4. ctz/clz/popcnt reject signed integers.
    let err_bit = crate::compile_str(
        0,
        r#"
            pub fn main(x: i8) -> u8 { ctz(x) }
        "#,
    )
    .expect_err("ctz on signed integer must fail");
    assert!(
        err_bit
            .iter()
            .any(|e| e.message.contains("unsigned integer"))
    );
}

#[test]
fn step3b_traitless_ast_generics_monomorphization_and_rejections() {
    let ok_src = r#"
        struct Vec<T, const N: u8> {
            buf: [T; N],
            len: u8 in 0..=N,
        }

        impl<T, const N: u8> Vec<T, N> {
            pub fn new() -> Self {
                Self { .. }
            }
            pub fn push(&mut self, val: T) -> bool {
                if self.len < N {
                    self.buf[self.len] = val;
                    self.len = (self.len +% 1u8) as! u8 in 0..=N;
                    true
                } else {
                    false
                }
            }
            pub fn get_mut(&mut self, i: u8) -> &mut T {
                assert!(i < self.len);
                &mut self.buf[i]
            }
            pub fn as_mut_slice(&mut self) -> &mut [T] {
                &mut self.buf[0..self.len]
            }
        }

        struct BitSet<const N: u8> {
            words: [u8; (N + 7) / 8],
        }

        type SmallVec<T> = Vec<T, 4>;

        fn clamp<T>(x: T, lo: T, hi: T) -> T {
            if x < lo {
                lo
            } else if x > hi {
                hi
            } else {
                x
            }
        }

        fn push_two<W>(w: &mut W, a: u8, b: u8) {
            let _ = w.push(a);
            let _ = w.push(b);
        }

        pub fn run(x: u8, q: q8_8) -> u8 {
            let mut v: SmallVec<u8> = Vec::<u8, 4>::new();
            push_two(&mut v, 10u8, 20u8);
            let p = v.get_mut(0u8);
            *p = clamp(x, 1u8, 50u8);
            let _q2: q8_8 = clamp(q, 0.0q8_8, 10.0q8_8);
            let mut rv: Vec<u8 in 0..=15, 4> = Vec::<u8 in 0..=15, 4>::new();
            let _ = rv.push(7u8);
            let bs: BitSet<12> = default::<BitSet<12>>();
            const_assert!(sizeof::<BitSet<12>>() == 2);
            let sl = v.as_mut_slice();
            sl[0] +% sl[1] +% bs.words[0]
        }
    "#;
    crate::compile_str(0, ok_src).expect("Step 3b generics should compile");

    let err_pub = crate::compile_str(
        0,
        r#"
            pub fn id<T>(x: T) -> T { x }
        "#,
    )
    .expect_err("generic pub fn must be rejected");
    assert!(err_pub.iter().any(|e| e.message.contains("C-ABI export")));

    let err_layout = crate::compile_str(
        0,
        r#"
            #[export_asm_layout]
            struct Box<T> { v: T }
            pub fn main() {}
        "#,
    )
    .expect_err("export_asm_layout on generic struct must be rejected");
    assert!(
        err_layout
            .iter()
            .any(|e| e.message.contains("export_asm_layout"))
    );

    let err_inf = crate::compile_str(
        0,
        r#"
            struct Inf<T> { x: Inf<Inf<T>> }
            pub fn main() {
                let _a: Inf<u8> = default::<Inf<u8>>();
            }
        "#,
    )
    .expect_err("infinite generic recursion must be rejected");
    assert!(
        err_inf
            .iter()
            .any(|e| e.message.contains("instantiation depth limit"))
    );
}

#[test]
fn step4_bundled_containers_and_iterable_rejections() {
    // 1. Non-power-of-two HashMap capacity triggers const_assert! at instantiation.
    let err_hm = crate::compile_str(
        0,
        r#"
            pub fn main() {
                let _m: HashMap<u8, u8, 6> = HashMap::<u8, u8, 6>::new();
            }
        "#,
    )
    .expect_err("non-power-of-two HashMap must fail const_assert!");
    assert!(err_hm.iter().any(|e| e.message.contains("power of two")));

    // 2. Iterating over a struct without #[iterable] is rejected.
    let err_iter = crate::compile_str(
        0,
        r#"
            struct NotIter { x: u8 }
            pub fn main() {
                let s = NotIter { x: 1u8 };
                for _v in s {}
            }
        "#,
    )
    .expect_err("for loop over non-#[iterable] struct must fail");
    assert!(err_iter.iter().any(|e| e.message.contains("#[iterable]")));

    // 3. EnumMap / EnumSet reject sparse and nonzero-based enums at compile time.
    let err_sparse = crate::compile_str(
        0,
        r#"
            enum Sparse : u8 { A = 0, B = 2 }
            pub fn main() {
                let _m: EnumMap<Sparse, u8> = EnumMap::<Sparse, u8>::new();
            }
        "#,
    )
    .expect_err("sparse enum must be rejected by EnumMap");
    assert!(
        err_sparse
            .iter()
            .any(|e| e.message.contains("dense, zero-based"))
    );

    let err_nonzero = crate::compile_str(
        0,
        r#"
            enum OneBased : u8 { A = 1, B = 2 }
            pub fn main() {
                let _s: EnumSet<OneBased> = EnumSet::<OneBased>::new();
            }
        "#,
    )
    .expect_err("nonzero-based enum must be rejected by EnumSet");
    assert!(
        err_nonzero
            .iter()
            .any(|e| e.message.contains("dense, zero-based"))
    );
}

#[test]
fn step5_field_level_align_pads_offset_and_propagates_to_globals() {
    let src = r#"
        struct AlignedBuf<T, const N: u8> {
            len: u8,
            #[align(256)]
            buf: [T; N],
        }

        static mut BUF: AlignedBuf<u8, 16>;

        pub fn main() -> u8 {
            BUF.buf[0] = 7u8;
            BUF.len = 1u8;
            BUF.buf[0]
        }
    "#;
    let prog = crate::compile_str(0, src).expect("field-level #[align(256)] should compile");
    let g = prog
        .globals
        .iter()
        .find(|g| g.name == "BUF")
        .expect("BUF global");
    assert_eq!(g.align, 256, "BUF global should inherit align(256)");
    let aun_ir::IrType::Struct(sid) = g.ty else {
        panic!("expected Struct type for BUF");
    };
    let sdef = &prog.structs[sid as usize];
    assert_eq!(sdef.fields[0].2, 0, "len at offset 0");
    assert_eq!(sdef.fields[1].2, 256, "buf padded to offset 256");
    assert_eq!(sdef.size, 272, "total struct size 256 + 16 = 272");

    // Generalized #[layout(soa)] #[align(256)] on `[Struct; N]` rejects whole-struct refs.
    let bad_soa_arr = r#"
        struct Enemy { x: u8, hp: u8 }
        #[layout(soa)] #[align(256)]
        static mut ENEMIES: [Enemy; 8];
        fn take(e: &Enemy) -> u8 { e.x }
        pub fn main() -> u8 { take(&ENEMIES[0]) }
    "#;
    let errs = crate::compile_str(0, bad_soa_arr)
        .expect_err("whole-struct ref on #[layout(soa)] array must fail");
    assert!(errs.iter().any(|e| e.message.contains("whole-struct")));
}

#[test]
fn issue962_bits_struct_equality_const_eval_and_rejections() {
    let ok_src = r#"
        #[bits]
        struct Vis {
            tidx: u8 in 0..=15,
            blink: bool,
            active: bool,
        }

        #[bits]
        struct WideBits {
            a: u8 in 0..=7,
            b: bool,
            c: u8,
            d: bool,
        }

        const V0: Vis = Vis { tidx: 3u8, blink: true, active: false };
        const V1: Vis = Vis { tidx: 3u8, blink: true, active: false };
        const V2: Vis = Vis { tidx: 3u8, blink: false, active: false };

        pub fn same_vis(a: Vis, b: Vis) -> bool {
            const_assert!(V0 == V1);
            const_assert!(V0 != V2);
            const_assert!(V0 == Vis { tidx: 3u8, blink: true, active: false });
            a == b
        }

        pub fn diff_vis_branch(a: Vis, b: Vis) -> u8 {
            if a != b { 1u8 } else { 0u8 }
        }

        pub fn same_wide(a: WideBits, b: WideBits) -> bool {
            a == b
        }

        pub fn same_arr(a: [Vis; 2], b: [Vis; 2]) -> bool {
            a == b
        }
    "#;
    let prog = crate::compile_str(0, ok_src).expect("#[bits] equality should compile");
    aun_ir::verify::verify_program(&prog).expect("#[bits] equality IR must verify");

    // 1-byte #[bits] equality must lower to a single unmasked u8 Eq with zero BitAnd masking.
    let same_fn = prog
        .functions
        .iter()
        .find(|f| f.name == "same_vis")
        .expect("same_vis");
    assert_eq!(same_fn.blocks.len(), 1, "1-byte #[bits] == must stay 1 BB");
    assert!(
        !same_fn.blocks[0].insts.iter().any(|i| matches!(
            i,
            aun_ir::IrInst::BinOp {
                op: aun_ir::IrBinOp::BitAnd,
                ..
            }
        )),
        "1-byte #[bits] == must not emit padding-bit BitAnd masks"
    );

    // Rejections: regular structs, ordering ops, mismatched types, and aggregate `as` casts.
    for (label, bad_src) in [
        (
            "regular struct ==",
            "struct Plain { a: u8 } fn f(x: Plain, y: Plain) -> bool { x == y }",
        ),
        (
            "#[bits] ordering <",
            "#[bits] struct B { a: bool } fn f(x: B, y: B) -> bool { x < y }",
        ),
        (
            "mismatched #[bits] types",
            "#[bits] struct A { a: bool } #[bits] struct B { a: bool } fn f(x: A, y: B) -> bool { x == y }",
        ),
        (
            "u8 as #[bits] cast",
            "#[bits] struct B { a: bool } fn f(x: u8) -> B { x as B }",
        ),
        (
            "#[bits] as u8 cast",
            "#[bits] struct B { a: bool } fn f(x: B) -> u8 { x as u8 }",
        ),
        (
            "failing const_assert! on #[bits]",
            "#[bits] struct B { a: bool } fn f() { const_assert!(B { a: true } == B { a: false }); }",
        ),
    ] {
        assert!(
            crate::compile_str(0, bad_src).is_err(),
            "expected compile error for `{label}`"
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
fn issue984_forward_nested_structs_oversized_structs_and_cycles_never_panic() {
    // 1. Exact #984 forward/cross-module nested struct containing arrays:
    //    `Mmu` declared BEFORE `TextDirty` must still compute full size 76 (not 24)
    //    and propagate inner `#[align(4)]` cleanly without panicking in struct_init/const_eval.
    let forward_nested = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
        }
        pub struct SoftSwitches {
            a: u32,
            b: u32,
            c: u32,
            d: u32,
            e: u32,
            f: u32,
        }
        pub struct Mmu {
            sw: SoftSwitches,
            dirty_text_main: TextDirty,
        }
        #[align(4)]
        pub struct TextDirty {
            bitmap: u32,
            min_col: [u8; 24],
            max_col: [u8; 24],
        }
        impl SoftSwitches {
            pub fn new() -> SoftSwitches { SoftSwitches { .. } }
        }
        impl TextDirty {
            pub fn new() -> TextDirty { TextDirty { .. } }
        }
        static mut MMU: Mmu;
        pub fn main() -> u8 {
            MMU = Mmu {
                sw: SoftSwitches::new(),
                dirty_text_main: TextDirty::new(),
            };
            MMU.dirty_text_main.min_col[23u8]
        }
    "#;
    let prog =
        crate::compile_str(0, forward_nested).expect("forward nested struct layout should succeed");
    let mmu_def = prog
        .structs
        .iter()
        .find(|s| s.name == "Mmu")
        .expect("Mmu struct");
    assert_eq!(mmu_def.size, 76, "expected full Mmu size 24 + 52 = 76");

    // 2. Exact #984 >64 KiB struct literal & static default init: must emit a clean
    //    compile-time error instead of wrapping u16 and panicking!
    let huge_struct = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
        }
        pub struct HugeMmu {
            main_ram: [u8; 49152],
            aux_ram: [u8; 49152],
            rom: [u8; 45056],
        }
        static mut HUGE: HugeMmu;
        pub fn main() {
            HUGE = HugeMmu { .. };
            HUGE = HugeMmu {
                main_ram: [0u8; 49152],
                aux_ram: [0u8; 49152],
                rom: [0u8; 45056],
            };
        }
    "#;
    let errs = crate::compile_str(0, huge_struct).expect_err("oversized >64KB struct must error");
    assert!(
        errs.iter()
            .any(|e| e.message.contains("exceeds maximum struct layout size")
                && e.message.contains("143360")),
        "expected clean 143360-byte size diagnostic, got: {errs:?}"
    );

    // 3. Recursive struct cycle must emit a clean diagnostic instead of infinite recursion / 0 size.
    let cyclic = r#"
        struct A { b: B }
        struct B { a: A }
        static mut X: A;
        pub fn main() {}
    "#;
    let errs = crate::compile_str(0, cyclic).expect_err("recursive struct cycle must error");
    assert!(
        errs.iter()
            .any(|e| e.message.contains("recursive type definition cycle")),
        "expected cycle diagnostic, got: {errs:?}"
    );
}
