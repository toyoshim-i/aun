//! Struct, array and bit-field types, their literals and their layout.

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
