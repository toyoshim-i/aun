//! Items, visibility, attributes and target selection.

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
