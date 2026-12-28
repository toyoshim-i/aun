use super::*;

#[test]
fn parse_phase1_program() {
    let src = r#"
            struct Vec2 {
                x: q8_8,
                y: q8_8,
            }

            extern "asm" {
                fn hal_wait_vsync(prev: u8 in A) -> u16 in DE
                    clobbers(BC, HL, F);
                fn gfx_fill_rect_alu(col: u8 in A, y: u8 in L)
                    requires bank(VramAlu), di
                    clobbers(AF, BC, DE, HL);
            }

            #[test]
            fn add_vec(a: &Vec2, out: &mut Vec2) {
                out.x = a.x +| 1.5q8_8;
                out.y = a.y +% 0.25q8_8;
                io_out(0xFE, 1u8);
                assert!(out.x.int() >= 0);
            }
        "#;

    let file = Parser::parse_str(0, src).expect("parse should succeed");
    assert_eq!(file.items.len(), 3);
    assert!(matches!(file.items[0], Item::Struct(_)));
    assert!(matches!(file.items[1], Item::ExternAsm(_)));
    assert!(matches!(file.items[2], Item::Fn(_)));
}

#[test]
fn extern_asm_omitted_clobbers_defaults_to_caller_saved_and_empty_is_preserved() {
    let src = r#"
            extern "asm" {
                fn omitted_clobbers(x: u8 in A) -> u16 in DE;
                fn explicit_empty() clobbers();
            }
        "#;
    let file = Parser::parse_str(0, src).expect("parse should succeed");
    let Item::ExternAsm(ext) = &file.items[0] else {
        panic!("expected ExternAsm item");
    };
    assert_eq!(ext.fns.len(), 2);
    assert_eq!(ext.fns[0].clobbers, None);
    assert_eq!(ext.fns[1].clobbers.as_deref(), Some(&[][..]));
}

#[test]
fn extern_asm_parses_no_callback_on_block_and_fn() {
    let src = r#"
            #[no_callback]
            extern "asm" {
                fn block_leaf(x: u8 in A) clobbers(BC);
            }
            extern "asm" {
                #[no_callback]
                fn fn_leaf(x: u8 in A) clobbers(BC);
                fn normal_cb(x: u8 in A) clobbers(BC);
            }
        "#;
    let file = Parser::parse_str(0, src).expect("parse should succeed");
    let Item::ExternAsm(b0) = &file.items[0] else {
        panic!("expected ExternAsm item 0");
    };
    assert_eq!(b0.attrs.len(), 1);
    assert_eq!(b0.attrs[0].name, "no_callback");
    let Item::ExternAsm(b1) = &file.items[1] else {
        panic!("expected ExternAsm item 1");
    };
    assert!(b1.attrs.is_empty());
    assert_eq!(b1.fns[0].attrs.len(), 1);
    assert_eq!(b1.fns[0].attrs[0].name, "no_callback");
    assert!(b1.fns[1].attrs.is_empty());
}

#[test]
fn parses_budget_suffix_and_loop_max_iters() {
    let src = r#"
            #[budget(8000T)]
            fn a() {}

            #[budget(vblank = 4500T)]
            fn b() {
                #[max_iters(16)]
                while true {
                    break;
                }
                #[max_iters(4)]
                loop {
                    break;
                }
                #[max_iters(8)]
                for i in 0u8..8u8 {
                }
            }
        "#;
    let file = Parser::parse_str(0, src).expect("parse should succeed");
    let Item::Fn(fa) = &file.items[0] else {
        panic!()
    };
    assert_eq!(fa.attrs[0].name, "budget");
    assert_eq!(fa.attrs[0].args, vec!["8000T"]);

    let Item::Fn(fb) = &file.items[1] else {
        panic!()
    };
    assert_eq!(fb.attrs[0].name, "budget");
    assert_eq!(fb.attrs[0].args, vec!["vblank=4500T"]);
    assert!(matches!(
        fb.body.stmts[0],
        Stmt::While {
            max_iters: Some(16),
            ..
        }
    ));
    assert!(matches!(
        fb.body.stmts[1],
        Stmt::Loop {
            max_iters: Some(4),
            ..
        }
    ));
    assert!(matches!(
        fb.body.stmts[2],
        Stmt::For {
            max_iters: Some(8),
            ..
        }
    ));
}

#[test]
fn parses_loop_unroll_percentage_hints_and_rejects_invalid() {
    let src = r#"
        fn ok() {
            #[unroll(100%)]
            for i in 0u32..25u32 {}
            #[unroll(95%)]
            #[max_iters(32)]
            for j in 0u32..32u32 {}
            #[unroll(0%)]
            while false {}
        }
    "#;
    let file = Parser::parse_str(0, src).expect("parse should succeed");
    let Item::Fn(f) = &file.items[0] else {
        panic!()
    };
    assert!(matches!(
        f.body.stmts[0],
        Stmt::For {
            unroll_pct: Some(100),
            ..
        }
    ));
    assert!(matches!(
        f.body.stmts[1],
        Stmt::For {
            max_iters: Some(32),
            unroll_pct: Some(95),
            ..
        }
    ));
    assert!(matches!(
        f.body.stmts[2],
        Stmt::While {
            unroll_pct: Some(0),
            ..
        }
    ));

    for bad in [
        "fn f() { #[unroll(101%)] for i in 0u32..4u32 {} }",
        "fn f() { #[unroll(50)] for i in 0u32..4u32 {} }",
        "fn f() { #[unroll(-5%)] for i in 0u32..4u32 {} }",
        "fn f() { #[unroll()] for i in 0u32..4u32 {} }",
    ] {
        assert!(
            Parser::parse_str(0, bad).is_err(),
            "expected parse error for `{bad}`"
        );
    }
}

#[test]
fn parse_str_recover_preserves_surrounding_stmts_and_items_on_mid_edit_syntax_error() {
    let src = r#"
        struct Vec2 { x: u8, y: u8 }
        fn work(v: &Vec2) -> u8 {
            let a: u8 = v.x;
            let b = v.;
            let c: u8 = v.y;
            a +% c
        }
        fn after() -> u8 { 42u8 }
    "#;
    let (file, diags) = Parser::parse_str_recover(0, src);
    assert!(!diags.is_empty(), "expected syntax diagnostic for `v.;`");
    // Struct + both functions must still be present in the recovered AST!
    assert_eq!(file.items.len(), 3, "items: {:?}", file.items);
    let Item::Fn(work) = &file.items[1] else {
        panic!("expected recovered fn `work`");
    };
    assert!(
        work.body.stmts.len() >= 2,
        "expected statements before and after broken line to survive recovery, got {:?}",
        work.body.stmts
    );
    assert!(
        work.body.tail.is_some(),
        "expected tail expression `a +% c` to survive recovery"
    );
}

#[test]
fn parse_z80_shadow_regs_in_all_clobbers_positions() {
    let src = r#"
        extern "asm" {
            fn fast_blit(x: u8 in A) clobbers(AF, AF', BC', DE', HL');
        }
        type BlitFn = extern "asm" fn(x: u8 in A) clobbers(AF', HL', B', C');
        #[naked]
        fn raw_swap(x: u8 in A) -> u8 in A clobbers(AF', BC') {
            asm!("ex af, af'\nret\n");
        }
        fn caller() {
            unsafe {
                asm!("ex af, af'\nexx\nexx\nex af, af'\n", clobbers(AF', BC', DE', HL'));
            }
        }
    "#;
    let file = Parser::parse_str(0, src).expect("shadow regs in clobbers must parse");
    let Item::ExternAsm(ext) = &file.items[0] else {
        panic!("expected extern asm");
    };
    assert_eq!(
        ext.fns[0].clobbers.as_deref(),
        Some(
            &[
                "AF".into(),
                "AF'".into(),
                "BC'".into(),
                "DE'".into(),
                "HL'".into()
            ][..]
        )
    );
    let Item::TypeAlias(ta) = &file.items[1] else {
        panic!("expected type alias");
    };
    let TypeExpr::FnPtr { clobbers, .. } = &ta.ty else {
        panic!("expected FnPtr");
    };
    assert_eq!(
        clobbers.as_deref(),
        Some(&["AF'".into(), "HL'".into(), "B'".into(), "C'".into()][..])
    );
    let Item::Fn(raw) = &file.items[2] else {
        panic!("expected naked fn");
    };
    assert_eq!(raw.clobbers, vec!["AF'", "BC'"]);
}
