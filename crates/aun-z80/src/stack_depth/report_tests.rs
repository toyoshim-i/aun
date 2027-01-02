use super::*;
use crate::lir::parse_zilog_to_lir;

#[test]
fn unknown_dependencies_do_not_hide_known_function_bounds() {
    let program = aun_front::compile_str(0, "pub fn unknown() {} pub fn known() {}").unwrap();
    let items = parse_zilog_to_lir("unknown:\n call ext\n ret\nknown:\n push hl\n pop hl\n ret\n");
    let report = analyze_program(&items, &program, &[]);
    assert_eq!(report.max_stack_bytes, None);
    assert_eq!(report.known_stack_bytes, 4);
    assert_eq!(report.function_bounds.get("known"), Some(&4));
    assert!(!report.function_bounds.contains_key("unknown"));
    assert!(report.unknowns.iter().any(|u| u.symbol == "ext"));
    assert!(report.unknowns.iter().any(|u| u.symbol == "unknown"));
}

#[test]
fn return_based_dispatch_is_not_mistaken_for_a_return() {
    let items = parse_zilog_to_lir(
        "caller:\n push ix\n call dispatch\n pop ix\n ret\ndispatch:\n push hl\n pop hl\n push de\n ret\nhandler:\n push ix\n push hl\n pop hl\n pop ix\n ret\n",
    );
    assert!(StackDepths::new(&items).depth("caller").is_err());
    let mut analyzer = StackDepths::new(&items).with_indirect_targets(vec!["handler".into()]);
    assert_eq!(analyzer.depth("caller"), Ok(8)); // Plus the caller's 2-byte return address.
    for body in ["ex (sp), hl\n ret", "pop hl\n push de\n ret"] {
        let items = parse_zilog_to_lir(&format!("f:\n {body}\n"));
        assert!(StackDepths::new(&items).depth("f").is_err(), "{body}");
    }
    let staging = parse_zilog_to_lir("f:\n push de\n ex (sp), hl\n pop de\n ret\n");
    assert_eq!(StackDepths::new(&staging).depth("f"), Ok(2));
}

#[test]
fn changing_an_explicit_target_contract_invalidates_cached_depths() {
    let items = parse_zilog_to_lir("f:\n jp (hl)\ng:\n ret\nh:\n push bc\n pop bc\n ret\n");
    let mut analyzer = StackDepths::new(&items).with_indirect_targets(vec!["g".into()]);
    assert_eq!(analyzer.depth("f"), Ok(0));
    let mut analyzer = analyzer.with_indirect_targets(vec!["h".into()]);
    assert_eq!(analyzer.depth("f"), Ok(2));
}

#[test]
fn recursion_numeric_targets_and_empty_indirect_sets_are_explicit_unknowns() {
    let program = aun_front::compile_str(0, "pub fn f() {}").unwrap();
    for body in [
        "call f\n ret",
        "call 0x1234\n ret",
        "jp (hl)",
        "ld hl, g\n jp (hl)\ng:\n ret",
        "ld sp, hl\n ret",
    ] {
        let items = parse_zilog_to_lir(&format!("f:\n {body}\n"));
        let report = analyze_program(&items, &program, &[]);
        assert!(report.max_stack_bytes.is_none(), "{body}");
        assert!(!report.unknowns.is_empty(), "{body}");
    }
    let tail = parse_zilog_to_lir("f:\n jp f\n");
    assert_eq!(
        analyze_program(&tail, &program, &[]).max_stack_bytes,
        Some(2)
    );
}

#[test]
fn managed_stack_accumulates_across_unmanaged_calls_and_formats_display() {
    let program = aun_front::compile_str(0, "pub fn outer() { inner(); } fn inner() {}").unwrap();
    // outer: entry(2) + push ix(2) + call inner(2) + inner[push bc(2) + call ext(2) + push de(2)] = 10 B
    let items = parse_zilog_to_lir(
        "outer:\n push ix\n call inner\n pop ix\n ret\ninner:\n push bc\n call ext\n push de\n pop de\n pop bc\n ret\n",
    );
    let report = analyze_program(&items, &program, &[]);
    assert_eq!(report.max_stack_bytes, None);
    assert_eq!(report.known_stack_bytes, 10);
    assert_eq!(report.to_string(), "unknown (10 + unmanaged)");
    assert!(report.unknowns.iter().any(|u| u.symbol == "ext"));
    assert!(!report.function_bounds.contains_key("outer"));
    assert!(!report.function_bounds.contains_key("inner"));
}

#[test]
fn issue133_analyzes_linked_external_asm_and_tracks_user_assumptions() {
    // 1. Linked external `.s` body is analyzed automatically without assumptions.
    let src = r#"
        extern "asm" {
            fn _hal_put(v: u8 in a) clobbers(af, bc);
        }
        pub fn main() {
            _hal_put(1u8);
        }
    "#;
    let program = aun_front::compile_str(0, src).unwrap();
    let ext_s = "\
        .area _DATA\n\
        _buf: .ds 4\n\
        .area _CODE\n\
        .globl _hal_put\n\
        _hal_put::\n\
            push bc\n\
            ld a, #0x42\n\
            out (0x40), a\n\
            call local_helper\n\
            pop bc\n\
            ret\n\
        local_helper:\n\
            push de\n\
        00001$:\n\
            djnz 00001$\n\
            pop de\n\
            ret\n\
    ";
    let mut items = parse_zilog_to_lir("main:\n call _hal_put\n ret\n");
    items.extend(parse_external_asm_for_stack(0, ext_s));
    let report = analyze_program(&items, &program, &[]);
    // main(2) + call _hal_put(2) + push bc(2) + call local_helper(2) + push de(2) = 10 B
    assert_eq!(
        report.max_stack_bytes,
        Some(10),
        "unknowns: {:?}",
        report.unknowns
    );
    assert!(report.unknowns.is_empty());
    assert!(report.assumptions.is_empty());

    // 2. Out-of-image fixed target (`#[stack(24)]`) + indirect dispatch contract (`[stack.indirect]`).
    let src2 = r#"
        extern "asm" {
            #[stack(24)]
            fn _ct_call(v: u8 in a) @ 0xC000 clobbers(af);
        }
        pub fn main() {
            _ct_call(1u8);
        }
        pub fn dispatch() {}
        pub fn h1() {}
    "#;
    let program2 = aun_front::compile_str(0, src2).unwrap();
    let items2 = parse_zilog_to_lir(
        "main:\n call 0xC000\n ret\ndispatch:\n jp (iy)\nh1:\n push ix\n pop ix\n ret\n",
    );
    let mut contract = StackContract::default();
    contract
        .indirect_targets
        .insert("dispatch".into(), vec!["h1".into()]);
    let report2 = analyze_program_with_contract(&items2, &program2, &[], &contract);
    // main: entry(2) + call 0xC000(2) + stack(24) = 28 B; dispatch: entry(2) + h1(2) = 4 B
    assert_eq!(
        report2.max_stack_bytes,
        Some(28),
        "unknowns: {:?}",
        report2.unknowns
    );
    assert!(report2.unknowns.is_empty());
    assert_eq!(report2.assumptions.len(), 2);
    assert!(report2.to_string().contains("28 (with 2 assumption(s))"));
}

#[test]
fn issue207_tracks_saved_return_in_sdcccall_entry_wrappers() {
    let src = r#"
        target pc88 : z80 {
            space Ram @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF80..0xBFFF;
        }
        #[inline(never)]
        pub fn mix(a: u16, b: u8) -> u8 { (a as u8) +% b }
        #[inline(never)]
        pub fn mix16(a: u16, b: u8) -> u16 { a +% (b as u16) }
        #[inline(never)]
        pub fn mix3(a: u16, b: u16, c: u16) -> u16 { a +% b +% c }
    "#;
    for opt_goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut program = aun_front::compile_str(0, src).unwrap();
        program.opt_goal = opt_goal;
        let (_sdas, _ram, analysis) =
            crate::compile_z80_sdasz80("abi_stack", &program, crate::CompileOptions::release())
                .unwrap();
        assert!(
            analysis.unknowns.is_empty(),
            "opt_goal={opt_goal:?} had unknowns: {:?}",
            analysis.unknowns
        );
        assert!(
            analysis.max_stack_bytes.is_some(),
            "opt_goal={opt_goal:?} had unknown max_stack_bytes"
        );
        assert_eq!(analysis.function_bounds.get("_mix"), Some(&2));
    }

    // Clobbering (including in a nested call), escaping at the root, or restoring
    // below entry SP must stay unknown.
    for (name, asm) in [
        ("clobber", "f:\n pop iy\n ld iy, 0\n push iy\n ret\n"),
        (
            "call_clobbers_saved",
            "f:\n pop iy\n call g\n push iy\n ret\ng:\n ld iy, 0\n ret\n",
        ),
        ("ret_while_saved", "f:\n pop iy\n ret\n"),
        (
            "restore_below_entry",
            "f:\n pop iy\n push af\n push iy\n ret\n",
        ),
    ] {
        let items = parse_zilog_to_lir(asm);
        let mut analyzer = StackDepths::new(&items);
        assert!(
            analyzer.depth("f").is_err(),
            "case `{name}` should remain unknown"
        );
    }
}

#[test]
fn issue234_callee_cleanup_extern_stack_args_on_linked_and_contracted_externs() {
    let src = r#"
        extern "asm" {
            #[stack(6)]
            fn ext_contracted(a: u8 in a, b: u8 in stack, c: u16 in stack) clobbers(af, bc, de, hl);
            fn ext_linked(a: u8 in a, b: u8 in stack, c: u16 in stack) clobbers(af, bc, de, hl);
        }
        pub fn main() {
            ext_contracted(1u8, 2u8, 3u16);
            ext_linked(4u8, 5u8, 6u16);
        }
    "#;
    let program = aun_front::compile_str(0, src).unwrap();
    // Both extern labels are present in the analyzed LIR (linked `.s`), so `is_extern()` is false.
    // Caller pushes 2B (`push hl`) + 1B (`push af; inc sp`) = 3B before each call and relies on
    // callee cleanup (SDCC `--sdcccall 1`).
    let asm = "\
main:
 push hl
 push af
 inc sp
 call ext_contracted
 push hl
 push af
 inc sp
 call ext_linked
 ret
ext_contracted:
 pop iy
 inc sp
 inc sp
 inc sp
 push iy
 ret
ext_linked:
 pop iy
 inc sp
 inc sp
 inc sp
 push iy
 push bc
 pop bc
 ret
";
    let items = parse_zilog_to_lir(asm);
    let report = analyze_program(&items, &program, &[]);
    assert!(
        report.unknowns.is_empty(),
        "linked callee-cleanup externs must not cause false unknowns: {:?}",
        report.unknowns
    );
    // main: entry(2) + max(args(3)+call(2)+contract(6)=11, args(3)+call(2)+linked(2)=7) = 13 B
    assert_eq!(report.max_stack_bytes, Some(13));
}

#[test]
fn issue234_patchable_dispatch_auto_binds_stubs_without_manual_contract() {
    let src = r#"
        target pc88 : z80 {
            space Ram @ 0x0100..0xBFFF;
            stack MainStack @ 0xBF80..0xBFFF;
        }
        #[dispatch(patchable)]
        machine Multi {
            state A;
            state B;
            on A {
                fn step(&mut self, v: u8) -> u8 { v +% 1u8 }
                fn aux(&mut self, v: u8) -> u8 { v +% 2u8 }
            }
            on B {
                fn step(&mut self, v: u8) -> u8 { v +% 3u8 }
                fn aux(&mut self, v: u8) -> u8 { v +% 4u8 }
            }
        }
        #[dispatch(patchable)]
        machine Single {
            state X;
            state Y;
            on X {
                fn tick(&mut self, v: u8) -> u8 { v +% 10u8 }
            }
            on Y {
                fn tick(&mut self, v: u8) -> u8 { v +% 20u8 }
            }
        }
        pub fn main() -> u8 {
            let mut m: Multi = Multi::new();
            let a = m.step(1u8);
            m.transit(B {});
            let b = m.aux(a);
            let mut s: Single = Single::new();
            let c = s.tick(b);
            s.transit(Y {});
            s.tick(c)
        }
    "#;
    let program = aun_front::compile_str(0, src).unwrap();
    let (_sdas, _ram, analysis) = crate::compile_z80_sdasz80(
        "patchable_stack",
        &program,
        crate::CompileOptions::release(),
    )
    .unwrap();
    assert!(
        analysis.unknowns.is_empty(),
        "patchable dispatch stubs must auto-bind without manual [stack.indirect]: {:?}",
        analysis.unknowns
    );
    assert!(
        analysis.max_stack_bytes.is_some(),
        "expected proven max_stack_bytes"
    );
    assert!(
        analysis.assumptions.is_empty(),
        "compiler-proven patchable dispatch must not be reported as user assumptions: {:?}",
        analysis.assumptions
    );
}

#[test]
fn issues493_to_495_naked_dot_rel_and_inline_arg_stack_analysis() {
    // #493: #[naked] fn body with push hl; pop hl; ret -> proven bound (2 bytes + call)
    // #494: jr .+2 inside asm! resolves cleanly
    let src = r#"
        static mut OUT: u16 = 0u16;

        #[naked]
        fn rand16() -> u16 in DE clobbers(A, D, E, H, L, F) {
            unsafe {
                asm!(
                    "push hl",
                    "ld de, 0x1234",
                    "pop hl",
                    "ret",
                );
            }
        }

        fn delay() {
            unsafe { asm!("jr .+2", clobbers()); }
        }

        #[export("_main")]
        pub fn main() {
            delay();
            OUT = rand16();
        }
    "#;
    let program = aun_front::compile_str(0, src).unwrap();
    let (_sdas, _ram, analysis) =
        crate::compile_z80_sdasz80("naked_dot", &program, crate::CompileOptions::release())
            .unwrap();
    assert!(
        analysis.unknowns.is_empty(),
        "#493/#494: expected zero stack unknowns, got: {:?}",
        analysis.unknowns
    );
    assert!(
        analysis.max_stack_bytes.is_some(),
        "#493/#494: expected proven max_stack_bytes"
    );

    assert_eq!(
        analysis.function_bounds.get("rand16"),
        Some(&4),
        "{analysis:?}"
    );

    // #495: pop hl; inc hl; ...; push hl; jp target keeps depth balanced.
    let ext_s = "\
    .area _CODE
    .globl _key_edge, ___aun_out_ia_1, _caller
_key_edge:
    ret
___aun_out_ia_1:
    pop hl
    ld a, (hl)
    inc hl
    ld e, (hl)
    inc hl
    push hl
    jp _key_edge
_caller:
    call ___aun_out_ia_1
    .db 0x04, 0x02
    ret
";
    let items = parse_external_asm_for_stack(0, ext_s);
    let ir = IrProgram::default();
    let out = analyze_program_with_contract(&items, &ir, &[], &StackContract::default());
    assert!(
        out.unknowns.is_empty(),
        "#495: expected __aun_out_ia_1 inline-arg idiom to resolve cleanly: {:?}",
        out.unknowns
    );
}

#[test]
fn issues505_506_callee_cleanup_returns_and_inline_argument_callers() {
    let analyze = |src: &str| {
        let program = aun_front::compile_str(0, src).unwrap();
        crate::compile_z80_sdasz80("i505", &program, crate::CompileOptions::release())
            .unwrap()
            .2
    };
    // #506: the caller resumes after the inline byte the helper skips.
    let a = analyze(
        r#"
        static mut OUT: u8 = 0u8;
        #[naked]
        fn ia_byte() clobbers(A, H, L, F) {
            unsafe {
                asm!("pop hl", "ld a, (hl)", "inc hl", "push hl", "ld ({OUT}), a", "ret");
            }
        }
        #[export("_main")]
        pub fn main() {
            unsafe { asm!("call {ia_byte}", ".db 0x05", clobbers(A, H, L, F)); }
        }
    "#,
    );
    assert!(a.unknowns.is_empty(), "#506: {:?}", a.unknowns);
    assert!(a.max_stack_bytes.is_some());

    // #505: pop the return address, drop one stack argument, return via `jp (hl)`.
    let a = analyze(
        r#"
        static mut OUT: u8 = 0u8;
        #[naked]
        fn take_arg() clobbers(A, B, C, H, L, F) {
            unsafe { asm!("pop hl", "pop bc", "jp (hl)"); }
        }
        #[export("_main")]
        pub fn main() {
            unsafe {
                asm!("ld bc, 7", "push bc", "call {take_arg}", clobbers(A, B, C, H, L, F));
            }
            OUT = 1u8;
        }
    "#,
    );
    assert!(a.unknowns.is_empty(), "#505: {:?}", a.unknowns);

    // Shapes from the issue: multi-word cleanup through IX, `ex (sp), hl; ret`, and a
    // caller whose SP must come back balanced (a 6-byte leak would make `ret` unknown).
    let ext_s = "\
    .area _CODE
    .globl _spawn, _swap_ret, _caller, _ia2
_spawn:
    pop ix
    pop hl
    pop bc
    jp (ix)
_ex_ret:
    pop de
    pop hl
    ex de, hl
    jp (hl)
_swap_ret:
    pop hl
    ex (sp), hl
    ret
_ia2:
    pop hl
    inc hl
    inc hl
    push hl
    ret
_caller:
    ld hl, 1
    push hl
    push hl
    call _spawn
    push hl
    call _swap_ret
    push hl
    call _ex_ret
    call _ia2
    .dw 0x1234
    ret
";
    let items = parse_external_asm_for_stack(0, ext_s);
    let ir = IrProgram::default();
    let mut depths = StackDepths::new(&items);
    assert_eq!(depths.depth("_caller"), Ok(6));
    let out = analyze_program_with_contract(&items, &ir, &[], &StackContract::default());
    assert!(out.unknowns.is_empty(), "#505/#506: {:?}", out.unknowns);

    // Different cleanups on different return paths stay unknown at the call site.
    let ext_s = "\
    .area _CODE
    .globl _mixed, _caller
_mixed:
    pop hl
    jr z, 1$
    pop bc
    jp (hl)
1$:
    jp (hl)
_caller:
    push hl
    call _mixed
    ret
";
    let items = parse_external_asm_for_stack(0, ext_s);
    let mut depths = StackDepths::new(&items);
    let err = depths.depth("_caller").unwrap_err();
    assert!(err.contains("different stack cleanups"), "{err}");
}

#[test]
fn issue513_nested_inline_argument_reader() {
    for reader in [
        "ld a, (hl)\ninc hl\ninc hl\nret",
        "call inner\nret\ninner:\ninc hl\ninc hl\nret",
        "jr z, alt\ninc hl\ninc hl\nret\nalt:\ninc hl\ninc hl\nret",
    ] {
        let src = format!(
            ".area _CODE\n.globl caller\ncaller:\ncall helper\n.dw 0x0105\nret\nhelper:\npop hl\ncall reader\npush hl\nret\nreader:\n{reader}\n"
        );
        let items = parse_external_asm_for_stack(0, &src);
        assert_eq!(
            StackDepths::new(&items).depth("caller"),
            Ok(if reader.contains("call inner") { 4 } else { 2 }),
            "{src}"
        );
    }
    for reader in [
        "ld hl, 2\nret",
        "inc l\nret",
        "jr z, alt\ninc hl\nalt:\ninc hl\nret",
        "call reader\nret",
        "call missing\nret",
        "inc hl\nret",
    ] {
        let src = format!(
            ".area _CODE\n.globl caller\ncaller:\ncall helper\n.dw 0x0105\nret\nhelper:\npop hl\ncall reader\npush hl\nret\nreader:\n{reader}\n"
        );
        let items = parse_external_asm_for_stack(0, &src);
        assert!(StackDepths::new(&items).depth("caller").is_err(), "{src}");
    }
}

#[test]
fn issue514_escape_resumes_in_each_callers_frame() {
    let items = crate::lir::parse_zilog_to_lir(
        "draw:\npush hl\ncall tail\ncall tail\njp done\ntail:\nor a\nret nz\npop hl\njp done\ndone:\npop hl\nret\n",
    );
    assert_eq!(StackDepths::new(&items).depth("draw"), Ok(4));
    assert!(StackDepths::new(&items).depth("tail").is_err());

    // The same escape target can run at different depths. The second caller has
    // insufficient stack data for the epilogue and must not inherit draw's bound.
    let items = crate::lir::parse_zilog_to_lir(
        "good:\npush bc\ncall tail\npop bc\nret\nbad:\ncall tail\nret\ntail:\npop hl\nexx\njp done\ndone:\npop bc\nret\n",
    );
    let mut depths = StackDepths::new(&items);
    assert_eq!(depths.depth("good"), Ok(4));
    assert!(depths.depth("bad").is_err());

    let program = aun_front::compile_str(
        0,
        r#"
        static mut OUT: u8 = 0u8;
        #[naked]
        fn draw() clobbers(A, H, L, F) {
            unsafe { asm!("push hl", "call .Ltail", "ld a, 1", "ld ({OUT}), a",
                "jp .Ldone", ".Ltail:", "or a", "ret nz", "pop hl", "jp .Ldone",
                ".Ldone:", "pop hl", "ret"); }
        }
        #[export("_main")]
        pub fn main() { draw(); }
    "#,
    )
    .unwrap();
    let report = crate::compile_z80_sdasz80("i514", &program, crate::CompileOptions::release())
        .unwrap()
        .2;
    assert!(report.unknowns.is_empty(), "{:?}", report.unknowns);
}

#[test]
fn issue513_compiled_nested_inline_reader_has_known_stack() {
    let program = aun_front::compile_str(
        0,
        r#"
        static mut OUT: u8 = 0u8;
        #[naked]
        fn read2() clobbers(A, H, L, F) {
            unsafe { asm!("ld a, (hl)", "inc hl", "inc hl", "ret"); }
        }
        #[naked]
        fn nested() clobbers(A, H, L, F) {
            unsafe { asm!("pop hl", "call {read2}", "push hl", "ld ({OUT}), a", "ret"); }
        }
        #[export("_main")]
        pub fn main() { unsafe { asm!("call {nested}", ".dw 0x0105", clobbers(A, H, L, F)); } }
    "#,
    )
    .unwrap();
    let report = crate::compile_z80_sdasz80("i513", &program, crate::CompileOptions::release())
        .unwrap()
        .2;
    assert!(report.unknowns.is_empty(), "{:?}", report.unknowns);
    assert!(report.max_stack_bytes.is_some());
}

#[test]
fn issue517_jump_table_dispatch_with_live_pushes_follows_every_entry() {
    let src = "\
f:
 push ix
 cp 2
 jp nc, def
 ld hl, tbl
 jp __aun_jtbl_dispatch
a0:
 push bc
 pop bc
 pop ix
 ret
a1:
 pop ix
 ret
def:
 pop ix
 ret
__aun_jtbl_dispatch:
 add a, a
 ld e, a
 ld d, 0
 add hl, de
 ld e, (hl)
 inc hl
 ld d, (hl)
 ex de, hl
 jp (hl)
tbl:
 .dw a0, a1
";
    let items = parse_zilog_to_lir(src);
    assert_eq!(StackDepths::new(&items).depth("f"), Ok(4));
    // An entry that leaves the frame unbalanced is still caught.
    let bad = parse_zilog_to_lir(&src.replace("a1:\n pop ix\n ret", "a1:\n ret"));
    assert!(StackDepths::new(&bad).depth("f").is_err());
    // Without the table load in HL the dispatch stays an unknown indirect jump.
    let unknown = parse_zilog_to_lir(&src.replace(" ld hl, tbl\n", " ld hl, tbl\n inc hl\n"));
    assert!(StackDepths::new(&unknown).depth("f").is_err());
}

#[test]
fn issue518_computed_jump_into_local_block_keeps_frame_depth() {
    let program = aun_front::compile_str(
        0,
        r#"
        static mut OUT: u8 = 0u8;
        static mut SRC: [u8; 8] = [0u8; 8];
        static mut DST: [u8; 8] = [0u8; 8];
        #[naked]
        fn copy_n(n: u8 in B) clobbers(A, B, C, D, E, H, L, F) {
            unsafe {
                asm!(
                    "push iy",
                    "ld a, 8",
                    "sub b",
                    "add a, a",
                    "ld c, a",
                    "ld b, 0",
                    "ld iy, .Lblk",
                    "add iy, bc",
                    "ld hl, {SRC}",
                    "ld de, {DST}",
                    "jp (iy)",
                    ".Lblk:",
                    "ldi", "ldi", "ldi", "ldi", "ldi", "ldi", "ldi", "ldi",
                    "pop iy",
                    "ret",
                );
            }
        }
        #[export("_main")]
        pub fn main() { copy_n(3u8); OUT = DST[0]; }
    "#,
    )
    .unwrap();
    let report = crate::compile_z80_sdasz80("i518", &program, crate::CompileOptions::release())
        .unwrap()
        .2;
    assert!(report.unknowns.is_empty(), "{:?}", report.unknowns);
    assert!(report.max_stack_bytes.is_some());

    // A block that starts with a push has no neutral entry run: still unknown.
    let items = parse_zilog_to_lir(
        "g:\n push iy\n ld iy, blk\n add iy, bc\n jp (iy)\nblk:\n push bc\n pop bc\n pop iy\n ret\n",
    );
    assert!(StackDepths::new(&items).depth("g").is_err());
    let ok = parse_zilog_to_lir(
        "g:\n push iy\n ld iy, blk\n add iy, bc\n jp (iy)\nblk:\n nop\n nop\n pop iy\n ret\n",
    );
    assert_eq!(StackDepths::new(&ok).depth("g"), Ok(2));

    // The jump sits on a loop head that the block branches back to (the bbb88 LDI slide).
    let looped = "g:\n push iy\n jr z, other\n ld iy, blk\n add iy, bc\nlp:\n jp (iy)\nblk:\n nop\n nop\n dec a\n jr nz, lp\n pop iy\n ret\nother:\n pop iy\n ret\n";
    assert_eq!(
        StackDepths::new(&parse_zilog_to_lir(looped)).depth("g"),
        Ok(2)
    );
    // A path that reaches the jump with another IY value must not be resolved.
    let merged = looped.replace("jr z, other\n", "ld iy, 0x1234\n jr z, lp\n");
    assert!(
        StackDepths::new(&parse_zilog_to_lir(&merged))
            .depth("g")
            .is_err()
    );
}

#[test]
fn issue518_caller_supplied_step_label_is_measured_in_the_callers_context() {
    let src = "\
main:
 ld ix, srl3
 call wr5
 ld ix, srl1
 call wr5
 ret
top:
 ld ix, srl3
 call outer
 ret
outer:
 push bc
 call wr5
 pop bc
 ret
wr5:
 push hl
 ld b, 5
wlp:
 ld a, (de)
 inc de
 jp (ix)
srl3:
 srl a
 push de
 pop de
 djnz wlp
 pop hl
 ret
srl1:
 srl a
 djnz wlp
 pop hl
 ret
";
    let items = parse_zilog_to_lir(src);
    let mut sd = StackDepths::new(&items);
    // Alone, the step routine depends on the IX its caller passes.
    let alone = sd.depth("wr5").unwrap_err();
    assert!(alone.contains("receives in ix"), "{alone}");
    assert!(sd.depth("outer").is_err());
    // call (2) + push hl (2) + push de in the srl3 step (2).
    assert_eq!(sd.depth("main"), Ok(6));
    // Passed through `outer`: call (2) + push bc (2) + call (2) + push hl (2) + push de (2).
    assert_eq!(sd.depth("top"), Ok(10));

    // A call in between keeps the label only if the callee provably leaves IX alone.
    let with_call = |other: &str| {
        let s = src.replace(
            "main:\n ld ix, srl3\n call wr5",
            "main:\n ld ix, srl3\n call other\n call wr5",
        ) + other;
        StackDepths::new(&parse_zilog_to_lir(&s)).depth("main")
    };
    assert_eq!(with_call("other:\n ld a, 1\n ret\n"), Ok(6));
    assert!(with_call("other:\n ld ix, 0\n ret\n").is_err());
    assert!(with_call("other:\n call ext\n ret\n").is_err());
    // The step routine itself only jumps through IX, so a second call still knows it.
    let twice = src.replace(" call wr5\n ld ix, srl1\n", " call wr5\n call wr5\n");
    assert_eq!(
        StackDepths::new(&parse_zilog_to_lir(&twice)).depth("main"),
        Ok(6)
    );
}

#[test]
fn issue524_trampoline() {
    let program = aun_front::compile_str(
        0,
        r#"static mut OUT: u8 = 0u8;
static mut SRC: [u8; 16] = [0u8; 16];
static mut DST: [u8; 16] = [0u8; 16];

#[naked]
fn copy_n(n: u8 in A) clobbers(A, B, C, D, E, H, L, F) {
    unsafe {
        asm!(
            "ld hl, {SRC}",
            "ld de, {DST}",
            "push iy",
            "push af",
            "neg",
            "and 0x07",
            "add a, a",
            "ld c, a",
            "ld b, 0",
            "ld iy, .Lldi8",
            "add iy, bc",
            "pop af",
            "ld c, a",
            "call .Lcall_iy",
            "pop iy",
            "ret",
            ".Lcall_iy:",
            "jp (iy)",
            ".Lldi8:",
            "ldi", "ldi", "ldi", "ldi", "ldi", "ldi", "ldi", "ldi",
            "jp pe, .Lldi8",
            "ret",
        );
    }
}

#[export("_main")]
pub fn main() { copy_n(5u8); OUT = DST[0]; }
"#,
    )
    .unwrap();
    let (asm, _, report) =
        crate::compile_z80_sdasz80("callback", &program, crate::CompileOptions::release()).unwrap();
    assert!(report.unknowns.is_empty(), "{report:?}\n{asm}");
    assert!(report.max_stack_bytes.is_some());
}

#[test]
fn issue524_entry() {
    let program = aun_front::compile_str(
        0,
        r#"static mut OUT: u8 = 0u8;
static mut SRC: [u8; 8] = [0u8; 8];

#[naked]
fn run5() clobbers(A, B, D, E, H, L, F) {
    unsafe {
        asm!(
            "push hl",
            "ld b, 5",
            ".Lwlp:",
            "ld a, (de)",
            "inc de",
            "jp (ix)",
            ".Lsrl3:",
            "srl a", "srl a", "srl a",
            "ld (hl), a",
            "inc hl",
            "djnz .Lwlp",
            "pop hl",
            "ret",
            ".Lplain:",
            "ld (hl), a",
            "inc hl",
            "djnz .Lwlp",
            "pop hl",
            "ret",
            "_run5_use_srl3::",
            "push ix",
            "ld ix, .Lsrl3",
            "ld de, {SRC}",
            "ld hl, {OUT}",
            "call {run5}",
            "pop ix",
            "ret",
        );
    }
}

#[naked]
fn use_srl3() clobbers(A, B, D, E, H, L, F) {
    unsafe { asm!("jp _run5_use_srl3"); }
}

#[export("_main")]
pub fn main() { use_srl3(); }
"#,
    )
    .unwrap();
    let (asm, _, report) =
        crate::compile_z80_sdasz80("callback", &program, crate::CompileOptions::release()).unwrap();
    assert!(report.unknowns.is_empty(), "{report:?}\n{asm}");
    assert!(report.max_stack_bytes.is_some());
}

#[test]
fn issue525_stack_args() {
    let program = aun_front::compile_str(0, r#"static mut OUT: u16 = 0u16;

#[stack(4)]
pub type BlipFn = extern "asm" fn(ch: u8 in A, ticks: u16 in stack) clobbers(A, B, C, D, E, H, L, F);

#[naked]
fn blip(ch: u8 in A, ticks: u16 in stack) clobbers(A, B, C, D, E, H, L, F) {
    unsafe {
        asm!(
            "pop hl",
            "pop bc",
            "ld ({OUT}), bc",
            "jp (hl)",
        );
    }
}

static mut CB: BlipFn = blip;

#[export("_main")]
pub fn main() {
    let mut i: u8 = 0u8;
    while i < 3u8 {
        CB(i, 0x020Bu16);
        i = i + 1u8;
    }
}
"#).unwrap();
    let (asm, _, report) =
        crate::compile_z80_sdasz80("callback", &program, crate::CompileOptions::release()).unwrap();
    assert!(report.unknowns.is_empty(), "{report:?}\n{asm}");
    // VMIR keeps loop counter `i` in shadow `C'` across the `clobbers(A..L, F)` indirect
    // stack-arg call (2B entry + 2B pushed `ticks` + 2B call + 4B `#[stack(4)]` = 10B).
    assert_eq!(report.max_stack_bytes, Some(10), "\n{asm}");
    let mut no_shadow = crate::CompileOptions::release();
    no_shadow.no_shadow_regs = true;
    let (asm_ns, _, report_ns) =
        crate::compile_z80_sdasz80("callback", &program, no_shadow).unwrap();
    assert!(report_ns.unknowns.is_empty(), "{report_ns:?}\n{asm_ns}");
    assert!(
        matches!(report_ns.max_stack_bytes, Some(10 | 12)),
        "unexpected --no-shadow-regs stack depth: {:?}\n{asm_ns}",
        report_ns.max_stack_bytes
    );
    assert!(
        report
            .assumptions
            .iter()
            .any(|a| a.detail.contains("#[stack(4)]"))
    );
}

#[test]
fn issue526_check_pointer_contract() {
    let src = r#"static mut OUT: u16 = 0u16;

#[stack(4)]
pub type BlipFn = extern "asm" fn(ch: u8 in A) clobbers(A, B, C, D, E, H, L, F);

#[naked]
fn blip(ch: u8 in A) clobbers(A, B, C, D, E, H, L, F) {
    unsafe {
        asm!(
            "push af", "push bc", "push de", "push hl", "pop hl", "pop de", "pop bc", "pop af",
            "ld ({OUT}), bc",
            "ret",
        );
    }
}

static mut CB: BlipFn = blip;

#[export("_main")]
pub fn main() {
    let mut i: u8 = 0u8;
    while i < 3u8 {
        CB(i);
        i = i + 1u8;
    }
}
"#;
    let unknown = aun_front::compile_str(0, src).unwrap();
    let mut warnings = Vec::new();
    let mut analysis = StackAnalysis::default();
    analysis
        .check_fn_targets(&unknown, Some(&mut warnings))
        .unwrap();
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("blip") && w.contains("unknown"))
    );
    assert!(analysis.verified_targets.is_empty());
    for src in [
        src.to_string(),
        src.replace("static mut CB: BlipFn = blip;", "struct Api { cb: BlipFn }\nstatic mut CB: BlipFn;\nstatic mut API: Api = Api { cb: blip };"),
        src.replace("static mut CB: BlipFn = blip;", "struct Api { pad: u8, cb: BlipFn }\nstatic mut API: Api;")
            .replace("CB(i);", "API.cb = blip; API.cb(i);"),
        src.replace(" = blip;", ";")
            .replace("CB(i);", "CB = blip; CB(i);"),
    ] {
        let compile = |s: &str| {
            let program = aun_front::compile_str(0, s).unwrap();
            crate::compile_z80_sdasz80("callback", &program, crate::CompileOptions::release())
        };
        let err = compile(&src).unwrap_err();
        assert!(
            err.contains("blip") && err.contains("needs 8") && err.contains("stack(4)"),
            "{err}"
        );
        let (_,_,report)=compile(&src.replace("stack(4)", "stack(8)")).unwrap();
        assert!(report.verified_targets.contains(&("blip".into(),8)));
        if src.contains("= blip; CB(") || src.contains("= blip; API.") {
            assert!(!report.assumptions.iter().any(|a| a.detail.contains("typed function pointer")), "{report:?}");
        }
    }
}

#[test]
fn issue526_verify_merged_targets_per_trampoline() {
    use aun_ir::{IntType, IrFnPtrSig, IrFnTarget, IrInst, IrType};
    let mut p = aun_front::compile_str(0, "pub fn a() {} pub fn b() {}").unwrap();
    for reg in ["hl", "stack"] {
        p.fn_ptr_sigs.push(IrFnPtrSig {
            params: vec![(IrType::Int(IntType::U16), reg.into())],
            ret: None,
            clobbers: None,
            requires_di: false,
            requires_banks: vec![],
            wcet_tstates: None,
            stack_bytes: Some(8),
        });
    }
    let call = |addr, sig| IrInst::CallIndirect {
        addr,
        sig: Some(sig),
        dst: None,
        args: vec![],
    };
    p.functions[0].blocks[0].insts = vec![
        IrInst::AddrFn {
            dst: 1,
            target: IrFnTarget::Fn(0),
        },
        IrInst::AddrFn {
            dst: 2,
            target: IrFnTarget::Fn(1),
        },
        IrInst::Select {
            dst: 3,
            cond: 0,
            true_val: 1,
            false_val: 2,
            ty: IrType::FnPtr(0),
        },
        IrInst::Phi {
            dst: 4,
            incoming: vec![(0, 1), (1, 3)],
            ty: IrType::FnPtr(0),
        },
        call(4, 0),
        call(5, 1),
    ];
    let mut report = StackAnalysis::default();
    for symbol in ["__aun_jp_hl", "__aun_jp_iy_sig1"] {
        report.assumptions.push(StackAssumption {
            symbol: symbol.into(),
            detail: "declared #[stack(8)] on typed function pointer(s)".into(),
        });
    }
    p.fn_stack_checks.insert(("a".into(), 8));
    p.fn_stack_checks.insert(("b".into(), 8));
    report.function_bounds.insert("a".into(), 10);
    report.check_fn_targets(&p, Some(&mut vec![])).unwrap();
    assert_eq!(report.assumptions.len(), 2);
    report.function_bounds.insert("b".into(), 8);
    report.check_fn_targets(&p, None).unwrap();
    assert_eq!(report.assumptions.len(), 1);
    assert_eq!(report.assumptions[0].symbol, "__aun_jp_iy_sig1");
}

#[test]
fn issue526_verify_callbacks_across_branches_and_loops() {
    let compile = |s: &str| {
        let program = aun_front::compile_str(0, s).unwrap();
        crate::compile_z80_sdasz80("callback", &program, crate::CompileOptions::release())
    };
    let header = r#"static mut OUT: u16 = 0u16;
static mut FLAG: u8 = 0u8;

#[stack(8)]
pub type BlipFn = extern "asm" fn(ch: u8 in A) clobbers(A, B, C, D, E, H, L, F);

#[naked]
fn blip1(ch: u8 in A) clobbers(A, B, C, D, E, H, L, F) {
    unsafe {
        asm!(
            "push bc", "push de", "pop de", "pop bc",
            "ld ({OUT}), bc",
            "ret",
        );
    }
}

#[naked]
fn blip2(ch: u8 in A) clobbers(A, B, C, D, E, H, L, F) {
    unsafe {
        asm!(
            "push af", "push bc", "push de", "push hl", "pop hl", "pop de", "pop bc", "pop af",
            "ld ({OUT}), bc",
            "ret",
        );
    }
}

struct Api { pad: u8, cb: BlipFn }
static mut CB: BlipFn;
"#;

    // Branch join where both arms assign checked callbacks -> verified (no assumption).
    let both_arms = format!(
        "{header}
#[export(\"_main\")]
pub fn main() {{
    if FLAG != 0u8 {{
        CB = blip1;
    }} else {{
        CB = blip2;
    }}
    CB(1u8);
    OUT = 1u16;
}}
"
    );
    let (_, _, report) = compile(&both_arms).unwrap();
    assert!(report.unknowns.is_empty(), "{report:?}");
    assert!(report.verified_targets.contains(&("blip1".into(), 8)));
    assert!(report.verified_targets.contains(&("blip2".into(), 8)));
    assert!(
        !report
            .assumptions
            .iter()
            .any(|a| a.detail.contains("typed function pointer")),
        "{report:?}"
    );

    // Branch join where one arm leaves CB unassigned -> must keep assumption.
    let one_arm = format!(
        "{header}
#[export(\"_main\")]
pub fn main() {{
    if FLAG != 0u8 {{
        CB = blip1;
    }}
    CB(1u8);
    OUT = 1u16;
}}
"
    );
    let (_, _, report) = compile(&one_arm).unwrap();
    assert!(report.unknowns.is_empty(), "{report:?}");
    assert!(
        report
            .assumptions
            .iter()
            .any(|a| a.detail.contains("typed function pointer")),
        "{report:?}"
    );

    // Local non-escaping struct called inside a loop -> verified across loop back-edge.
    let local_loop = format!(
        "{header}
#[export(\"_main\")]
pub fn main() {{
    let mut api: Api = Api {{ pad: 0u8, cb: blip1 }};
    if FLAG != 0u8 {{
        api.cb = blip2;
    }}
    let mut i: u8 = 0u8;
    while i < 3u8 {{
        api.cb(i);
        i = i + 1u8;
    }}
}}
"
    );
    let (_, _, report) = compile(&local_loop).unwrap();
    assert!(report.unknowns.is_empty(), "{report:?}");
    assert!(
        !report
            .assumptions
            .iter()
            .any(|a| a.detail.contains("typed function pointer")),
        "{report:?}"
    );

    // Global CB called inside a loop: callee could mutate global CB on back-edge -> keep assumption.
    let global_loop = format!(
        "{header}
#[export(\"_main\")]
pub fn main() {{
    CB = blip1;
    let mut i: u8 = 0u8;
    while i < 3u8 {{
        CB(i);
        i = i + 1u8;
    }}
}}
"
    );
    let (_, _, report) = compile(&global_loop).unwrap();
    assert!(report.unknowns.is_empty(), "{report:?}");
    assert!(
        report
            .assumptions
            .iter()
            .any(|a| a.detail.contains("typed function pointer")),
        "{report:?}"
    );

    // Escaping local struct passed to a helper -> must keep assumption.
    let escaped_local = format!(
        "{header}
#[inline(never)]
fn touch(p: &mut Api) {{
    p.pad = 1u8;
}}

#[export(\"_main\")]
pub fn main() {{
    let mut api: Api = Api {{ pad: 0u8, cb: blip1 }};
    touch(&mut api);
    api.cb(1u8);
    OUT = 1u16;
}}
"
    );
    let (_, _, report) = compile(&escaped_local).unwrap();
    assert!(report.unknowns.is_empty(), "{report:?}");
    assert!(
        report
            .assumptions
            .iter()
            .any(|a| a.detail.contains("typed function pointer")),
        "{report:?}"
    );
}

#[test]
fn issue531_resolves_relocated_calls_and_jumps_and_rejects_invalid_forms() {
    let ok_src = "\
STUB_ORG = 0xF200
main:
 stub:
  push af
  call 0xF200 + (putcom - stub)
  call $F200 + (getdat - stub)
  call (putdat - stub) + 0xF200
  call STUB_ORG + putdat - stub
  jp z, 0xF200 + (done - stub)
  pop af
  ret
 done:
  pop af
  ret
 putcom:
  push bc
  pop bc
 putdat:
  push de
  pop de
  ret
 getdat:
  ret
";
    let items = parse_zilog_to_lir(ok_src);
    // push af (2) + call putcom (2) + putcom[push bc (2) / pop bc (0) / push de (2)] = 6 bytes.
    assert_eq!(StackDepths::new(&items).depth("main"), Ok(6));

    // Reject invalid forms: extra offset, wrong sign, reversed order, `.org` boundary,
    // `asm!` boundary, duplicate label, missing label, and relocated self-recursion.
    let bad_cases = [
        (
            "extra_offset",
            "f:\n stub:\n call 0xF200 + (h - stub) + 2\n ret\n h:\n ret\n",
        ),
        (
            "wrong_sign",
            "f:\n stub:\n call 0xF200 - (h - stub)\n ret\n h:\n ret\n",
        ),
        (
            "reversed_order",
            "f:\n jp stub\n h:\n ret\n stub:\n call 0xF200 + (h - stub)\n ret\n",
        ),
        (
            "crosses_org",
            "f:\n stub:\n call 0xF200 + (h - stub)\n ret\n.org 0x8000\n h:\n ret\n",
        ),
        (
            "crosses_asm_region",
            "f:\n; @aun:asm_begin\n stub:\n call 0xF200 + (h - stub)\n ret\n; @aun:asm_end\n h:\n ret\n",
        ),
        (
            "duplicate_label",
            "f:\n stub:\n call 0xF200 + (h - stub)\n ret\n h:\n ret\n h:\n ret\n",
        ),
        (
            "missing_label",
            "f:\n stub:\n call 0xF200 + (missing - stub)\n ret\n",
        ),
        (
            "recursive_relocated",
            "f:\n stub:\n call 0xF200 + (h - stub)\n ret\n h:\n call 0xF200 + (h - stub)\n ret\n",
        ),
    ];
    for (name, src) in bad_cases {
        let items = parse_zilog_to_lir(src);
        assert!(
            StackDepths::new(&items).depth("f").is_err(),
            "expected `{name}` to remain unknown"
        );
    }
}

#[test]
fn issue531_compiled_relocated_loader_stub_needs_no_mangled_contracts() {
    let make_src = |extra_helper_inst: &str| {
        format!(
            r#"#[export("_launch_chain_toc")]
pub fn launch_chain_toc() {{
    unsafe {{
        asm!(
            "ld sp, 0xF1FE",
            "ld hl, .Lchain_stub",
            "ld de, 0xF200",
            "ld bc, .Lchain_stub_end - .Lchain_stub",
            "ldir",
            "jp 0xF200",
            ".Lchain_stub:",
            "push af",
            "push bc",
            "push de",
            "call 0xF200 + (.Lcs_putcom - .Lchain_stub)",
            "call 0xF200 + (.Lcs_getdat - .Lchain_stub)",
            "pop de",
            "pop bc",
            "pop af",
            "jr nz, .Lchain_stub",
            "jp 0x0100",
            ".Lcs_putcom:",
            "push af",
            "pop af",
            ".Lcs_putdat:",
            "push af",
            "{extra_helper_inst}",
            "pop af",
            "ret",
            ".Lcs_getdat:",
            "ret",
            ".Lchain_stub_end:",
        );
    }}
}}
"#
        )
    };

    // Subcase A: Only `[stack.switch]` + `"0x0100" = 0` — neither `"0xF200"` nor any
    // mangled `"0xF200 + (...)"` key is needed.
    let mut opts = crate::CompileOptions::release();
    opts.stack_contract
        .noreturn_switches
        .insert("_launch_chain_toc".into());
    opts.stack_contract.extern_bytes.insert("0x0100".into(), 0);
    let program = aun_front::compile_str(0, &make_src("nop")).unwrap();
    let (_, _, report) = crate::compile_z80_sdasz80("loader", &program, opts.clone()).unwrap();
    assert!(report.unknowns.is_empty(), "{report:?}");
    // The return address and the saved `ix`.
    assert_eq!(report.max_stack_bytes, Some(4), "{report:?}");
    // Fresh stack on 0xF1FE: push af/bc/de (6) + call putcom (2) + putcom/putdat push af (2) = 10 B.
    assert_eq!(
        report
            .switch_roots
            .get(&("launch_chain_toc".into(), 0xF1FE)),
        Some(&10),
        "{report:?}"
    );

    // Subcase B: Even when `"0xF200"` itself is contracted, relocated calls inside the stub
    // still resolve without mangled keys, AND an unknown inside a helper is still caught.
    opts.stack_contract.extern_bytes.insert("0xF200".into(), 10);
    let (_, _, contracted_ok) =
        crate::compile_z80_sdasz80("loader_c", &program, opts.clone()).unwrap();
    assert!(contracted_ok.unknowns.is_empty(), "{contracted_ok:?}");
    assert_eq!(contracted_ok.max_stack_bytes, Some(4), "{contracted_ok:?}");

    let bad_program = aun_front::compile_str(0, &make_src("call mystery_ext")).unwrap();
    let (_, _, bad_report) = crate::compile_z80_sdasz80("loader_bad", &bad_program, opts).unwrap();
    assert!(
        bad_report.max_stack_bytes.is_none()
            && bad_report
                .unknowns
                .iter()
                .any(|u| u.symbol == "mystery_ext"),
        "helper body must be analyzed even with contracted 0xF200: {bad_report:?}"
    );
}

#[test]
fn issue531_external_asm_relocated_chain_stub_scopes_local_labels() {
    let ext_s = "\
        .area _CODE
        .globl _hal_chain_load
_hal_chain_load::
        di
        ld      sp, #0xF1FE
        push    bc
        push    de
        ld      hl, #_chain_stub
        ld      de, #0xF200
        ld      bc, #(_chain_stub_end - _chain_stub)
        ldir
        pop     de
        pop     bc
        jp      0xF200
_chain_stub:
        push    af
        push    bc
        push    de
        call    0xF200 + (_cs_putcom - _chain_stub)
        call    0xF200 + (_cs_putdat - _chain_stub)
        call    0xF200 + (_cs_getdat - _chain_stub)
        pop     de
        pop     bc
        pop     af
        jr      nz, _chain_stub
        jp      0x0100
_cs_putcom:
        push    af
        pop     af
_cs_putdat:
        push    af
        pop     af
        ret
_cs_getdat:
        push    af
        pop     af
        ret
_chain_stub_end:
";
    let items = parse_external_asm_for_stack(0, ext_s);
    let mut contract = StackContract::default();
    contract.noreturn_switches.insert("_hal_chain_load".into());
    contract.extern_bytes.insert("0x0100".into(), 0);
    let report = analyze_program_with_contract(
        &items,
        &IrProgram::default(),
        &["_hal_chain_load".into()],
        &contract,
    );
    assert!(report.unknowns.is_empty(), "{report:?}");
    assert_eq!(report.max_stack_bytes, Some(2), "{report:?}");
    assert_eq!(
        report.switch_roots.get(&("_hal_chain_load".into(), 0xF1FE)),
        Some(&10),
        "{report:?}"
    );
}

#[test]
fn issue532_verify_fn_ptr_stack_against_linked_external_asm() {
    let ext_s = "\
        .module ext
        .area _CODE
        .globl _ext_tick
_ext_tick::
        push    af
        push    bc
        push    de
        pop     de
        pop     bc
        pop     af
        ret
";
    let ext_asms = |src: &str| {
        vec![crate::ExternalAsm {
            name: "ext.s".into(),
            source: src.into(),
            owner_state: None,
            is_startup: false,
        }]
    };
    let build = |aun_src: &str, asm_src: &str| {
        let program = aun_front::compile_str(0, aun_src).unwrap();
        crate::compile_z80_with_external_asms(
            &program,
            &ext_asms(asm_src),
            crate::CompileOptions::release(),
        )
    };

    // 1. Exact #532 repro: static initializer with understated #[stack(4)] must fail E007.
    let repro = r#"
static mut OUT: u8 = 0u8;

#[stack(4)]
pub type TickFn = extern "asm" fn(v: u8 in A) clobbers(A, F);

extern "asm" {
    fn _ext_tick(v: u8 in A) clobbers(A, F);
}

static mut CB: TickFn = _ext_tick;

#[export("_main")]
pub fn main() {
    CB(3u8);
    OUT = 1u8;
}
"#;
    let err = build(repro, ext_s).unwrap_err();
    assert!(
        err.contains("E007")
            && err.contains("_ext_tick")
            && err.contains("needs 6")
            && err.contains("stack(4)"),
        "expected E007 for 6-byte _ext_tick against #[stack(4)], got: {err}"
    );

    // Fits #[stack(6)]: no warning, target verified.
    let ok = build(&repro.replace("stack(4)", "stack(6)"), ext_s).unwrap();
    assert!(
        ok.memory_report.layout_warnings.is_empty(),
        "expected no warning when linked .s target fits #[stack(6)]: {:?}",
        ok.memory_report.layout_warnings
    );
    assert!(
        ok.stack_analysis
            .verified_targets
            .contains(&("_ext_tick".into(), 6)),
        "{:?}",
        ok.stack_analysis
    );

    // 2. Closed callback assignment across a branch (forcing a real indirect call through
    //    `__aun_jp_hl`, not devirtualized) must drop the typed function-pointer assumption
    //    once every linked `.s` target is verified.
    let ext_two_s = "\
        .module ext
        .area _CODE
        .globl _ext_tick, _ext_tick2
_ext_tick::
        push    af
        push    bc
        push    de
        pop     de
        pop     bc
        pop     af
        ret
_ext_tick2::
        push    bc
        pop     bc
        ret
";
    let branch_cb = r#"
static mut OUT: u8 = 0u8;
static mut FLAG: u8 = 0u8;

#[stack(6)]
pub type TickFn = extern "asm" fn(v: u8 in A) clobbers(A, F);

extern "asm" {
    fn _ext_tick(v: u8 in A) clobbers(A, F);
    fn _ext_tick2(v: u8 in A) clobbers(A, F);
}

struct Api { pad: u8, cb: TickFn }
static mut API: Api;

#[export("_main")]
pub fn main() {
    if FLAG != 0u8 {
        API.cb = _ext_tick;
    } else {
        API.cb = _ext_tick2;
    }
    API.cb(3u8);
    OUT = 1u8;
}
"#;
    let ok_branch = build(branch_cb, ext_two_s).unwrap();
    assert!(
        ok_branch.asm_listing.contains("__aun_jp_hl")
            || ok_branch.asm_listing.contains("__aun_jp_iy"),
        "expected genuine indirect trampoline call in:\n{}",
        ok_branch.asm_listing
    );
    assert!(
        ok_branch.memory_report.layout_warnings.is_empty(),
        "{:?}",
        ok_branch.memory_report.layout_warnings
    );
    assert!(
        ok_branch.stack_analysis.assumptions.is_empty(),
        "expected 0 assumptions when all linked .s callbacks fit and are closed: {:?}",
        ok_branch.stack_analysis.assumptions
    );
    assert!(ok_branch.stack_analysis.unknowns.is_empty());

    // 3. Callee-cleanup stacked-arg `.s` callback (BBB88 `_mdxnt_ssg_blip` pattern) calling
    //    helpers in the same `.s` module, dispatched through a genuine indirect trampoline.
    let blip_s = "\
        .module mdxnt
        .area _CODE
        .globl _mdxnt_ssg_blip, _mdxnt_ssg_blip_noop
_mdxnt_enter_crit:
        push    af
        di
        pop     af
        ret
_mdxnt_leave_crit:
        ei
        ret
_mdxnt_ssg_blip::
        push    ix
        push    bc
        push    de
        call    _mdxnt_enter_crit
        pop     de
        pop     bc
        call    _mdxnt_leave_crit
        pop     ix
        pop     hl
        pop     af
        jp      (hl)
_mdxnt_ssg_blip_noop::
        pop     hl
        pop     af
        jp      (hl)
";
    // Depth inside _mdxnt_ssg_blip: push ix (2) + push bc (2) + push de (2) + call (2) + push af (2) = 10B.
    let blip_aun = |limit: u16| {
        format!(
            r#"
static mut OUT: u8 = 0u8;
static mut FLAG: u8 = 0u8;

#[stack({limit})]
pub type SsgBlipFn = extern "asm" fn(
    ch: u8 in A,
    tp: u16 in DE,
    vol: u8 in stack,
    ticks: u8 in stack
) clobbers(A, B, C, D, E, H, L, F);

extern "asm" {{
    fn _mdxnt_ssg_blip(
        ch: u8 in A,
        tp: u16 in DE,
        vol: u8 in stack,
        ticks: u8 in stack
    ) clobbers(A, B, C, D, E, H, L, F);
    fn _mdxnt_ssg_blip_noop(
        ch: u8 in A,
        tp: u16 in DE,
        vol: u8 in stack,
        ticks: u8 in stack
    ) clobbers(A, B, C, D, E, H, L, F);
}}

struct ClearTallyApi {{ ssg_blip: SsgBlipFn }}
static mut API: ClearTallyApi;

#[export("_main")]
pub fn main() {{
    if FLAG != 0u8 {{
        API.ssg_blip = _mdxnt_ssg_blip;
    }} else {{
        API.ssg_blip = _mdxnt_ssg_blip_noop;
    }}
    API.ssg_blip(0u8, 100u16, 11u8, 2u8);
    OUT = 1u8;
}}
"#
        )
    };
    let blip_err = build(&blip_aun(8), blip_s).unwrap_err();
    assert!(
        blip_err.contains("E007")
            && blip_err.contains("_mdxnt_ssg_blip")
            && blip_err.contains("needs 10")
            && blip_err.contains("stack(8)"),
        "expected E007 for 10-byte _mdxnt_ssg_blip against #[stack(8)], got: {blip_err}"
    );
    let blip_ok = build(&blip_aun(10), blip_s).unwrap();
    assert!(
        blip_ok.asm_listing.contains("__aun_jp_hl_sig")
            || blip_ok.asm_listing.contains("__aun_jp_iy_sig"),
        "expected genuine stacked-arg indirect trampoline call in:\n{}",
        blip_ok.asm_listing
    );
    assert!(
        blip_ok.memory_report.layout_warnings.is_empty(),
        "{:?}",
        blip_ok.memory_report.layout_warnings
    );
    assert!(
        blip_ok.stack_analysis.assumptions.is_empty(),
        "expected 0 assumptions for verified _mdxnt_ssg_blip: {:?}",
        blip_ok.stack_analysis.assumptions
    );
    assert!(blip_ok.stack_analysis.unknowns.is_empty());

    // 4. Truly unanalyzable `.s` body (`jp (hl)`) must fall back to a warning and keep the
    //    declared assumption without polluting image-wide `unknowns`.
    let unanalyzable_s = "\
        .module ext
        .area _CODE
        .globl _ext_tick
_ext_tick::
        push    bc
        jp      (hl)
";
    let unan_ok = build(&repro.replace("stack(4)", "stack(6)"), unanalyzable_s).unwrap();
    assert!(
        unan_ok
            .memory_report
            .layout_warnings
            .iter()
            .any(|w| w.contains("_ext_tick") && w.contains("unknown stack bound")),
        "expected fallback warning for unanalyzable .s target, got: {:?}",
        unan_ok.memory_report.layout_warnings
    );
    assert!(
        unan_ok
            .stack_analysis
            .assumptions
            .iter()
            .any(|a| a.detail.contains("typed function pointer")),
        "expected assumption to be preserved for unanalyzable .s target: {:?}",
        unan_ok.stack_analysis.assumptions
    );
    assert!(
        unan_ok.stack_analysis.unknowns.is_empty(),
        "probing an unanalyzable .s target must not pollute image unknowns: {:?}",
        unan_ok.stack_analysis.unknowns
    );
}
