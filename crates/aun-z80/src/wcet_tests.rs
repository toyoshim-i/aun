use super::*;
use aun_ir::{BasicBlock, IrExternFn, IrInst, IrType, Terminator};

fn simple_ir_fn(id: u32, name: &str, budget: Option<(Option<String>, u32)>) -> IrFunction {
    IrFunction {
        id,
        name: name.to_string(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![],
        ret_ty: IrType::Unit,
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        allow_regs: Vec::new(),
        requires_banks: vec![],
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: budget,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::ConstInt {
                dst: 0,
                ty: IrType::Int(aun_ir::IntType::U8),
                val: 1,
            }],
            term: Terminator::Return(None),
        }],
        next_val: 1,
        ..Default::default()
    }
}

#[test]
fn typed_wcet_matches_the_text_compatibility_entry() {
    let mut program = IrProgram::default();
    program.functions.push(simple_ir_fn(0, "main", None));
    let mut input = asm::AssemblyInput::new();
    input.push_items(&[
        LirItem::Label("main".into()),
        LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::B,
            src: Op8::Imm(3),
        }),
        LirItem::Label("main_bb1".into()),
        LirItem::Inst(LirInst::Nop),
        LirItem::Inst(LirInst::Djnz("main_bb1".into())),
        LirItem::Inst(LirInst::Call {
            cond: None,
            target: "helper".into(),
        }),
        LirItem::Inst(LirInst::Ret(None)),
        LirItem::Label("helper".into()),
        LirItem::Inst(LirInst::Nop),
        LirItem::Inst(LirInst::Ret(None)),
    ]);
    let typed = compute_wcet_from_inputs(&program, &input, &HashMap::new(), &[], &HashMap::new());
    let text = compute_wcet(&program, input.listing(), &HashMap::new(), &[]);
    assert!(matches!(
        typed.fn_bounds.get("main"),
        Some(WcetBound::Bounded(_))
    ));
    assert_eq!(typed.fn_bounds, text.fn_bounds);
    assert_eq!(typed.fn_wcet_tstates, text.fn_wcet_tstates);
}

#[test]
fn known_byte_values_track_imm16_and_invalidate_symbolic_pair_writes() {
    let mut known = KnownValues::default();
    let tables = HashMap::new();
    known.track(
        &LirInst::Ld8 {
            dst: Reg8::D,
            src: Op8::Imm(7),
        },
        false,
        &tables,
    );
    assert_eq!(known.reg8.get(&'d'), Some(&7));
    known.track(
        &LirInst::Ld16Imm {
            dst: Reg16::DE,
            val: SymExpr::Addr(0x1234),
        },
        false,
        &tables,
    );
    assert_eq!(known.reg8.get(&'d'), Some(&0x12));
    assert_eq!(known.reg8.get(&'e'), Some(&0x34));
    known.track(
        &LirInst::Ld16Imm {
            dst: Reg16::DE,
            val: SymExpr::Sym("sym".into()),
        },
        false,
        &tables,
    );
    assert!(!known.reg8.contains_key(&'d'));
    assert!(!known.reg8.contains_key(&'e'));
}

#[test]
fn wcet_bounds_loop_initialized_via_ld_de_imm16() {
    let mut prog = IrProgram::default();
    prog.functions.push(simple_ir_fn(0, "sum_loop", None));
    let asm = "\
sum_loop:
    ld de, 0x0800
sum_loop_bb1:
    nop
    dec d
    jr nz, sum_loop_bb1
    ret
";
    let res = compute_wcet(&prog, asm, &HashMap::new(), &[]);
    assert!(
        matches!(res.fn_bounds.get("sum_loop"), Some(WcetBound::Bounded(_))),
        "ld de, 0x0800 must establish known d=8 for countdown loop bound: {:?}",
        res.fn_bounds.get("sum_loop")
    );
}

#[test]
fn wcet_jump_into_shared_tail_of_other_fn_is_rerooted() {
    // `fn_a` ends with a cross-function jump into `fn_b`'s shared tail
    // (`outliner::merge_shared_tails`). The tail must be costed from its label, not as an
    // unknown 10T callee.
    //
    // fn_b: nop (4) ; fn_b_tail9500: nop x3 (12) ; ret (10) = 26T
    // fn_a: nop (4) ; jp fn_b_tail9500 (10) + tail (22) = 36T
    let mut prog = IrProgram::default();
    prog.functions.push(simple_ir_fn(0, "fn_a", None));
    prog.functions.push(simple_ir_fn(1, "fn_b", None));
    let asm = "\
fn_a:
    nop
    jp fn_b_tail9500

fn_b:
    nop
fn_b_tail9500:
    nop
    nop
    nop
    ret
";
    let res = compute_wcet(&prog, asm, &HashMap::new(), &[]);
    assert_eq!(res.fn_wcet_tstates.get("fn_b"), Some(&26));
    assert_eq!(res.fn_wcet_tstates.get("fn_a"), Some(&36));
    assert!(
        !res.fn_wcet_tstates.contains_key("fn_b_tail9500"),
        "re-rooted entries are internal and must not be reported as functions"
    );
}

#[test]
fn wcet_if_else_takes_max_and_djnz_uses_ld_b_bound() {
    let mut prog = IrProgram::default();
    prog.functions.push(simple_ir_fn(0, "branch_fn", None));
    prog.functions.push(simple_ir_fn(1, "djnz_fn", None));

    // branch_fn:
    //   or a (4)
    //   jr nz, branch_fn_bb1 (12 taken / 7 fallthrough)
    //   nop (4) ; short else
    //   jr branch_fn_bb2 (12)
    // branch_fn_bb1:
    //   nop (4) ; nop (4) ; nop (4) ; nop (4) ; long then (16)
    // branch_fn_bb2:
    //   ret (10)
    // Path then: 4 + 12 + 16 + 10 = 42T
    // Path else: 4 + 7 + 4 + 12 + 10 = 37T -> max = 42T (NOT sum!)
    //
    // djnz_fn:
    //   ld b, 4 (7)
    // djnz_fn_bb1:
    //   nop (4)
    //   djnz djnz_fn_bb1 (13 taken x3 + 8 fallthrough x1)
    //   ret (10)
    // Total: 7 + 3*(4+13) + (4+8) + 10 = 7 + 51 + 12 + 10 = 80T
    let asm = "\
branch_fn:
    or a
    jr nz, branch_fn_bb1
    nop
    jr branch_fn_bb2
branch_fn_bb1:
    nop
    nop
    nop
    nop
branch_fn_bb2:
    ret

djnz_fn:
    ld b, 4
djnz_fn_bb1:
    nop
    djnz djnz_fn_bb1
    ret
";
    let res = compute_wcet(&prog, asm, &HashMap::new(), &[]);
    assert_eq!(res.fn_wcet_tstates.get("branch_fn"), Some(&42));
    assert_eq!(res.fn_wcet_tstates.get("djnz_fn"), Some(&80));
}

#[test]
fn wcet_ldir_static_bc_and_unknown_extern_call() {
    let mut prog = IrProgram::default();
    prog.functions.push(simple_ir_fn(0, "copy_and_ext", None));
    prog.externs.push(IrExternFn {
        name: "unknown_hw".to_string(),
        params: vec![],
        ret: None,
        clobbers: None,
        requires_di: false,
        requires_banks: vec![],
        fixed_addr: None,
        no_callback: false,
        owner_state: None,
        wcet_tstates: None,
        stack_bytes: None,
        max_iters: None,
        loop_bounds: HashMap::new(),
    });

    // ld bc, 5 (10)
    // ldir (4*21 + 16 = 100)
    // call unknown_hw (17 + 10 = 27)
    // ret (10)
    // Total = 147T
    let asm = "\
copy_and_ext:
    ld bc, 5
    ldir
    call unknown_hw
    ret
";
    let res = compute_wcet(&prog, asm, &HashMap::new(), &[]);
    assert_eq!(res.fn_wcet_tstates.get("copy_and_ext"), Some(&147));
}

#[test]
fn wcet_budget_rejects_unbounded_and_over_limit() {
    let mut prog = IrProgram::default();
    prog.functions.push(simple_ir_fn(
        0,
        "unbounded_fn",
        Some((Some("vblank".into()), 500)),
    ));
    prog.functions
        .push(simple_ir_fn(1, "over_fn", Some((Some("sfx".into()), 20))));

    let asm = "\
unbounded_fn:
unbounded_fn_bb1:
    nop
    jp unbounded_fn_bb1

over_fn:
    nop
    nop
    nop
    nop
    ret
";
    let res = compute_wcet(&prog, asm, &HashMap::new(), &[]);
    let err = verify_cycle_budgets(&prog, &res).unwrap_err();
    assert!(
        err.contains("unbounded") && err.contains("#[max_iters(N)]"),
        "expected unbounded loop error asking for #[max_iters(N)], got: {err}"
    );

    prog.functions[0].cycle_budget = None;
    let err2 = verify_cycle_budgets(&prog, &res).unwrap_err();
    assert!(
        err2.contains("over_fn")
            && err2.contains("sfx")
            && err2.contains("26")
            && err2.contains("20"),
        "expected budget exceeded error with label/wcet/limit, got: {err2}"
    );
}

#[test]
fn wcet_dec_r_jr_nz_countdown_bounded() {
    let mut prog = IrProgram::default();
    prog.functions.push(simple_ir_fn(0, "dec_loop_fn", None));

    // dec_loop_fn:
    //   ld a, 4 (7)
    // dec_loop_fn_bb1:
    //   nop (4) ; dec a (4) ; jr nz (12 taken x3 + 7 fallthrough x1)
    //   ret (10)
    // Total: 7 + 3*(4+4+12) + (4+4+7) + 10 = 92T
    let asm = "\
dec_loop_fn:
    ld a, 4
dec_loop_fn_bb1:
    nop
    dec a
    jr nz, dec_loop_fn_bb1
    ret
";
    let res = compute_wcet(&prog, asm, &HashMap::new(), &[]);
    assert_eq!(res.fn_wcet_tstates.get("dec_loop_fn"), Some(&92));
}

#[test]
fn wcet_bounds_builtin_runtime_loops_and_extern_asm_contracts() {
    let mut src_ok = r#"
            #[budget(frame = 20000T)]
            pub fn update_frame(a: u16, b: u16, x: u32, y: u32, sx: i16, sy: i16) -> u16 {
                let d16: u16 = a / b;
                let s16: i16 = sx / sy;
                let d32_8: u32 = x / 60u32;
                let m32: u32 = x *% y;
                d16 +% (s16 as u16) +% (d32_8 as u16) +% (m32 as u16)
            }
        "#;
    let prog_ok = aun_front::compile_str(0, src_ok).expect("front");
    let out_ok = crate::compile_z80_with_options(
        &prog_ok,
        &[],
        crate::CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..crate::CompileOptions::release()
        },
    )
    .expect("built-in mul/div runtime helpers must have bounded WCET");
    assert!(out_ok.fn_wcet_tstates.contains_key("update_frame"));

    let src_tight = r#"
            #[budget(frame = 500T)]
            pub fn tight_div(a: u16, b: u16) -> u16 {
                a / b
            }
        "#;
    let prog_tight = aun_front::compile_str(0, src_tight).expect("front tight");
    let err_tight = crate::compile_z80(&prog_tight).unwrap_err();
    assert!(
        err_tight.contains("exceeds cycle budget"),
        "expected budget exceeded on u16/u16 with 500T limit, got: {err_tight}"
    );

    let ext_src = r#"
            extern "asm" {
                fn _ext_unannotated(n: u8 in a);
                #[wcet(1200T)]
                fn _ext_wcet(n: u8 in a);
                #[max_iters(8)]
                fn _ext_max_fn(n: u8 in a);
                #[max_iters(_psp_loop = 8)]
                fn _ext_max_lbl(n: u8 in a);
            }
            #[budget(frame = 2000T)]
            pub fn call_unannotated() {
                _ext_unannotated(3u8);
            }
            #[budget(frame = 2000T)]
            pub fn call_contracts() {
                _ext_wcet(3u8);
                _ext_max_fn(3u8);
                _ext_max_lbl(3u8);
            }
        "#;
    let ext_asm = r#"
_ext_unannotated:
    nop
_unann_lp:
    dec a
    jr nz, _unann_lp
    ret

_ext_wcet:
_wcet_lp:
    dec a
    jr nz, _wcet_lp
    ret

_ext_max_fn:
    nop
_max_fn_lp:
    dec a
    jr nz, _max_fn_lp
    ret

_ext_max_lbl:
    nop
_psp_loop:
    dec a
    jr nz, _psp_loop
    ret
"#;
    let _ = &mut src_ok;
    let ext_prog = aun_front::compile_str(0, ext_src).expect("front ext");
    // Keep only call_unannotated for the failure check first
    let mut p_bad = ext_prog.clone();
    p_bad.functions[1].cycle_budget = None;
    let err_unann = crate::compile_z80_with_asm(&p_bad, &[ext_asm], 0x0100, 0xC000).unwrap_err();
    assert!(
        err_unann.contains("unbounded loop `_unann_lp`"),
        "unannotated external loop must still reject: {err_unann}"
    );

    // Now enforce budget only on call_contracts
    let mut p_good = ext_prog.clone();
    p_good.functions[0].cycle_budget = None;
    let out_good = crate::compile_z80_with_asm(&p_good, &[ext_asm], 0x0100, 0xC000)
        .expect("contracted externs pass");
    assert!(out_good.fn_wcet_tstates.contains_key("call_contracts"));

    let mut p_over = p_good;
    p_over.functions[1].cycle_budget = Some((Some("frame".into()), 1000));
    let err_over = crate::compile_z80_with_asm(&p_over, &[ext_asm], 0x0100, 0xC000).unwrap_err();
    assert!(
        err_over.contains("exceeds cycle budget"),
        "expected caller budget exceeded when #[wcet(1200T)] > 1000T, got: {err_over}"
    );
}

#[test]
fn ex_clobbers_follow_its_operands() {
    let of = |a: &str, b: &str| {
        clobbered_regs_of_inst(&super::external_instruction(
            "ex",
            &[a.to_string(), b.to_string()],
        ))
    };
    assert_eq!(of("de", "hl"), ['d', 'e', 'h', 'l']);
    assert_eq!(of("(sp)", "hl"), ['h', 'l']);
    assert!(of("(sp)", "ix").is_empty());
    assert_eq!(of("af", "af'"), ['a']);
}

#[test]
fn counted_loops_stay_bounded_across_register_banks() {
    let mut prog = IrProgram::default();
    prog.functions.push(simple_ir_fn(0, "count", None));
    let bound = |asm: &str| {
        let res = compute_wcet(&prog, asm, &HashMap::new(), &[]);
        res.fn_wcet_tstates.get("count").copied()
    };
    // ld b 7 + exx 4 + ld b 7 + exx 4, 3 * (exx 4 + inc b 4 + exx 4) + djnz 2*13 + 8, ret 10.
    let asm = "count:\n    ld b, 3\n    exx\n    ld b, 9\n    exx\ncount_bb1:\n    exx\n    inc b\n    exx\n    djnz count_bb1\n    ret\n";
    assert_eq!(bound(asm), Some(22 + 36 + 34 + 10));
    // The loop changes its own counter.
    assert_eq!(
        bound(&asm.replace("    inc b\n    exx\n", "    exx\n    inc b\n")),
        None
    );
    // The latch runs in either bank, so the counter is unknown.
    assert_eq!(
        bound(&asm.replace("    inc b\n    exx\n", "    inc b\n")),
        None
    );
}
