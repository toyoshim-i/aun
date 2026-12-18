use super::*;
use crate::analysis::ProgramAnalysis;

#[test]
fn multi_local_coloring_shares_non_overlapping_c_and_splits_overlapping_bc() {
    let u8t = IrType::Int(IntType::U8);
    // Sequential non-overlapping a, b -> both color to C; overlapping x, y -> C and B; 16-bit w -> BC!
    let f = IrFunction {
        id: 0,
        name: "f".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![
            LocalSlot {
                id: 0,
                name: "a".into(),
                ty: u8t.clone(),
                mutable: true,
            },
            LocalSlot {
                id: 1,
                name: "b".into(),
                ty: u8t.clone(),
                mutable: true,
            },
            LocalSlot {
                id: 2,
                name: "w".into(),
                ty: IrType::Int(IntType::U16),
                mutable: true,
            },
        ],
        ret_ty: IrType::Int(IntType::U8),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: vec![],
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ConstInt {
                    dst: 0,
                    ty: u8t.clone(),
                    val: 1,
                },
                IrInst::StoreLocal {
                    slot: 0,
                    val: 0,
                    ty: u8t.clone(),
                },
                IrInst::LoadLocal {
                    dst: 1,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::StoreLocal {
                    slot: 1,
                    val: 0,
                    ty: u8t.clone(),
                },
                IrInst::LoadLocal {
                    dst: 2,
                    slot: 1,
                    ty: u8t.clone(),
                },
                IrInst::ConstInt {
                    dst: 3,
                    ty: IrType::Int(IntType::U16),
                    val: 2,
                },
                IrInst::StoreLocal {
                    slot: 2,
                    val: 3,
                    ty: IrType::Int(IntType::U16),
                },
                IrInst::LoadLocal {
                    dst: 4,
                    slot: 2,
                    ty: IrType::Int(IntType::U16),
                },
            ],
            term: Terminator::Return(Some(2)),
        }],
        next_val: 5,
    };
    let prog = IrProgram {
        functions: vec![f],
        ..Default::default()
    };
    let ra = allocate_fn_regs(&prog, &prog.functions[0], false, None);
    assert_eq!(ra.slot_reg(0), Some(RegLoc::C));
    assert_eq!(ra.slot_reg(1), Some(RegLoc::C));
    assert_eq!(ra.slot_reg(2), Some(RegLoc::BC));
}

#[test]
fn ipra_clobber_masks_distinguish_clean_and_clobbering_callees() {
    let u8t = IrType::Int(IntType::U8);
    let clean_callee = IrFunction {
        id: 0,
        name: "clean".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: u8t.clone(),
            mutable: false,
        }],
        ret_ty: u8t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: vec![],
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: u8t.clone(),
            }],
            term: Terminator::Return(Some(0)),
        }],
        next_val: 1,
    };
    let bc_callee = IrFunction {
        id: 1,
        name: "uses_c".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![LocalSlot {
            id: 0,
            name: "p".into(),
            ty: u8t.clone(),
            mutable: true,
        }],
        ret_ty: u8t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: vec![],
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::LoadLocal {
                    dst: 1,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::StoreLocal {
                    slot: 0,
                    val: 1,
                    ty: u8t,
                },
            ],
            term: Terminator::Return(Some(1)),
        }],
        next_val: 2,
    };
    let prog = IrProgram {
        functions: vec![clean_callee, bc_callee],
        ..Default::default()
    };
    let analysis = ProgramAnalysis::analyze(&prog);
    assert!(!analysis.fn_clobbers[0].intersects(RegMask::BC));
    assert!(analysis.fn_clobbers[1].contains(RegMask::C));
    // Even a B-only or C-only clobbering fn must remain in `no_bc_fns` until BOTH B & C are clobbered.
    let no_bc = analysis.no_bc_fns(&prog);
    assert!(no_bc.contains("clean") && no_bc.contains("uses_c"));
}

#[test]
fn signed_i16_shr_marks_b_clobbered_and_loop_carried_slot_saves_call_at_header() {
    let i16t = IrType::Int(IntType::I16);
    let u8t = IrType::Int(IntType::U8);
    let ext_c = IrExternFn {
        name: "_ext".into(),
        params: vec![],
        ret: None,
        clobbers: Some(vec!["B".into(), "C".into(), "D".into(), "E".into()]),
        requires_di: false,
        requires_banks: vec![],
        fixed_addr: None,
        no_callback: false,
        owner_state: None,
        wcet_tstates: None,
        stack_bytes: None,
        max_iters: None,
        loop_bounds: HashMap::new(),
    };
    let shift_fn = IrFunction {
        id: 0,
        name: "signed_shr".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![
            LocalSlot {
                id: 0,
                name: "x".into(),
                ty: i16t.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "k".into(),
                ty: u8t.clone(),
                mutable: true,
            },
        ],
        ret_ty: i16t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: vec![],
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ConstInt {
                    dst: 0,
                    ty: u8t.clone(),
                    val: 4,
                },
                IrInst::LoadLocal {
                    dst: 1,
                    slot: 0,
                    ty: i16t.clone(),
                },
                IrInst::BinOp {
                    dst: 2,
                    op: IrBinOp::Shr,
                    ty: IrType::Int(IntType::I8),
                    mode: aun_ir::ArithMode::Wrapping,
                    lhs: 0,
                    rhs: 0,
                    site_id: 0,
                },
                IrInst::ConstInt {
                    dst: 3,
                    ty: u8t.clone(),
                    val: 1,
                },
                IrInst::StoreLocal {
                    slot: 1,
                    val: 3,
                    ty: u8t.clone(),
                },
                IrInst::LoadLocal {
                    dst: 4,
                    slot: 1,
                    ty: u8t.clone(),
                },
                IrInst::StoreLocal {
                    slot: 1,
                    val: 4,
                    ty: u8t.clone(),
                },
            ],
            term: Terminator::Return(Some(1)),
        }],
        next_val: 5,
    };
    // Loop where bb0 is the loop header, Call at pos 0, and local slot 1 is read & written inside loop.
    let loop_fn = IrFunction {
        id: 1,
        name: "loop_hdr_call".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot {
            id: 0,
            name: "acc".into(),
            ty: u8t.clone(),
            mutable: true,
        }],
        ret_ty: u8t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: vec![],
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ExternCall {
                    dst: None,
                    extern_fn: 0,
                    args: vec![],
                },
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::LoadLocal {
                    dst: 1,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::ConstInt {
                    dst: 2,
                    ty: u8t.clone(),
                    val: 1,
                },
                IrInst::StoreLocal {
                    slot: 0,
                    val: 2,
                    ty: u8t.clone(),
                },
            ],
            term: Terminator::Goto(0),
        }],
        next_val: 3,
    };
    // `can_alias_reg_load` must return false when Call lies between LoadLocal and its last use.
    let alias_fn = IrFunction {
        id: 2,
        name: "alias_across_call".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![LocalSlot {
            id: 0,
            name: "p".into(),
            ty: u8t.clone(),
            mutable: true,
        }],
        ret_ty: u8t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: vec![],
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::LoadLocal {
                    dst: 1,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::ExternCall {
                    dst: None,
                    extern_fn: 0,
                    args: vec![],
                },
            ],
            term: Terminator::Return(Some(1)),
        }],
        next_val: 2,
    };
    let prog = IrProgram {
        externs: vec![ext_c],
        functions: vec![shift_fn, loop_fn, alias_fn],
        ..Default::default()
    };
    let analysis = ProgramAnalysis::analyze(&prog);
    assert!(
        analysis.fn_clobbers[0].contains(RegMask::B),
        "i8 >> 4 uses djnz B and must mark B clobbered"
    );
    assert_eq!(analysis.fns[0].reg_alloc.slot_reg(1), Some(RegLoc::C));
    assert_eq!(analysis.fns[1].reg_alloc.slot_reg(0), Some(RegLoc::C));
    assert_eq!(
        analysis.fns[1].reg_alloc.call_live_mask(0, 0),
        RegMask::C,
        "loop-carried slot with Call at l_lo must save C at pos 0"
    );
    assert!(!crate::analysis::can_alias_reg_load(
        &prog,
        &prog.functions[2],
        &analysis.fns[2].reg_alloc,
        &analysis.fn_clobbers,
        (0, 1),
        1,
        RegLoc::C,
    ));
}

#[test]
fn allocates_b_outside_fixed_clobber_point_and_rejects_spanning_or_aliasing_b() {
    let u8t = IrType::Int(IntType::U8);
    let i16t = IrType::Int(IntType::I16);
    let f = IrFunction {
        id: 0,
        name: "b_point_clobber".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![
            // slot 0 (x: i16, param in HL): triggers `i16 >> 9` at pos 4 (clobbers B at pos 4)
            LocalSlot {
                id: 0,
                name: "x".into(),
                ty: i16t.clone(),
                mutable: false,
            },
            // slot 1 (c_hold: u8): [1, 10] gets C
            LocalSlot {
                id: 1,
                name: "c_hold".into(),
                ty: u8t.clone(),
                mutable: true,
            },
            // slot 2 (spans pos 4): [3, 6] overlaps C and B-clobber at 4 -> stays spilled!
            LocalSlot {
                id: 2,
                name: "span_b".into(),
                ty: u8t.clone(),
                mutable: true,
            },
            // slot 3 (disjoint after pos 4): [7, 9] overlaps C but NOT pos 4 -> gets B!
            LocalSlot {
                id: 3,
                name: "disjoint_b".into(),
                ty: u8t.clone(),
                mutable: true,
            },
        ],
        ret_ty: u8t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: vec![],
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ConstInt {
                    dst: 0,
                    ty: u8t.clone(),
                    val: 4,
                }, // 0
                IrInst::StoreLocal {
                    slot: 1,
                    val: 0,
                    ty: u8t.clone(),
                }, // 1 (c_hold: 4 uses)
                IrInst::LoadLocal {
                    dst: 1,
                    slot: 0,
                    ty: i16t.clone(),
                }, // 2
                IrInst::StoreLocal {
                    slot: 2,
                    val: 0,
                    ty: u8t.clone(),
                }, // 3 (span_b: 3 uses [3, 6])
                IrInst::BinOp {
                    // 4 (clobbers B via i8 >> 4!)
                    dst: 2,
                    op: IrBinOp::Shr,
                    ty: IrType::Int(IntType::I8),
                    mode: aun_ir::ArithMode::Wrapping,
                    lhs: 0,
                    rhs: 0,
                    site_id: 0,
                },
                IrInst::LoadLocal {
                    dst: 3,
                    slot: 2,
                    ty: u8t.clone(),
                }, // 5
                IrInst::StoreLocal {
                    slot: 2,
                    val: 3,
                    ty: u8t.clone(),
                }, // 6 (span_b end)
                IrInst::StoreLocal {
                    slot: 3,
                    val: 0,
                    ty: u8t.clone(),
                }, // 7 (disjoint_b: 3 uses [7, 9])
                IrInst::LoadLocal {
                    dst: 4,
                    slot: 3,
                    ty: u8t.clone(),
                }, // 8
                IrInst::LoadLocal {
                    dst: 5,
                    slot: 3,
                    ty: u8t.clone(),
                }, // 9 (disjoint_b end)
                IrInst::LoadLocal {
                    dst: 6,
                    slot: 1,
                    ty: u8t.clone(),
                }, // 10
                IrInst::LoadLocal {
                    dst: 7,
                    slot: 1,
                    ty: u8t.clone(),
                }, // 11
                IrInst::LoadLocal {
                    dst: 8,
                    slot: 1,
                    ty: u8t.clone(),
                }, // 12 (c_hold end)
            ],
            term: Terminator::Return(Some(8)),
        }],
        next_val: 9,
    };
    // Also test `can_alias_reg_load` rejecting aliasing `B` across a B-clobbering instruction:
    let alias_b_fn = IrFunction {
        id: 1,
        name: "alias_across_b_clobber".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![
            LocalSlot {
                id: 0,
                name: "p".into(),
                ty: u8t.clone(),
                mutable: true,
            },
            LocalSlot {
                id: 1,
                name: "unused_i16".into(),
                ty: u8t.clone(),
                mutable: true,
            },
        ],
        ret_ty: u8t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: vec![],
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ConstInt {
                    dst: 0,
                    ty: u8t.clone(),
                    val: 4,
                }, // 0
                IrInst::LoadLocal {
                    dst: 1,
                    slot: 0,
                    ty: u8t.clone(),
                }, // 1 (load B)
                IrInst::BinOp {
                    // 2 (clobbers B via i8 >> 4!)
                    dst: 2,
                    op: IrBinOp::Shr,
                    ty: IrType::Int(IntType::I8),
                    mode: aun_ir::ArithMode::Wrapping,
                    lhs: 1,
                    rhs: 0,
                    site_id: 0,
                },
                IrInst::StoreLocal {
                    // 3 (uses dst 1)
                    slot: 1,
                    val: 1,
                    ty: u8t,
                },
            ],
            term: Terminator::Return(Some(2)),
        }],
        next_val: 4,
    };
    let prog = IrProgram {
        functions: vec![f, alias_b_fn],
        ..Default::default()
    };
    let analysis = ProgramAnalysis::analyze(&prog);
    assert_eq!(analysis.fns[0].reg_alloc.slot_reg(1), Some(RegLoc::C));
    assert_ne!(analysis.fns[0].reg_alloc.slot_reg(2), Some(RegLoc::B));
    assert_eq!(analysis.fns[0].reg_alloc.slot_reg(2), Some(RegLoc::E));
    assert_eq!(analysis.fns[0].reg_alloc.slot_reg(3), Some(RegLoc::B));
    assert!(!crate::analysis::can_alias_reg_load(
        &prog,
        &prog.functions[1],
        &analysis.fns[1].reg_alloc,
        &analysis.fn_clobbers,
        (0, 1),
        1,
        RegLoc::B,
    ));
}

#[test]
fn ipra_zero_c_clobbers_allocates_c_across_b_clobbering_extern_calls() {
    let u8t = IrType::Int(IntType::U8);
    let opn_write = IrExternFn {
        name: "_opn_write".into(),
        params: vec![
            ("reg".into(), u8t.clone(), "A".into()),
            ("val".into(), u8t.clone(), "L".into()),
        ],
        ret: None,
        clobbers: Some(vec!["A".into(), "B".into(), "D".into(), "F".into()]),
        requires_di: false,
        requires_banks: vec![],
        fixed_addr: None,
        no_callback: false,
        owner_state: None,
        wcet_tstates: None,
        stack_bytes: None,
        max_iters: None,
        loop_bounds: HashMap::new(),
    };
    // Local `slot 0` has only 2 accesses (`u = 2`) spanning 3 B-clobbering calls:
    // globally `u <= live_calls + 1` (2 <= 4), yet `live_c == 0` so C is profitable!
    let f = IrFunction {
        id: 0,
        name: "opn_burst".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![LocalSlot {
            id: 0,
            name: "v".into(),
            ty: u8t.clone(),
            mutable: false,
        }],
        ret_ty: u8t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: vec![],
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::ExternCall {
                    dst: None,
                    extern_fn: 0,
                    args: vec![],
                },
                IrInst::ExternCall {
                    dst: None,
                    extern_fn: 0,
                    args: vec![],
                },
                IrInst::ExternCall {
                    dst: None,
                    extern_fn: 0,
                    args: vec![],
                },
                IrInst::LoadLocal {
                    dst: 1,
                    slot: 0,
                    ty: u8t,
                },
            ],
            term: Terminator::Return(Some(1)),
        }],
        next_val: 2,
    };
    let prog = IrProgram {
        externs: vec![opn_write],
        functions: vec![f],
        ..Default::default()
    };
    let analysis = ProgramAnalysis::analyze(&prog);
    assert_eq!(analysis.fns[0].reg_alloc.slot_reg(0), Some(RegLoc::C));
    assert_eq!(analysis.fns[0].reg_alloc.call_live_mask(0, 1), RegMask::C);
}

#[test]
fn mutable_local_loop_counter_is_not_addr_taken_and_allocates_c() {
    let src = "\
pub fn loop_add(n: u8) -> u8 {
    let mut i: u8 = 0u8;
    let mut acc: u8 = 0u8;
    while i < n {
        acc = acc +% i;
        i = i +% 1u8;
    }
    acc
}
";
    let mut prog = aun_front::compile_str(0, src).expect("should compile");
    // Keep the loop intact in this regalloc unit test (speed mode tabulates pure u8->u8 loops).
    prog.opt_goal = aun_ir::OptGoal::Size;
    aun_ir::opt::optimize_program(&mut prog);
    let f = &prog.functions[0];
    assert!(
        !f.blocks.iter().any(|b| b
            .insts
            .iter()
            .any(|inst| matches!(inst, IrInst::AddrLocal { .. }))),
        "scalar mutable local assignments must lower to StoreLocal, not AddrLocal:\n{:?}",
        f.blocks
    );
    let i_slot = f.locals.iter().position(|l| l.name == "i").unwrap() as SlotId;
    let analysis = ProgramAnalysis::analyze(&prog);
    assert!(
        matches!(
            analysis.fns[0].reg_alloc.slot_reg(i_slot),
            Some(RegLoc::C | RegLoc::B)
        ),
        "loop counter `i` should allocate to B or C, got {:?}",
        analysis.fns[0].reg_alloc.slot_reg(i_slot)
    );
}

#[test]
fn allocates_b_across_short_circuit_without_fake_loop() {
    let src = "\
extern \"asm\" {
    fn ext_a_only() -> u8 in A clobbers(A, F);
}

pub fn short_circuit(a: u8, b: u8) -> u8 {
    let mut x: u8 = a +% 1u8;
    if a < b && ext_a_only() != 0u8 {
        return x;
    }
    x = (b >> 5u8) +% 2u8;
    x
}
";
    let mut prog = aun_front::compile_str(0, src).expect("should compile");
    aun_ir::opt::optimize_program(&mut prog);
    let f = &prog.functions[0];
    let x_slot = f.locals.iter().position(|l| l.name == "x").unwrap() as SlotId;
    let analysis = ProgramAnalysis::analyze(&prog);
    // `x` is dead before `(b >> 5u8)` (which clobbers B) and never crosses any real loop!
    assert!(
        matches!(
            analysis.fns[0].reg_alloc.slot_reg(x_slot),
            Some(RegLoc::B | RegLoc::C)
        ),
        "expected `x` to allocate to B or C (got {:?})",
        analysis.fns[0].reg_alloc.slot_reg(x_slot)
    );
}

#[test]
fn two_u8_locals_beat_single_u16_for_bc() {
    let src = "\
pub fn two_hot_u8s(init1: u8, init2: u8, init_w: u16) -> u8 {
    let mut c1: u8 = init1;
    let mut c2: u8 = init2;
    let mut w: u16 = init_w;
    while c1 > 0u8 {
        w = w +% 1u16;
        w = w +% 3u16;
        w = w +% (c2 as u16);
        c1 = c1 -% 1u8;
        c2 = c2 +% 5u8;
    }
    c1 +% c2 +% (w as u8)
}
";
    let mut prog = aun_front::compile_str(0, src).expect("should compile");
    aun_ir::opt::optimize_program(&mut prog);
    let f = &prog.functions[0];
    let c1_slot = f.locals.iter().position(|l| l.name == "c1").unwrap() as SlotId;
    let c2_slot = f.locals.iter().position(|l| l.name == "c2").unwrap() as SlotId;
    let w_slot = f.locals.iter().position(|l| l.name == "w").unwrap() as SlotId;
    let analysis = ProgramAnalysis::analyze(&prog);
    let ra = &analysis.fns[0].reg_alloc;
    assert!(
        matches!(ra.slot_reg(c1_slot), Some(RegLoc::B | RegLoc::C))
            && matches!(ra.slot_reg(c2_slot), Some(RegLoc::B | RegLoc::C))
            && ra.slot_reg(c1_slot) != ra.slot_reg(c2_slot),
        "two hot interfering u8 scalars should take B and C instead of being starved by u16 `w` (c1={:?}, c2={:?}, w={:?})",
        ra.slot_reg(c1_slot),
        ra.slot_reg(c2_slot),
        ra.slot_reg(w_slot)
    );
}

#[test]
fn issue42_u8_rot_shifts_do_not_clobber_b_and_memset_ldir_clobbers_bc() {
    let prog = IrProgram::default();
    let u8t = IrType::Int(IntType::U8);
    let i8t = IrType::Int(IntType::I8);
    let mut consts = HashMap::new();
    for k in [4i64, 5, 6, 7] {
        consts.insert(k as ValueId, k);
    }
    for k in [4u32, 5, 6, 7] {
        let shl_u8 = IrInst::BinOp {
            dst: 10,
            op: IrBinOp::Shl,
            mode: ArithMode::Wrapping,
            ty: u8t.clone(),
            lhs: 0,
            rhs: k,
            site_id: 0,
        };
        let shr_u8 = IrInst::BinOp {
            dst: 11,
            op: IrBinOp::Shr,
            mode: ArithMode::Wrapping,
            ty: u8t.clone(),
            lhs: 0,
            rhs: k,
            site_id: 0,
        };
        let shr_i8 = IrInst::BinOp {
            dst: 12,
            op: IrBinOp::Shr,
            mode: ArithMode::Wrapping,
            ty: i8t.clone(),
            lhs: 0,
            rhs: k,
            site_id: 0,
        };
        assert_eq!(
            inst_internal_clobber_mask(&prog, &shl_u8, &consts),
            RegMask::NONE
        );
        assert_eq!(
            inst_internal_clobber_mask(&prog, &shr_u8, &consts),
            RegMask::NONE
        );
        assert_eq!(
            inst_internal_clobber_mask(&prog, &shr_i8, &consts),
            RegMask::B
        );
    }
    let short_memset = IrInst::MemSet {
        dst_addr: 0,
        val: 1,
        len: 11,
    };
    let ldir_memset = IrInst::MemSet {
        dst_addr: 0,
        val: 1,
        len: 12,
    };
    assert_eq!(
        inst_internal_clobber_mask(&prog, &short_memset, &consts),
        RegMask::B.union(RegMask::DE)
    );
    assert_eq!(
        inst_internal_clobber_mask(&prog, &ldir_memset, &consts),
        RegMask::BC.union(RegMask::DE)
    );
}

#[test]
fn allocates_e_across_e_preserving_extern_and_8bit_ops() {
    let src = "\
extern \"asm\" {
    fn ext_opn(reg: u8 in A, val: u8 in L) clobbers(A, B, D, F);
}

pub fn multi_live(n: u8, seed: u8) -> u8 {
    let mut i: u8 = 0u8;
    let mut x: u8 = seed;
    let mut y: u8 = seed ^ 0x55u8;
    while i < n {
        ext_opn(i +% 0x30u8, x);
        ext_opn(i +% 0x40u8, y);
        x = x +% y;
        y = y +% 3u8;
        i = i +% 1u8;
    }
    x +% y
}
";
    let mut prog = aun_front::compile_str(0, src).expect("should compile");
    aun_ir::opt::optimize_program(&mut prog);
    let analysis = ProgramAnalysis::analyze(&prog);
    let ra = &analysis.fns[0].reg_alloc;
    assert!(
        ra.slot_regs.values().any(|&r| r == RegLoc::E),
        "expected at least one 8-bit loop local to allocate to E across E-preserving extern/ALU ops, got {:?}",
        ra.slot_regs
    );
}

#[test]
fn allocates_de_for_second_16bit_local_alongside_bc() {
    let src = "\
extern \"asm\" {
    fn sink_byte(v: u8 in A) clobbers(A, F);
}

pub fn two_ptrs(a: u16, b: u16) -> u16 {
    let mut x: u16 = a;
    let mut y: u16 = b;
    while x != 0u16 {
        x = x -% 1u16;
        y = y +% 1u16;
        sink_byte(0u8);
    }
    x +% y
}
";
    let mut prog = aun_front::compile_str(0, src).expect("should compile");
    aun_ir::opt::optimize_program(&mut prog);
    let analysis = ProgramAnalysis::analyze(&prog);
    let ra = &analysis.fns[0].reg_alloc;
    assert!(
        ra.slot_regs.values().any(|&r| r == RegLoc::BC)
            && ra.slot_regs.values().any(|&r| r == RegLoc::DE),
        "expected two live 16-bit locals to allocate BC and DE, got {:?}",
        ra.slot_regs
    );
}

#[test]
fn issue233_excludes_ix_alias_slots_from_regalloc() {
    let src = "\
extern \"asm\" {
    fn helper_a(x: u8 in A) -> u8 in A clobbers(A, F, B, C, D, E, H, L);
}

struct State {
    x: [u16; 8],
    y: [u16; 8],
    vx: [u16; 8],
    vy: [u16; 8],
}

static mut ST: State;

pub fn step_one(si: u8, flag: u8) -> u16 {
    let mut acc: u16 = ST.x[si] +% ST.y[si] +% ST.vx[si] +% ST.vy[si];
    if flag != 0u8 {
        let a: u8 = helper_a(flag);
        ST.x[si] = ST.x[si] +% (a as u16);
        ST.y[si] = ST.y[si] +% ST.vx[si];
        ST.vx[si] = ST.vx[si] +% ST.vy[si];
        ST.vy[si] = ST.vy[si] +% acc;
        acc = acc +% ST.x[si] +% ST.y[si] +% ST.vx[si] +% ST.vy[si];
    }
    acc
}
";
    let mut prog = aun_front::compile_str(0, src).expect("should compile");
    aun_ir::opt::optimize_program(&mut prog);
    crate::loop_opt::optimize_z80_program(&mut prog, true);
    let analysis = ProgramAnalysis::analyze(&prog);
    let fa = &analysis.fns[0];
    let excluded = fa.ix_excluded_slots();
    for &slot in &excluded {
        assert!(
            !fa.reg_alloc.slot_regs.contains_key(&slot),
            "IX-promoted slot {slot} must not be phantom-allocated in reg_alloc: {:?}",
            fa.reg_alloc.slot_regs
        );
    }
}

#[test]
fn issue246_cursor_loop_narrows_u8_rem_and_allocates_de() {
    let src = "\
static mut CT_LINE: [u8; 44];

pub fn ct_put_str(pos: u8, s: &const [u8]) {
    if pos >= 44u8 {
        return;
    }
    let mut w: CursorMut = CursorMut::new(&mut CT_LINE[pos..]);
    let mut r: Cursor = Cursor::new(s);
    while !r.is_empty() && !w.is_empty() {
        w.write_u8(r.next_u8());
    }
}
";
    let prog = aun_front::compile_str(0, src).expect("should compile");
    let out = crate::compile_z80_with_options(&prog, &[], crate::CompileOptions::release())
        .expect("Z80 release compile should succeed");
    assert!(
        !out.asm_listing.contains("sbc hl, de"),
        "expected <=255-byte CursorMut rem to narrow to u8 (no 16-bit sbc hl, de):\n{}",
        out.asm_listing
    );
    // Verify DE or D/E is utilized inside the cursor copy loop rather than spilling both ptr & rem.
    let uses_de = out.asm_listing.contains("ld d,")
        || out.asm_listing.contains("ld e,")
        || out.asm_listing.contains("dec d")
        || out.asm_listing.contains("dec e")
        || out.asm_listing.contains("dec de")
        || out.asm_listing.contains("inc de");
    assert!(
        uses_de,
        "expected Cursor/CursorMut loop to allocate D/E/DE rather than spilling to RAM:\n{}",
        out.asm_listing
    );
}

#[test]
fn issue250_allocates_de_across_global_cast_and_disjoint_extern_call() {
    let src = "\
extern \"asm\" {
    fn ext_take_de(x: u8 in d, y: u8 in e) clobbers(af, de);
}

static mut G_ACC: u16 = 0u16;
static mut G_ACC2: u16 = 0u16;
static mut G_LIM: u8 = 8u8;

pub fn multi_loop_ext(a0: u8, b0: u8, c0: u8) -> u8 {
    // Loop 1: uses 3 live u8 locals + AddrGlobal + u8->u16 Cast + 2-byte StorePtr.
    // Even though the function later calls `ext_take_de(in d, in e)`, Loop 1 must still allocate E/D!
    let mut i: u8 = a0;
    let mut j: u8 = b0;
    let mut k: u8 = c0;
    while i < G_LIM {
        G_ACC = j as u16;
        G_ACC2 = k as u16;
        j = j +% 1u8;
        k = k +% 2u8;
        i = i +% 1u8;
    }
    let res: u8 = j +% k;
    // Disjoint call site using D/E params
    ext_take_de(res, a0);
    res
}
";
    let mut prog = aun_front::compile_str(0, src).expect("should compile");
    aun_ir::opt::optimize_program(&mut prog);
    crate::loop_opt::optimize_z80_program(&mut prog, true);
    let analysis = ProgramAnalysis::analyze(&prog);
    let fa = &analysis.fns[0];
    let has_d_or_e = fa
        .reg_alloc
        .slot_regs
        .values()
        .any(|r| r.mask().intersects(RegMask::DE));
    assert!(
        has_d_or_e,
        "Loop 1 should allocate D/E despite AddrGlobal, u8->u16 Cast, and disjoint ExternCall(in d, in e): {:?}",
        fa.reg_alloc.slot_regs
    );
}

#[test]
fn issue250_allocates_hot_loop_scalars_across_cold_conditional_calls() {
    let src = r#"
        extern "asm" {
            fn cold_drag(v: u8 in a) -> u8 in a @ 0x4000 clobbers(af, bc, de, hl);
        }
        struct Item { x: u8, y: u8, z: u8 }
        static mut A: [Item; 8] = [Item { x: 1u8, y: 2u8, z: 3u8 }; 8];

        pub fn inner_with_cold_calls(flag: u8) -> u8 {
            let mut mask: u8 = 1u8;
            let mut acc: u8 = 0u8;
            for i in 0u8..8u8 {
                let v: u8 = A[i].x;
                if v == flag {
                    acc = acc +% cold_drag(v);
                } else if v > 200u8 {
                    acc = acc +% cold_drag(mask);
                }
                mask = mask +% mask;
            }
            acc +% mask
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("should compile");
    let out = crate::compile_z80_with_options(&prog, &[], crate::CompileOptions::release())
        .expect("release compile should succeed");
    assert!(
        out.asm_listing.contains("djnz ") || out.asm_listing.contains("dec b"),
        "expected loop countdown counter to stay in B (djnz/dec b) across cold conditional calls:\n{}",
        out.asm_listing
    );
}

#[test]
fn issue560_cold_branch_loop_calls_retain_hot_loop_regs_under_size() {
    let src = r#"
        extern "asm" {
            fn vdp_spr(slot: u8 in a, val: u8 in e) @ 0x4000 clobbers(af, bc, de, hl);
        }
        static mut G_CUR: [u8; 4] = [0u8; 4];
        static mut G_PREV: [u8; 4] = [0u8; 4];
        static mut G_TOG: u8 = 0u8;

        pub fn update_bits_sprites(force: u8) -> u8 {
            let tog: u8 = G_TOG;
            let mut c: u8 = 0u8;
            let mut drawn: u8 = 0u8;
            while c < 4u8 {
                let cur: u8 = G_CUR[c];
                if force == 0u8 && cur == G_PREV[c] {
                    c = c +% 1u8;
                    continue;
                }
                G_PREV[c] = cur;
                let base: u8 = c << 2u8;
                vdp_spr(base, 16u8);
                vdp_spr(base +% 1u8, cur);
                vdp_spr(base +% 2u8, tog);
                vdp_spr(base +% 3u8, cur ^ tog);
                drawn = drawn +% 1u8;
                c = c +% 1u8;
            }
            return drawn;
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("should compile");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let opts = crate::CompileOptions {
        check_bounds: false,
        ..crate::CompileOptions::default()
    };
    let out = crate::compile_z80_with_options(&prog, &[], opts).expect("size compile");
    let push_bc_count = out
        .asm_listing
        .lines()
        .filter(|l| l.trim() == "push bc")
        .count();
    let pop_bc_count = out
        .asm_listing
        .lines()
        .filter(|l| l.trim() == "pop bc")
        .count();
    assert!(
        push_bc_count == 1 && pop_bc_count == 1,
        "issue #560: expected hot loop locals in BC with 1 coalesced push/pop across 4 cold calls (got push={push_bc_count}, pop={pop_bc_count}):\n{}",
        out.asm_listing
    );
}
