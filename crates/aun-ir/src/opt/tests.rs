use super::*;
use std::collections::HashSet;

#[test]
fn mir_opt_folds_constants_forwards_locals_and_simplifies_cfg() {
    let mut prog = IrProgram::default();
    prog.functions.push(IrFunction {
        id: 0,
        name: "f".into(),
        param_count: 0,
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![LocalSlot::new(
            0,
            "x".into(),
            IrType::Int(IntType::U8),
            true,
        )],
        ret_ty: IrType::Int(IntType::U8),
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
        cycle_budget: None,
        loop_bounds: std::collections::HashMap::new(),
        blocks: vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        ty: IrType::Int(IntType::U8),
                        val: 3,
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: IrType::Int(IntType::U8),
                        val: 4,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(IntType::U8),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 2,
                        ty: IrType::Int(IntType::U8),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![],
                term: Terminator::Goto(2),
            },
            BasicBlock {
                id: 2,
                insts: vec![IrInst::LoadLocal {
                    dst: 3,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                }],
                term: Terminator::Return(Some(3)),
            },
        ],
        next_val: 4,
        ..Default::default()
    });

    optimize_program(&mut prog);
    let f = &prog.functions[0];
    assert_eq!(f.blocks.len(), 1, "CFG should merge into 1 block");
    assert_eq!(
        f.blocks[0].insts.len(),
        1,
        "only folded ConstInt(7) remains"
    );
    assert!(matches!(
        f.blocks[0].insts[0],
        IrInst::ConstInt { val: 7, .. }
    ));
}

#[test]
fn mir_opt_forwards_tail_returns_and_drops_dead_stores_before_return() {
    let mut prog = IrProgram::default();
    prog.functions.push(IrFunction {
        id: 0,
        name: "g".into(),
        param_count: 1,
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![
            LocalSlot::new(0, "cond".into(), IrType::Bool, false),
            LocalSlot::new(1, "ret_tmp".into(), IrType::Int(IntType::U8), true),
            LocalSlot::new(2, "dead_local".into(), IrType::Int(IntType::U8), true),
        ],
        ret_ty: IrType::Int(IntType::U8),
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
        cycle_budget: None,
        loop_bounds: std::collections::HashMap::new(),
        blocks: vec![
            BasicBlock {
                id: 0,
                insts: vec![IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: IrType::Bool,
                }],
                term: Terminator::Branch {
                    cond: 0,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 1,
                        ty: IrType::Int(IntType::U8),
                        val: 10,
                    },
                    IrInst::StoreLocal {
                        slot: 2,
                        val: 1,
                        ty: IrType::Int(IntType::U8),
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 1,
                        ty: IrType::Int(IntType::U8),
                    },
                ],
                term: Terminator::Goto(3),
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 2,
                        ty: IrType::Int(IntType::U8),
                        val: 20,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 2,
                        ty: IrType::Int(IntType::U8),
                    },
                ],
                term: Terminator::Goto(3),
            },
            BasicBlock {
                id: 3,
                insts: vec![IrInst::LoadLocal {
                    dst: 3,
                    slot: 1,
                    ty: IrType::Int(IntType::U8),
                }],
                term: Terminator::Return(Some(3)),
            },
        ],
        next_val: 4,
        ..Default::default()
    });

    optimize_program(&mut prog);
    let f = &prog.functions[0];
    assert_eq!(
        f.blocks.len(),
        3,
        "unreachable tail return block should be removed"
    );
    assert!(f.blocks.iter().all(|b| b.id != 3));
    for bi in [1usize, 2usize] {
        assert!(matches!(f.blocks[bi].term, Terminator::Return(Some(_))));
        assert!(
            f.blocks[bi]
                .insts
                .iter()
                .all(|i| !matches!(i, IrInst::StoreLocal { .. })),
            "all dead StoreLocals should be removed"
        );
    }
}

#[test]
fn canonicalizes_const_lhs_binops_and_preserves_non_commutative() {
    let u8t = IrType::Int(IntType::U8);
    let mut prog = IrProgram::default();
    prog.functions.push(IrFunction {
        id: 0,
        name: "canon".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)],
        ret_ty: IrType::Bool,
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
        cycle_budget: None,
        loop_bounds: std::collections::HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u8t.clone(),
                    val: 0x30,
                },
                IrInst::ConstInt {
                    dst: 2,
                    ty: u8t.clone(),
                    val: 5,
                },
                IrInst::BinOp {
                    dst: 3,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 1,
                    rhs: 0,
                    site_id: 0,
                },
                IrInst::BinOp {
                    dst: 4,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 1,
                    rhs: 3,
                    site_id: 0,
                },
                IrInst::BinOp {
                    dst: 5,
                    op: IrBinOp::Lt,
                    mode: ArithMode::Wrapping,
                    ty: u8t,
                    lhs: 2,
                    rhs: 4,
                    site_id: 0,
                },
            ],
            term: Terminator::Return(Some(5)),
        }],
        next_val: 6,
        ..Default::default()
    });

    optimize_program(&mut prog);
    let insts = &prog.functions[0].blocks[0].insts;
    // 0x30 + x -> x + 0x30
    assert!(matches!(
        insts[3],
        IrInst::BinOp {
            op: IrBinOp::Add,
            lhs: 0,
            rhs: 1,
            ..
        }
    ));
    // Non-commutative `0x30 - ...` must NOT be swapped
    assert!(matches!(
        insts[4],
        IrInst::BinOp {
            op: IrBinOp::Sub,
            lhs: 1,
            rhs: 3,
            ..
        }
    ));
    // `5 < y` -> `y > 5`
    assert!(matches!(
        insts[5],
        IrInst::BinOp {
            op: IrBinOp::Gt,
            lhs: 4,
            rhs: 2,
            ..
        }
    ));
}

#[test]
fn strength_reduces_unsigned_pow2_mul_div_rem() {
    let u16t = IrType::Int(IntType::U16);
    let mut prog = IrProgram::default();
    prog.functions.push(IrFunction {
        id: 0,
        name: "sr".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![LocalSlot::new(0, "x".into(), u16t.clone(), false)],
        ret_ty: u16t.clone(),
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
        cycle_budget: None,
        loop_bounds: std::collections::HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u16t.clone(),
                },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u16t.clone(),
                    val: 8,
                },
                IrInst::ConstInt {
                    dst: 2,
                    ty: u16t.clone(),
                    val: 4,
                },
                IrInst::ConstInt {
                    dst: 3,
                    ty: u16t.clone(),
                    val: 16,
                },
                IrInst::BinOp {
                    dst: 4,
                    op: IrBinOp::Mul,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: 0,
                    rhs: 1,
                    site_id: 0,
                },
                IrInst::BinOp {
                    dst: 5,
                    op: IrBinOp::Div,
                    mode: ArithMode::Checked,
                    ty: u16t.clone(),
                    lhs: 4,
                    rhs: 2,
                    site_id: 0,
                },
                IrInst::BinOp {
                    dst: 6,
                    op: IrBinOp::Rem,
                    mode: ArithMode::Checked,
                    ty: u16t,
                    lhs: 5,
                    rhs: 3,
                    site_id: 0,
                },
            ],
            term: Terminator::Return(Some(6)),
        }],
        next_val: 7,
        ..Default::default()
    });

    optimize_program(&mut prog);
    let insts = &prog.functions[0].blocks[0].insts;
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::BinOp {
            op: IrBinOp::Shl,
            ..
        }
    )));
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::BinOp {
            op: IrBinOp::Shr,
            ..
        }
    )));
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::BinOp {
            op: IrBinOp::BitAnd,
            ..
        }
    )));
    assert!(!insts.iter().any(|i| matches!(
        i,
        IrInst::BinOp {
            op: IrBinOp::Mul | IrBinOp::Div | IrBinOp::Rem,
            ..
        }
    )));
}

#[test]
fn inverts_not_cmp_and_branch_not_and_global_local_dse() {
    let u8t = IrType::Int(IntType::U8);
    let mut prog = IrProgram::default();
    prog.functions.push(IrFunction {
        id: 0,
        name: "inv_and_dse".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 2,
        locals: vec![
            LocalSlot::new(0, "a".into(), u8t.clone(), false),
            LocalSlot::new(1, "b".into(), u8t.clone(), false),
            LocalSlot::new(2, "dead_cross".into(), u8t.clone(), true),
        ],
        ret_ty: u8t.clone(),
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
        cycle_budget: None,
        loop_bounds: std::collections::HashMap::new(),
        blocks: vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 2,
                        ty: u8t.clone(),
                        val: 99,
                    },
                    // Written here, overwritten in bb1 and never read in bb2 -> dead!
                    IrInst::StoreLocal {
                        slot: 2,
                        val: 2,
                        ty: u8t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Lt,
                        mode: ArithMode::Checked,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::UnOp {
                        dst: 4,
                        op: IrUnOp::Not,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Bool,
                        val: 3,
                        site_id: 0,
                    },
                    IrInst::UnOp {
                        dst: 5,
                        op: IrUnOp::Not,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Bool,
                        val: 4,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 5,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::StoreLocal {
                        slot: 2,
                        val: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 6,
                        slot: 2,
                        ty: u8t,
                    },
                ],
                term: Terminator::Return(Some(6)),
            },
            BasicBlock {
                id: 2,
                insts: vec![],
                term: Terminator::Return(Some(1)),
            },
        ],
        next_val: 7,
        ..Default::default()
    });

    optimize_program(&mut prog);
    let f = &prog.functions[0];
    // No UnOp::Not should survive, and no StoreLocal to dead_cross should survive.
    for bb in &f.blocks {
        assert!(!bb.insts.iter().any(|i| matches!(
            i,
            IrInst::UnOp {
                op: IrUnOp::Not,
                ..
            }
        )));
        assert!(
            !bb.insts
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: 2, .. }))
        );
    }
}

#[test]
fn forwards_global_memory_loads_and_preserves_const_mmio() {
    let u8t = IrType::Int(IntType::U8);
    let mut prog = IrProgram::default();
    prog.globals.push(IrGlobal {
        name: "G".into(),
        ty: u8t.clone(),
        is_pub: false,
        mutable: true,
        in_rom: false,
        volatile: false,
        fixed_addr: None,
        is_extern: false,
        align: 1,
        soa: false,
        space: None,
        owner_state: None,
        owned_by_irq: None,
        export_name: None,
        zero_on_enter: false,
        export_asm_layout: None,
        init: vec![],
    });
    prog.functions.push(IrFunction {
        id: 0,
        name: "mem_fwd".into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![],
        ret_ty: u8t.clone(),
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
        cycle_budget: None,
        loop_bounds: std::collections::HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::AddrGlobal { dst: 0, global: 0 },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u8t.clone(),
                    val: 42,
                },
                IrInst::StorePtr {
                    addr: 0,
                    val: 1,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::LoadPtr {
                    dst: 2,
                    addr: 0,
                    ty: u8t.clone(),
                    volatile: false,
                },
                // Raw ConstInt MMIO read MUST NOT be forwarded or eliminated!
                IrInst::ConstInt {
                    dst: 3,
                    ty: IrType::Int(IntType::U16),
                    val: 0xF3C8,
                },
                IrInst::LoadPtr {
                    dst: 4,
                    addr: 3,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::LoadPtr {
                    dst: 5,
                    addr: 3,
                    ty: u8t.clone(),
                    volatile: false,
                },
                // Unused volatile global load must NOT be forwarded or dropped by DCE!
                IrInst::LoadPtr {
                    dst: 8,
                    addr: 0,
                    ty: u8t.clone(),
                    volatile: true,
                },
                IrInst::BinOp {
                    dst: 6,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 4,
                    rhs: 5,
                    site_id: 0,
                },
                IrInst::BinOp {
                    dst: 7,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u8t,
                    lhs: 2,
                    rhs: 6,
                    site_id: 0,
                },
            ],
            term: Terminator::Return(Some(7)),
        }],
        next_val: 9,
        ..Default::default()
    });

    optimize_program(&mut prog);
    let insts = &prog.functions[0].blocks[0].insts;
    // Global non-volatile LoadPtr (dst 2) must be forwarded to 42 and removed;
    // the two MMIO loads + 1 unused volatile LoadPtr must remain.
    let load_ptrs: Vec<_> = insts
        .iter()
        .filter(|i| matches!(i, IrInst::LoadPtr { .. }))
        .collect();
    assert_eq!(
        load_ptrs.len(),
        3,
        "the 2 raw MMIO LoadPtrs and 1 unused volatile LoadPtr must remain"
    );
}

#[test]
fn optimize_program_runs_ssa_sccp_gvn_and_rematerializes_params() {
    let u8t = IrType::Int(IntType::U8);
    let mut prog = IrProgram::default();
    prog.functions.push(IrFunction {
        id: 0,
        name: "ssa_opt".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![
            LocalSlot::new(0, "p".into(), u8t.clone(), false),
            LocalSlot::new(1, "flag".into(), u8t.clone(), true),
        ],
        ret_ty: u8t.clone(),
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
        cycle_budget: None,
        loop_bounds: std::collections::HashMap::new(),
        blocks: vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        ty: u8t.clone(),
                        val: 5,
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u8t.clone(),
                        val: 3,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Lt,
                        mode: ArithMode::Checked,
                        ty: u8t.clone(),
                        lhs: 1,
                        rhs: 0,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 2,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 3,
                        ty: u8t.clone(),
                        val: 10,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 3,
                        ty: u8t.clone(),
                    },
                ],
                term: Terminator::Goto(3),
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 4,
                        ty: u8t.clone(),
                        val: 20,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 4,
                        ty: u8t.clone(),
                    },
                ],
                term: Terminator::Goto(3),
            },
            BasicBlock {
                id: 3,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 5,
                        slot: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 6,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 7,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t,
                        lhs: 5,
                        rhs: 6,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(7)),
            },
        ],
        next_val: 8,
        ..Default::default()
    });

    optimize_program(&mut prog);
    crate::verify::verify_program(&prog).expect("optimized program must verify");
    let f = &prog.functions[0];
    assert_eq!(f.blocks.len(), 1);
    assert!(
        f.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::ConstInt { val: 10, .. }))
    );
}

#[test]
fn opt_config_mcs51_preserves_u8_pow2_mul_div_and_skips_u8_osr() {
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    let mut prog = IrProgram {
        target: Some(TargetDef {
            name: "ch559".into(),
            arch: "mcs51".into(),
            variant: Some("ch559".into()),
            spaces: Vec::new(),
            stacks: Vec::new(),
            bank_groups: Vec::new(),
            interrupt_controllers: Vec::new(),
            overlay_slots: Vec::new(),
            on_swap_fn: None,
            reserved_regs: Vec::new(),
            allow_regs: Vec::new(),
        }),
        ..IrProgram::default()
    };
    prog.functions.push(IrFunction {
        id: 0,
        name: "u8_math".into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 2,
        locals: vec![
            LocalSlot::new(0, "x8".into(), u8t.clone(), false),
            LocalSlot::new(1, "x16".into(), u16t.clone(), false),
        ],
        ret_ty: u16t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        allow_regs: Vec::new(),
        requires_banks: Vec::new(),
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: std::collections::HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u8t.clone(),
                    val: 8,
                },
                IrInst::BinOp {
                    dst: 2,
                    op: IrBinOp::Mul,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 0,
                    rhs: 1,
                    site_id: 0,
                },
                IrInst::BinOp {
                    dst: 3,
                    op: IrBinOp::Div,
                    mode: ArithMode::Checked,
                    ty: u8t.clone(),
                    lhs: 2,
                    rhs: 1,
                    site_id: 0,
                },
                IrInst::BinOp {
                    dst: 4,
                    op: IrBinOp::Rem,
                    mode: ArithMode::Checked,
                    ty: u8t.clone(),
                    lhs: 3,
                    rhs: 1,
                    site_id: 0,
                },
                IrInst::LoadLocal {
                    dst: 5,
                    slot: 1,
                    ty: u16t.clone(),
                },
                IrInst::ConstInt {
                    dst: 6,
                    ty: u16t.clone(),
                    val: 8,
                },
                IrInst::BinOp {
                    dst: 7,
                    op: IrBinOp::Mul,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: 5,
                    rhs: 6,
                    site_id: 0,
                },
                IrInst::Cast {
                    dst: 8,
                    from_ty: u8t.clone(),
                    to_ty: u16t.clone(),
                    val: 4,
                },
                IrInst::BinOp {
                    dst: 9,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: 7,
                    rhs: 8,
                    site_id: 0,
                },
            ],
            term: Terminator::Return(Some(9)),
        }],
        next_val: 10,
        ..Default::default()
    });

    optimize_program(&mut prog);
    let insts = &prog.functions[0].blocks[0].insts;
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::BinOp {
            op: IrBinOp::Mul,
            ty: IrType::Int(IntType::U8),
            ..
        }
    )));
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::BinOp {
            op: IrBinOp::Div,
            ty: IrType::Int(IntType::U8),
            ..
        }
    )));
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::BinOp {
            op: IrBinOp::BitAnd,
            ty: IrType::Int(IntType::U8),
            ..
        }
    )));
    assert!(insts.iter().any(|i| matches!(
        i,
        IrInst::BinOp {
            op: IrBinOp::Shl,
            ty: IrType::Int(IntType::U16),
            ..
        }
    )));

    // Also test OSR u8 gating directly via osr_with_config vs osr
    let mut loop_fn = IrFunction {
        id: 1,
        name: "u8_loop".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![LocalSlot::new(0, "n".into(), u8t.clone(), false)],
        ret_ty: u8t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        allow_regs: Vec::new(),
        requires_banks: Vec::new(),
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: std::collections::HashMap::new(),
        blocks: vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::ConstInt {
                        dst: 2,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::ConstInt {
                        dst: 3,
                        ty: u8t.clone(),
                        val: 3,
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::Phi {
                        dst: 4,
                        ty: u8t.clone(),
                        incoming: vec![(0, 1), (1, 7)],
                    },
                    IrInst::Phi {
                        dst: 5,
                        ty: u8t.clone(),
                        incoming: vec![(0, 1), (1, 8)],
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Mul,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 4,
                        rhs: 3,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 8,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 5,
                        rhs: 6,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 7,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 4,
                        rhs: 2,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 9,
                        op: IrBinOp::Lt,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 7,
                        rhs: 0,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 9,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 2,
                insts: vec![],
                term: Terminator::Return(Some(8)),
            },
        ],
        next_val: 10,
        ..Default::default()
    };
    let mut loop_mcs = loop_fn.clone();
    assert!(!crate::osr::osr_with_config(&mut loop_mcs, false));
    assert!(crate::osr::osr(&mut loop_fn));
}

#[test]
fn narrows_16bit_bitwise_and_wrapping_arith_before_u8_cast() {
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    let mut func = IrFunction {
        id: 0,
        name: "hi_nibble".into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![LocalSlot::new(0, "tp".into(), u16t.clone(), false)],
        ret_ty: u8t.clone(),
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
        cycle_budget: None,
        loop_bounds: std::collections::HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u16t.clone(),
                },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u16t.clone(),
                    val: 8,
                },
                IrInst::BinOp {
                    dst: 2,
                    op: IrBinOp::Shr,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: 0,
                    rhs: 1,
                    site_id: 0,
                },
                IrInst::ConstInt {
                    dst: 3,
                    ty: u16t.clone(),
                    val: 0x0F,
                },
                IrInst::BinOp {
                    dst: 4,
                    op: IrBinOp::BitAnd,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: 2,
                    rhs: 3,
                    site_id: 0,
                },
                IrInst::Cast {
                    dst: 5,
                    val: 4,
                    from_ty: u16t,
                    to_ty: u8t.clone(),
                },
            ],
            term: Terminator::Return(Some(5)),
        }],
        next_val: 6,
        ..Default::default()
    };
    optimize_function(&mut func);
    assert!(
        func.blocks[0].insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                op: IrBinOp::BitAnd,
                ty: IrType::Int(IntType::U8),
                ..
            }
        )),
        "BitAnd before u8 cast must narrow to 8-bit BitAnd: {:?}",
        func.blocks[0].insts
    );
}

#[test]
fn eliminates_unreachable_private_functions_even_when_uninlined() {
    let u8t = IrType::Int(IntType::U8);
    let mk_fn =
        |id: u32, name: &str, is_pub: bool, blocks: Vec<BasicBlock>, next_val: u32| IrFunction {
            id,
            name: name.into(),
            is_pub,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 0,
            locals: vec![],
            ret_ty: u8t.clone(),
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
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks,
            next_val,
            ..Default::default()
        };
    let dead_leaf = mk_fn(
        0,
        "dead_leaf",
        false,
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::ConstInt {
                dst: 0,
                ty: u8t.clone(),
                val: 7,
            }],
            term: Terminator::Return(Some(0)),
        }],
        1,
    );
    let dead_caller = mk_fn(
        1,
        "dead_caller",
        false,
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::Call {
                dst: Some(0),
                func: 0,
                args: vec![],
                site_id: None,
            }],
            term: Terminator::Return(Some(0)),
        }],
        1,
    );
    let kept_helper = mk_fn(
        2,
        "kept_helper",
        false,
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::ConstInt {
                dst: 0,
                ty: u8t.clone(),
                val: 42,
            }],
            term: Terminator::Return(Some(0)),
        }],
        1,
    );
    let main_fn = mk_fn(
        3,
        "main",
        true,
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::Call {
                dst: Some(0),
                func: 2,
                args: vec![],
                site_id: None,
            }],
            term: Terminator::Return(Some(0)),
        }],
        1,
    );
    let mut prog = IrProgram {
        functions: vec![dead_leaf, dead_caller, kept_helper, main_fn],
        ..Default::default()
    };
    assert!(eliminate_unreachable_functions(&mut prog));
    assert!(prog.functions[0].blocks.is_empty());
    assert!(prog.functions[1].blocks.is_empty());
    assert!(!prog.functions[2].blocks.is_empty());
    assert!(!prog.functions[3].blocks.is_empty());
}

#[test]
fn eliminates_test_roots_and_test_only_helpers_in_nontest_builds() {
    let u8t = IrType::Int(IntType::U8);
    let mk_fn =
        |id: u32, name: &str, is_pub: bool, is_test: bool, blocks: Vec<BasicBlock>| IrFunction {
            id,
            name: name.into(),
            is_pub,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 0,
            locals: vec![],
            ret_ty: u8t.clone(),
            is_test,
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
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks,
            next_val: 1,
            ..Default::default()
        };
    let test_helper = mk_fn(
        0,
        "test_helper",
        false,
        false,
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::ConstInt {
                dst: 0,
                ty: u8t.clone(),
                val: 9,
            }],
            term: Terminator::Return(Some(0)),
        }],
    );
    let test_fn = mk_fn(
        1,
        "my_unit_test",
        false,
        true,
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::Call {
                dst: Some(0),
                func: 0,
                args: vec![],
                site_id: None,
            }],
            term: Terminator::Return(Some(0)),
        }],
    );
    let main_fn = mk_fn(
        2,
        "main",
        true,
        false,
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::ConstInt {
                dst: 0,
                ty: u8t.clone(),
                val: 0,
            }],
            term: Terminator::Return(Some(0)),
        }],
    );
    let base_prog = IrProgram {
        functions: vec![test_helper, test_fn, main_fn],
        ..Default::default()
    };

    let mut test_prog = base_prog.clone();
    assert!(!eliminate_unreachable_functions_with_options(
        &mut test_prog,
        true
    ));
    assert!(!test_prog.functions[0].blocks.is_empty());
    assert!(!test_prog.functions[1].blocks.is_empty());

    let mut prod_prog = base_prog;
    assert!(eliminate_unreachable_functions(&mut prod_prog));
    assert!(prod_prog.functions[0].blocks.is_empty());
    assert!(prod_prog.functions[1].blocks.is_empty());
    assert!(!prod_prog.functions[2].blocks.is_empty());
}

#[test]
fn whole_program_bin_dce_eliminates_unused_pub_fn_and_globals_and_remaps() {
    let u8t = IrType::Int(IntType::U8);
    let mk_fn = |id: u32, name: &str, blocks: Vec<BasicBlock>, next_val: u32| IrFunction {
        id,
        name: name.into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![],
        ret_ty: u8t.clone(),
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
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks,
        next_val,
        ..Default::default()
    };
    let dead_pub = mk_fn(
        0,
        "demo_unused_pub",
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::ConstInt {
                dst: 0,
                ty: u8t.clone(),
                val: 1,
            }],
            term: Terminator::Return(Some(0)),
        }],
        1,
    );
    let ext_pub = mk_fn(
        1,
        "called_from_asm",
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::ConstInt {
                dst: 0,
                ty: u8t.clone(),
                val: 2,
            }],
            term: Terminator::Return(Some(0)),
        }],
        1,
    );
    let main_fn = mk_fn(
        2,
        "main",
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::AddrGlobal { dst: 0, global: 1 },
                IrInst::LoadPtr {
                    dst: 1,
                    addr: 0,
                    ty: u8t.clone(),
                    volatile: false,
                },
            ],
            term: Terminator::Return(Some(1)),
        }],
        2,
    );
    let mut prog = IrProgram {
        functions: vec![dead_pub, ext_pub, main_fn],
        globals: vec![
            IrGlobal {
                name: "DEMO_TABLE".to_string(),
                ty: IrType::Array {
                    elem: Box::new(u8t.clone()),
                    len: 64,
                },
                is_pub: false,
                mutable: false,
                in_rom: true,
                volatile: false,
                fixed_addr: None,
                is_extern: false,
                align: 1,
                soa: false,
                space: None,
                owner_state: None,
                owned_by_irq: None,
                export_name: None,
                zero_on_enter: false,
                export_asm_layout: None,
                init: vec![0xAA; 64],
            },
            IrGlobal {
                name: "LIVE_VAL".to_string(),
                ty: IrType::Int(IntType::U8),
                is_pub: false,
                mutable: true,
                in_rom: false,
                volatile: false,
                fixed_addr: None,
                is_extern: false,
                align: 1,
                soa: false,
                space: None,
                owner_state: None,
                owned_by_irq: None,
                export_name: None,
                zero_on_enter: false,
                export_asm_layout: None,
                init: vec![7],
            },
        ],
        ..Default::default()
    };
    let mut ext_syms = HashSet::new();
    ext_syms.insert("_called_from_asm".to_string());
    let elim = eliminate_dead_whole_program_bin(&mut prog, &ext_syms, Some("_"));

    // `demo_unused_pub` and `DEMO_TABLE` eliminated; `called_from_asm` & `LIVE_VAL` kept!
    assert!(prog.functions[0].blocks.is_empty());
    assert!(!prog.functions[1].blocks.is_empty());
    assert!(!prog.functions[2].blocks.is_empty());
    assert_eq!(prog.globals.len(), 1);
    assert_eq!(prog.globals[0].name, "LIVE_VAL");
    // Verify AddrGlobal in main was remapped from 1 -> 0!
    assert!(matches!(
        prog.functions[2].blocks[0].insts[0],
        IrInst::AddrGlobal { global: 0, .. }
    ));
    assert!(
        elim.iter()
            .any(|e| e.kind == "function" && e.name == "demo_unused_pub")
    );
    assert!(
        elim.iter()
            .any(|e| e.kind == "const" && e.name == "DEMO_TABLE" && e.est_bytes == 64)
    );
}

#[test]
fn threads_bool_phi_directly_into_predecessor_branches() {
    let u8t = IrType::Int(IntType::U8);
    let mut func = IrFunction {
        id: 0,
        name: "phi_br".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 2,
        locals: vec![
            LocalSlot::new(0, "a".into(), u8t.clone(), false),
            LocalSlot::new(1, "b".into(), u8t.clone(), false),
        ],
        ret_ty: u8t.clone(),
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
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Ne,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 1,
                    },
                    IrInst::ConstBool { dst: 3, val: false },
                ],
                term: Terminator::Branch {
                    cond: 2,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 4,
                        slot: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 5,
                        op: IrBinOp::Ne,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 4,
                        rhs: 1,
                        site_id: 2,
                    },
                ],
                term: Terminator::Goto(2),
            },
            BasicBlock {
                id: 2,
                insts: vec![IrInst::Phi {
                    dst: 6,
                    ty: IrType::Bool,
                    incoming: vec![(0, 3), (1, 5)],
                }],
                term: Terminator::Branch {
                    cond: 6,
                    then_bb: 3,
                    else_bb: 4,
                },
            },
            BasicBlock {
                id: 3,
                insts: vec![IrInst::ConstInt {
                    dst: 7,
                    ty: u8t.clone(),
                    val: 1,
                }],
                term: Terminator::Return(Some(7)),
            },
            BasicBlock {
                id: 4,
                insts: vec![IrInst::ConstInt {
                    dst: 8,
                    ty: u8t.clone(),
                    val: 0,
                }],
                term: Terminator::Return(Some(8)),
            },
        ],
        next_val: 9,
        ..Default::default()
    };
    assert!(thread_phi_branches(&mut func));
    assert!(matches!(
        func.blocks[0].term,
        Terminator::Branch {
            cond: 2,
            then_bb: 1,
            else_bb: 4,
        }
    ));
    assert!(matches!(
        func.blocks[1].term,
        Terminator::Branch {
            cond: 5,
            then_bb: 3,
            else_bb: 4,
        }
    ));
    assert!(matches!(func.blocks[2].term, Terminator::Unreachable));
}

#[test]
fn packs_multiple_bool_flag_locals_into_one_byte() {
    let mut func = IrFunction {
        id: 0,
        name: "flags".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![
            LocalSlot::new(0, "f0".into(), IrType::Bool, true),
            LocalSlot::new(1, "f1".into(), IrType::Bool, true),
        ],
        ret_ty: IrType::Bool,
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
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ConstBool { dst: 0, val: true },
                IrInst::ConstBool { dst: 1, val: false },
                IrInst::StoreLocal {
                    slot: 0,
                    val: 0,
                    ty: IrType::Bool,
                },
                IrInst::StoreLocal {
                    slot: 1,
                    val: 1,
                    ty: IrType::Bool,
                },
                IrInst::LoadLocal {
                    dst: 2,
                    slot: 0,
                    ty: IrType::Bool,
                },
                IrInst::LoadLocal {
                    dst: 3,
                    slot: 1,
                    ty: IrType::Bool,
                },
                IrInst::BinOp {
                    dst: 4,
                    op: IrBinOp::BitXor,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Bool,
                    lhs: 2,
                    rhs: 3,
                    site_id: 1,
                },
            ],
            term: Terminator::Return(Some(4)),
        }],
        next_val: 5,
        ..Default::default()
    };
    assert!(pack_bool_locals(&mut func));
    assert!(
        func.locals
            .iter()
            .any(|l| l.name == "__aun_bool_pack_0" && l.ty == IrType::Int(IntType::U8))
    );
    assert!(!func.blocks[0].insts.iter().any(|i| matches!(
        i,
        IrInst::LoadLocal { slot: 0 | 1, .. } | IrInst::StoreLocal { slot: 0 | 1, .. }
    )));
}

#[test]
fn does_not_pack_disjoint_if_else_bool_locals_issue138() {
    let mut func = IrFunction {
        id: 0,
        name: "collect_capsule_shape".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![
            LocalSlot::new(0, "cond".into(), IrType::Bool, false),
            LocalSlot::new(1, "applied".into(), IrType::Bool, true),
            LocalSlot::new(2, "done".into(), IrType::Bool, true),
        ],
        ret_ty: IrType::Bool,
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
        cycle_budget: None,
        loop_bounds: Default::default(),
        blocks: vec![
            BasicBlock {
                id: 0,
                insts: vec![IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: IrType::Bool,
                }],
                term: Terminator::Branch {
                    cond: 0,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::ConstBool { dst: 1, val: true },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 1,
                        ty: IrType::Bool,
                    },
                    IrInst::LoadLocal {
                        dst: 2,
                        slot: 1,
                        ty: IrType::Bool,
                    },
                ],
                term: Terminator::Return(Some(2)),
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::ConstBool { dst: 3, val: false },
                    IrInst::StoreLocal {
                        slot: 2,
                        val: 3,
                        ty: IrType::Bool,
                    },
                    IrInst::LoadLocal {
                        dst: 4,
                        slot: 2,
                        ty: IrType::Bool,
                    },
                ],
                term: Terminator::Return(Some(4)),
            },
        ],
        next_val: 5,
        ..Default::default()
    };
    assert!(
        !pack_bool_locals(&mut func),
        "disjoint if/else bool locals must not be bit-packed together"
    );
    assert!(
        !func
            .locals
            .iter()
            .any(|l| l.name.starts_with("__aun_bool_pack_"))
    );
}

#[test]
fn issue107_target_arch_resolution_and_unknown_isa_rejection() {
    assert_eq!(TargetArch::parse("z80"), Some(TargetArch::Z80));
    assert_eq!(TargetArch::parse("mcs51"), Some(TargetArch::Mcs51));
    assert_eq!(TargetArch::parse("mos6502"), Some(TargetArch::Mos6502));
    assert_eq!(TargetArch::parse("6502"), Some(TargetArch::Mos6502));
    assert_eq!(TargetArch::parse("ch559"), None);
    assert_eq!(TargetArch::parse("8051"), None);
    assert_eq!(TargetArch::parse("riscv"), None);

    assert_eq!(
        TargetCpu::parse("mcs51", Some("ch559")),
        Ok(TargetCpu::Mcs51(Mcs51Variant::Ch559))
    );
    assert_eq!(
        TargetCpu::parse("mcs51", None),
        Ok(TargetCpu::Mcs51(Mcs51Variant::Standard8051))
    );
    assert_eq!(
        TargetCpu::parse("mos6502", Some("rp2a03")),
        Ok(TargetCpu::Mos6502(Mos6502Variant::Rp2a03))
    );
    assert_eq!(
        TargetCpu::parse("mos6502", None),
        Ok(TargetCpu::Mos6502(Mos6502Variant::Nmos6502))
    );
    assert!(
        TargetCpu::parse("ch559", None)
            .unwrap_err()
            .contains("unknown target architecture")
    );
    assert!(
        TargetCpu::parse("8051", None)
            .unwrap_err()
            .contains("unknown target architecture")
    );
    assert!(TargetCpu::parse("mos6502", Some("bogus")).is_err());

    assert_eq!(TargetArch::Z80.default_interrupt_asm(), ("di", "ei"));
    assert_eq!(
        TargetArch::Mcs51.default_interrupt_asm(),
        ("clr EA", "setb EA")
    );
    assert_eq!(TargetArch::Mos6502.default_interrupt_asm(), ("sei", "cli"));
    assert_eq!(
        TargetArch::Z80.data_layout(),
        DataLayout {
            pointer_bytes: 2,
            slice_bytes: 4
        }
    );

    let unknown = TargetDef {
        name: "bad".into(),
        arch: "riscv".into(),
        variant: None,
        spaces: vec![],
        stacks: vec![],
        bank_groups: vec![],
        interrupt_controllers: vec![],
        overlay_slots: vec![],
        on_swap_fn: None,
        reserved_regs: vec![],
        allow_regs: vec![],
    };
    assert!(unknown.resolved_arch().is_err());
    assert!(OptConfig::try_for_target(Some(&unknown)).is_err());
    assert_eq!(OptConfig::try_for_target(None).unwrap(), OptConfig::z80());
}

#[test]
fn issue245_adce_eliminates_dead_loop_local_cycle() {
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    // Simulate a loop with a live counter `i` (slot 0) and a dead `rem` (slot 1) that
    // decrements itself on every iteration after bounds asserts are stripped.
    let mut func = IrFunction {
        id: 0,
        name: "cursor_loop".into(),
        is_pub: true,
        inline_hint: InlineHint::Auto,
        is_hot: false,
        branch_hints: HashMap::new(),
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![
            LocalSlot::new(0, "i".into(), u8t.clone(), true),
            LocalSlot::new(1, "rem".into(), u16t.clone(), true),
        ],
        ret_ty: u8t.clone(),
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
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u16t.clone(),
                        val: 20,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 1,
                        ty: u16t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 2,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 3,
                        ty: u8t.clone(),
                        val: 10,
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Lt,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 2,
                        rhs: 3,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 4,
                    then_bb: 2,
                    else_bb: 3,
                },
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 5,
                        slot: 1,
                        ty: u16t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 6,
                        ty: u16t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 7,
                        op: IrBinOp::Sub,
                        mode: ArithMode::Wrapping,
                        ty: u16t.clone(),
                        lhs: 5,
                        rhs: 6,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 7,
                        ty: u16t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 8,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 9,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 10,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 8,
                        rhs: 9,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 10,
                        ty: u8t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 3,
                insts: vec![IrInst::LoadLocal {
                    dst: 11,
                    slot: 0,
                    ty: u8t.clone(),
                }],
                term: Terminator::Return(Some(11)),
            },
        ],
        next_val: 12,
        ..Default::default()
    };

    assert!(eliminate_dead_local_cycles(&mut func));
    let any_rem = func.blocks.iter().any(|bb| {
        bb.insts.iter().any(|i| {
            matches!(
                i,
                IrInst::LoadLocal { slot: 1, .. } | IrInst::StoreLocal { slot: 1, .. }
            )
        })
    });
    assert!(
        !any_rem,
        "dead self-updating loop local `rem` (slot 1) must be completely eliminated"
    );
    let has_live_i = func.blocks.iter().any(|bb| {
        bb.insts
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot: 0, .. }))
    });
    assert!(
        has_live_i,
        "live loop counter `i` (slot 0) must be preserved"
    );
}

#[test]
fn issue922_sroa_local_slices_splits_conditional_slice_into_ref_and_const_len() {
    let u8_ty = IrType::Int(IntType::U8);
    let u16_ty = IrType::Int(IntType::U16);
    let ref_u8 = IrType::Ref {
        inner: Box::new(u8_ty.clone()),
        mutable: false,
    };
    let slice_u8 = IrType::Slice {
        elem: Box::new(u8_ty.clone()),
        mutable: false,
    };
    let mut func = IrFunction {
        id: 0,
        name: "pick".into(),
        param_count: 3,
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![
            LocalSlot::new(0, "cond".into(), IrType::Bool, false),
            LocalSlot::new(1, "p0".into(), ref_u8.clone(), false),
            LocalSlot::new(2, "p1".into(), ref_u8.clone(), false),
            LocalSlot::new(3, "s".into(), slice_u8.clone(), true),
        ],
        ret_ty: u16_ty.clone(),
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
        cycle_budget: None,
        loop_bounds: std::collections::HashMap::new(),
        blocks: vec![
            BasicBlock {
                id: 0,
                insts: vec![IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: IrType::Bool,
                }],
                term: Terminator::Branch {
                    cond: 0,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 1,
                        ty: ref_u8.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 2,
                        ty: u16_ty.clone(),
                        val: 16,
                    },
                    IrInst::MakeSlice {
                        dst: 3,
                        ptr: 1,
                        len: 2,
                        ty: slice_u8.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: 3,
                        val: 3,
                        ty: slice_u8.clone(),
                    },
                ],
                term: Terminator::Goto(3),
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 4,
                        slot: 2,
                        ty: ref_u8.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 5,
                        ty: u16_ty.clone(),
                        val: 16,
                    },
                    IrInst::MakeSlice {
                        dst: 6,
                        ptr: 4,
                        len: 5,
                        ty: slice_u8.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: 3,
                        val: 6,
                        ty: slice_u8.clone(),
                    },
                ],
                term: Terminator::Goto(3),
            },
            BasicBlock {
                id: 3,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 7,
                        slot: 3,
                        ty: slice_u8.clone(),
                    },
                    IrInst::SlicePtr {
                        dst: 8,
                        slice: 7,
                        ty: ref_u8.clone(),
                    },
                    IrInst::SliceLen { dst: 9, slice: 7 },
                    IrInst::LoadPtr {
                        dst: 10,
                        addr: 8,
                        ty: u8_ty.clone(),
                        volatile: false,
                    },
                    IrInst::Cast {
                        dst: 11,
                        from_ty: u8_ty.clone(),
                        to_ty: u16_ty.clone(),
                        val: 10,
                    },
                    IrInst::BinOp {
                        dst: 12,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u16_ty.clone(),
                        lhs: 11,
                        rhs: 9,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(12)),
            },
        ],
        next_val: 13,
        ..Default::default()
    };

    assert!(sroa::sroa_local_slices(&mut func));
    run_cleanup_loop(&mut func, &OptConfig::mcs51());
    let has_slice_inst = func.blocks.iter().any(|bb| {
        bb.insts.iter().any(|i| {
            matches!(
                i,
                IrInst::MakeSlice { .. } | IrInst::SlicePtr { .. } | IrInst::SliceLen { .. }
            )
        })
    });
    assert!(
        !has_slice_inst,
        "MakeSlice/SlicePtr/SliceLen should be eliminated after slice SROA + cleanup"
    );
    let has_const_16 = func.blocks.iter().any(|bb| {
        bb.insts
            .iter()
            .any(|i| matches!(i, IrInst::ConstInt { val: 16, .. }))
    });
    assert!(
        has_const_16,
        "uniform constant slice length 16 should be folded into ConstInt"
    );
    // Only one new scalar slot (`s__ptr`) should be created (no `s__len` slot).
    assert!(
        func.locals.iter().any(|l| l.name == "s__ptr"),
        "expected s__ptr local slot"
    );
    assert!(
        !func.locals.iter().any(|l| l.name == "s__len"),
        "expected no s__len slot for uniform constant length"
    );
}

#[test]
fn zero_one_values_need_no_comparison_to_become_integers() {
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    // `((param & mask) op 0) as to_ty`
    let run = |mask, op, to_ty: &IrType| {
        let binop = |dst, op, lhs, rhs| IrInst::BinOp {
            dst,
            op,
            mode: ArithMode::Wrapping,
            ty: IrType::Int(IntType::U8),
            lhs,
            rhs,
            site_id: 0,
        };
        let konst = |dst, val| IrInst::ConstInt {
            dst,
            ty: IrType::Int(IntType::U8),
            val,
        };
        let mut func = IrFunction {
            param_count: 1,
            locals: vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)],
            ret_ty: to_ty.clone(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    konst(1, mask),
                    binop(2, IrBinOp::BitAnd, 0, 1),
                    konst(3, 0),
                    binop(4, op, 2, 3),
                    IrInst::Cast {
                        dst: 5,
                        val: 4,
                        from_ty: IrType::Bool,
                        to_ty: to_ty.clone(),
                    },
                ],
                term: Terminator::Return(Some(5)),
            }],
            next_val: 6,
            ..Default::default()
        };
        optimize_function(&mut func);
        let ops: Vec<_> = func.blocks[0]
            .insts
            .iter()
            .filter_map(|inst| match inst {
                IrInst::BinOp { op, .. } => Some(*op),
                _ => None,
            })
            .collect();
        ops
    };
    use IrBinOp::{BitAnd, BitXor, Eq, Ne};
    assert_eq!(run(1, Ne, &u8t), [BitAnd]);
    assert_eq!(run(1, Ne, &u16t), [BitAnd]);
    assert_eq!(run(1, Eq, &u8t), [BitAnd, BitXor]);
    assert_eq!(run(1, Eq, &u16t), [BitAnd, BitXor]);
    assert_eq!(run(2, Ne, &u8t), [BitAnd, Ne]);
}
