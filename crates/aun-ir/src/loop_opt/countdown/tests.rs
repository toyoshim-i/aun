use super::*;

#[test]
fn issue370_hoists_dead_counted_loop_phi_iv_to_preheader() {
    let u32t = IrType::Int(IntType::U32);
    let mut func = IrFunction {
        id: 0,
        name: "sdm_inner".into(),
        param_count: 1,
        is_pub: true,
        inline_hint: InlineHint::Auto,
        is_hot: false,
        branch_hints: HashMap::new(),
        unroll_hints: Default::default(),
        locals: vec![LocalSlot {
            id: 0,
            name: "pos0".into(),
            ty: u32t.clone(),
            mutable: false,
        }],
        ret_ty: u32t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: vec![],
        requires_di: false,
        cycle_budget: None,
        export_name: None,
        mock_target: None,
        owner_state: None,
        overlay_state: None,
        loop_bounds: HashMap::new(),
        blocks: vec![
            // bb0 (preheader): v0 = pos0, v1 = 0
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        val: 0,
                        ty: u32t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            },
            // bb1 (header): os_phi(v2) < 25, dead pos_phi(v3)
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::Phi {
                        dst: 2,
                        ty: u32t.clone(),
                        incoming: vec![(0, 1), (2, 7)],
                    },
                    IrInst::Phi {
                        dst: 3,
                        ty: u32t.clone(),
                        incoming: vec![(0, 0), (2, 9)],
                    },
                    IrInst::ConstInt {
                        dst: 4,
                        val: 25,
                        ty: u32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 5,
                        op: IrBinOp::Lt,
                        mode: ArithMode::Checked,
                        ty: u32t.clone(),
                        lhs: 2,
                        rhs: 4,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 5,
                    then_bb: 2,
                    else_bb: 3,
                },
            },
            // bb2 (latch): os += 5, pos += 10 (pos dead inside loop!)
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 6,
                        val: 5,
                        ty: u32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 7,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 2,
                        rhs: 6,
                        site_id: 0,
                    },
                    IrInst::ConstInt {
                        dst: 8,
                        val: 10,
                        ty: u32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 9,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 3,
                        rhs: 8,
                        site_id: 0,
                    },
                ],
                term: Terminator::Goto(1),
            },
            // bb3 (exit): returns pos_phi (v3)
            BasicBlock {
                id: 3,
                insts: vec![],
                term: Terminator::Return(Some(3)),
            },
        ],
        next_val: 10,
    };

    assert!(hoist_dead_counted_loop_phi_ivs(&mut func, true));
    // Header should only have 1 Phi (os_phi), and preheader should compute pos0 + 50.
    let header_phis = func.blocks[1]
        .insts
        .iter()
        .filter(|i| matches!(i, IrInst::Phi { .. }))
        .count();
    assert_eq!(header_phis, 1, "dead pos_phi should be removed from header");
    assert!(
        func.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::ConstInt { val: 50, .. })),
        "preheader should compute stride * trip_count = 50"
    );
    let prog = IrProgram {
        functions: vec![func],
        ..Default::default()
    };
    crate::verify::verify_program(&prog).expect("MIR must verify");
}

#[test]
fn rotates_ssa_phi_header_loop_runtime_and_const_bound() {
    let u32t = IrType::Int(IntType::U32);
    // Runtime-bound loop: `while i < n { i += 1; }` in SSA form (Phi in header).
    let mut func = IrFunction {
        id: 0,
        name: "ssa_rot".into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![LocalSlot {
            id: 0,
            name: "n".into(),
            ty: u32t.clone(),
            mutable: false,
        }],
        ret_ty: IrType::Unit,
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
        blocks: vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        val: 0,
                        ty: u32t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::Phi {
                        dst: 2,
                        ty: u32t.clone(),
                        incoming: vec![(0, 1), (2, 5)],
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Lt,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 2,
                        rhs: 0,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 3,
                    then_bb: 2,
                    else_bb: 3,
                },
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 4,
                        val: 1,
                        ty: u32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 5,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t,
                        lhs: 2,
                        rhs: 4,
                        site_id: 1,
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 3,
                insts: vec![],
                term: Terminator::Return(None),
            },
        ],
        next_val: 6,
    };

    assert!(rotate_counted_loops(&mut func));
    // Latch bb2 must now be a bottom-tested self-branch (`then_bb: 2, else_bb: 3`).
    assert!(matches!(
        func.blocks.iter().find(|b| b.id == 2).unwrap().term,
        Terminator::Branch {
            then_bb: 2,
            else_bb: 3,
            ..
        }
    ));
    // Entry guard bb1 should have no Phis left.
    assert!(
        !func
            .blocks
            .iter()
            .find(|b| b.id == 1)
            .unwrap()
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::Phi { .. }))
    );
    let prog = IrProgram {
        functions: vec![func],
        ..Default::default()
    };
    crate::verify::verify_program(&prog).expect("rotated SSA MIR must verify");
}

#[test]
fn non_countdown_loop_consuming_header_load_is_not_rotated() {
    let u8t = IrType::Int(IntType::U8);
    let mut func = IrFunction {
        id: 0,
        name: "copy_loop".into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot {
            id: 0,
            name: "i".into(),
            ty: u8t.clone(),
            mutable: true,
        }],
        ret_ty: IrType::Unit,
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
        blocks: vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        val: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 0,
                        ty: u8t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 2,
                        val: 64,
                        ty: u8t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Lt,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 1,
                        rhs: 2,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 3,
                    then_bb: 2,
                    else_bb: 3,
                },
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    // Body consumes header `LoadLocal` value `1` directly.
                    IrInst::ConstInt {
                        dst: 4,
                        val: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 5,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 1,
                        rhs: 4,
                        site_id: 1,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 5,
                        ty: u8t,
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 3,
                insts: vec![],
                term: Terminator::Return(None),
            },
        ],
        next_val: 6,
    };

    assert!(
        !rotate_counted_loops(&mut func),
        "general counted loops consuming a header LoadLocal should remain top-tested"
    );
}
